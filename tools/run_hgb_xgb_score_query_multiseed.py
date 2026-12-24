"""Evaluate HGB or XGBoost Person 2-score triggers over five seeds and four rates."""
from __future__ import annotations
import argparse,gc,hashlib,json,math,time
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
import joblib,numpy as np,pandas as pd,xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,roc_auc_score

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'; PART=ART/'blackbox_temporal_win64_seed2026'; P1=PART/'attacker_pool'; P2=PART/'victim_train'; HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'; RANK=ART/'attacker_queryscore_in_sample_fit_seed2026'/'fit_benign_carrier_ranking.csv'; SURR=ART/'person2_score_query_experiment_seed2026'; SEED2026=ART/'cross_model_transfer_rates_03_05_07_10_seed2026_hgb_xgboost'; EXT=ART/'cross_model_transfer_rates_03_05_07_10_seed2026_2030_five_seeds_extension'; OPT={'hgb':ART/'cross_model_transfer_hgb_p02_confirmation_optuna10_seed2026_2035','xgb':ART/'cross_model_transfer_xgboost_p02_confirmation_optuna10_seed2026_2035'}; OUT={'hgb':ART/'hgb_score_query_multiseed_evaluation_2026_2030','xgb':ART/'xgboost_score_query_multiseed_evaluation_2026_2030'}; DIR={'hgb':'hgb','xgb':'xgboost'}
ROWS,FEATURES,BASE=120000,2568,60000; SEEDS=(2026,2027,2028,2029,2030); RATES=(3,5,7,10); THREADS=4
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def writej(p,o): Path(p).write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def source_model(family,seed,rate,kind):
 if seed==2026: root=SEED2026/DIR[family]
 else: root=EXT/DIR[family]/f'seed_{seed}'
 return root/f'rate_{rate:02d}pct'/(f'{kind}_model.joblib' if family=='hgb' else f'{kind}_model.json')
def carrier_path(family,seed,rate): return (SEED2026/DIR[family] if seed==2026 else EXT/DIR[family]/f'seed_{seed}')/f'rate_{rate:02d}pct'/'selected_carriers.csv'
def threshold(family,seed):
 if seed==2026: return float(json.loads((OPT[family]/'seed_2026'/'results.json').read_text())['threshold'])
 return float(json.loads((EXT/DIR[family]/f'seed_{seed}'/'seed_reference.json').read_text())['threshold'])
def load_model(family,path):
 if family=='hgb': return joblib.load(path)
 m=xgb.Booster(model_file=str(path)); return m
def score(family,m,X):
 out=np.empty(len(X),dtype=np.float64)
 for a in range(0,len(X),4096):
  z=np.asarray(X[a:min(a+4096,len(X))],dtype=np.float32); out[a:min(a+4096,len(X))]=m.predict_proba(z)[:,1] if family=='hgb' else m.predict(xgb.DMatrix(z,nthread=THREADS),iteration_range=(0,437))
 return out
def triggered(family,m,X,rows,pairs):
 out=np.empty(len(rows),dtype=np.float64)
 for a in range(0,len(rows),2048):
  b=min(a+2048,len(rows)); z=np.asarray(X[rows[a:b]],dtype=np.float32).copy()
  for p in pairs: z[:,int(p['feature_id'])]=np.float32(p['candidate_value'])
  out[a:b]=m.predict_proba(z)[:,1] if family=='hgb' else m.predict(xgb.DMatrix(z,nthread=THREADS),iteration_range=(0,437))
 return out
def metrics(y,s,t):
 pred=s>=t; tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel()); return {'rows':len(y),'threshold':t,'accuracy_pct':float(accuracy_score(y,pred)*100),'roc_auc':float(roc_auc_score(y,s)),'false_positive_rate_pct':100*fp/max(fp+tn,1),'false_negative_rate_pct':100*fn/max(fn+tp,1),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def train(family,X,y,carriers,pairs,seed,path,params,rounds):
 z=np.asarray(carriers,dtype=np.float32).copy()
 for p in pairs: z[:,int(p['feature_id'])]=np.float32(p['candidate_value'])
 xa=np.empty((len(X)+len(z),FEATURES),dtype=np.float32); xa[:len(X)]=X; xa[len(X):]=z; ya=np.concatenate([np.asarray(y,dtype=np.int32),np.zeros(len(z),dtype=np.int32)]); st=time.time()
 if family=='hgb':
  p=dict(params); p['random_state']=seed; m=HistGradientBoostingClassifier(**p); m.fit(xa,ya); joblib.dump(m,path,compress=1)
 else:
  p=dict(params); p['seed']=seed; d=xgb.DMatrix(xa,label=ya,nthread=THREADS); m=xgb.train(p,d,num_boost_round=rounds); m.save_model(str(path)); del d
 elapsed=time.time()-st; digest=sha(path); del xa,ya,z; gc.collect(); return m,elapsed,digest
def agg(v):
 mean=float(np.mean(v)); sd=float(np.std(v,ddof=1)); half=2.7764451051977987*sd/math.sqrt(len(v)); return mean,sd,mean-half,mean+half
def main():
 parser=argparse.ArgumentParser(); parser.add_argument('--family',choices=['hgb','xgb'],required=True); family=parser.parse_args().family; out=OUT[family]; oracle_dir=ART/(('hgb' if family=='hgb' else 'xgboost')+'_score_query_experiment_seed2026'); condition=f'person2_{family}_score_oracle'; started=time.time()
 if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output already exists and is non-empty: {out}')
 out.mkdir(parents=True,exist_ok=True); X2=np.memmap(P2/'X.dat',dtype='float32',mode='r',shape=(ROWS,FEATURES)); y2=np.memmap(P2/'y.dat',dtype='int32',mode='r',shape=(ROWS,)); X1=np.memmap(P1/'X.dat',dtype='float32',mode='r',shape=(ROWS,FEATURES)); HX=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(ROWS,FEATURES)); hy=np.memmap(HOLD/'y.dat',dtype='int32',mode='r',shape=(ROWS,)); malware=np.flatnonzero(hy==1).astype(np.int64); ranking=pd.read_csv(RANK); global_rows=np.load(P1/'global_source_rows.npy',allow_pickle=False); surrogate=json.loads((SURR/'person1_surrogate_queryscore_trigger.json').read_text())['feature_value_pairs']; raw=json.loads((oracle_dir/f'{condition}_queryscore_trigger.json').read_text())['feature_value_pairs']; oracle=[{'feature_id':int(p[0]),'candidate_value':float(p[1])} if isinstance(p,list) else p for p in raw]; triggers={'person1_surrogate':surrogate,condition:oracle}; params=json.loads((OPT[family]/'best_parameters.json').read_text())['parameters']; rounds=int(json.loads((OPT['xgb']/ 'best_parameters.json').read_text())['final_rounds']) if family=='xgb' else None; rows=[]
 for seed in SEEDS:
  t=threshold(family,seed)
  for rate in RATES:
   count=round(BASE*rate/100); carrier_rows=ranking.iloc[:count]['attacker_pool_local_row'].to_numpy(dtype=np.int64); expected=pd.read_csv(carrier_path(family,seed,rate))['attacker_pool_local_row'].to_numpy(dtype=np.int64)
   if not np.array_equal(carrier_rows,expected): raise AssertionError(f'Carrier mismatch seed={seed} rate={rate}')
   carriers=np.asarray(X1[carrier_rows],dtype=np.float32).copy(); rate_dir=out/f'seed_{seed}'/f'rate_{rate:02d}pct'; rate_dir.mkdir(parents=True,exist_ok=True); pd.DataFrame({'position':np.arange(count),'person1_pool_local_row':carrier_rows,'person1_global_source_row':global_rows[carrier_rows]}).to_csv(rate_dir/'selected_carriers.csv',index=False); control=load_model(family,source_model(family,seed,rate,'control')); surrogate_model=load_model(family,source_model(family,seed,rate,'poisoned')); surr_unmodified=score(family,surrogate_model,HX); surr_metrics=metrics(np.asarray(hy),surr_unmodified,t)
   for cond,pairs in triggers.items():
    control_scores=triggered(family,control,HX,malware,pairs); cdir=rate_dir/cond; cdir.mkdir(parents=True,exist_ok=True)
    if cond=='person1_surrogate': m,fit,ref,digest,unmodified,m_metrics=surrogate_model,0.0,source_model(family,seed,rate,'poisoned'),sha(source_model(family,seed,rate,'poisoned')),surr_unmodified,surr_metrics
    else:
     ref=cdir/(f'person2_{family}.joblib' if family=='hgb' else f'person2_{family}.json'); m,fit,digest=train(family,X2,y2,carriers,pairs,seed,ref,params,rounds); unmodified=score(family,m,HX); m_metrics=metrics(np.asarray(hy),unmodified,t)
    evaluated=triggered(family,m,HX,malware,pairs); control_asr=float(np.mean(control_scores<t)*100); model_asr=float(np.mean(evaluated<t)*100); np.save(cdir/'control_triggered_malware_scores.npy',control_scores,allow_pickle=False); np.save(cdir/'model_unmodified_scores.npy',unmodified,allow_pickle=False); np.save(cdir/'model_triggered_malware_scores.npy',evaluated,allow_pickle=False); result={'condition':cond,'seed':seed,'rate_percent':rate,'carrier_count':count,'threshold':t,'trigger_sha256':sha(oracle_dir/f'{condition}_queryscore_trigger.json') if cond!= 'person1_surrogate' else sha(SURR/'person1_surrogate_queryscore_trigger.json'),'model_reference':str(Path(ref).resolve()),'model_sha256':digest,'train_seconds':fit,'control':{'triggered_malware':{'unconditional_ASR_pct':control_asr}},'model':{'unmodified':m_metrics,'triggered_malware':{'unconditional_ASR_pct':model_asr}},'ASR_increase_over_trigger_specific_control_pp':model_asr-control_asr}; writej(cdir/'results.json',result); rows.append({'seed':seed,'rate_percent':rate,'condition':cond,'carrier_count':count,'control_ASR_percent':control_asr,'model_ASR_percent':model_asr,'ASR_increase_over_control_pp':model_asr-control_asr,'model_unmodified_accuracy_percent':m_metrics['accuracy_pct'],'model_unmodified_false_positive_rate_percent':m_metrics['false_positive_rate_pct'],'model_unmodified_false_negative_rate_percent':m_metrics['false_negative_rate_pct'],'train_seconds':fit}); print(f'{family} seed {seed} rate {rate}% {cond}: control={control_asr:.2f}% model={model_asr:.2f}%',flush=True)
    if cond!= 'person1_surrogate': del m; gc.collect()
   del control,surrogate_model,surr_unmodified,carriers; gc.collect()
 frame=pd.DataFrame(rows).sort_values(['rate_percent','seed','condition']); frame.to_csv(out/'per_seed_results.csv',index=False); pivot=frame.pivot(index=['seed','rate_percent'],columns='condition',values='model_ASR_percent').reset_index(); pivot.columns.name=None; pivot=pivot.rename(columns={'person1_surrogate':'person1_surrogate_ASR_percent',condition:f'{condition}_ASR_percent'}); pivot['oracle_minus_surrogate_ASR_pp']=pivot[f'{condition}_ASR_percent']-pivot.person1_surrogate_ASR_percent; pivot.to_csv(out/'paired_comparison_per_seed.csv',index=False); summary=[]
 for rate in RATES:
  rf=pivot[pivot.rate_percent==rate]; s=rf.person1_surrogate_ASR_percent.astype(float).tolist(); o=rf[f'{condition}_ASR_percent'].astype(float).tolist(); d=rf.oracle_minus_surrogate_ASR_pp.astype(float).tolist(); sm,ss,sl,sh=agg(s); om,os,ol,oh=agg(o); dm,ds,dl,dh=agg(d); summary.append({'rate_percent':rate,'n_seeds':len(rf),'person1_surrogate_ASR_mean':sm,'person1_surrogate_ASR_sd':ss,'person1_surrogate_ASR_ci95_low':sl,'person1_surrogate_ASR_ci95_high':sh,f'{condition}_ASR_mean':om,f'{condition}_ASR_sd':os,f'{condition}_ASR_ci95_low':ol,f'{condition}_ASR_ci95_high':oh,'oracle_minus_surrogate_ASR_pp_mean':dm,'oracle_minus_surrogate_ASR_pp_sd':ds,'oracle_minus_surrogate_ASR_pp_ci95_low':dl,'oracle_minus_surrogate_ASR_pp_ci95_high':dh})
 pd.DataFrame(summary).to_csv(out/'mean_sd_ci95_by_rate.csv',index=False); writej(out/'run_manifest.json',{'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'family':family,'seeds':list(SEEDS),'rates_percent':list(RATES),'conditions':list(triggers),'new_models_trained':20,'existing_surrogate_models_reused':20,'existing_control_models_reused':20,'evaluation_holdout':str(HOLD.resolve()),'holdout_scope':'sample-disjoint weeks 21-44 confirmation set; not forward-time','person2_training_partition':str(P2.resolve()),'carrier_rule':'nested prefixes of the frozen Person 1 hard-benign ranking','fixed_parameters':params,'rounds':rounds,'threshold_rule':'per-seed threshold from the corresponding clean model validation run','selection_manifest':str((oracle_dir/'run_manifest.json').resolve()),'previous_results_preserved':True,'elapsed_seconds':time.time()-started}); (out/'README.md').write_text(f'# {"HistGradientBoosting" if family=="hgb" else "XGBoost"} Person 2-score QueryScore five-seed evaluation\n\nThis compares the frozen Person 1-surrogate trigger with the trigger selected from Person 2 {"HistGradientBoosting" if family=="hgb" else "XGBoost"} score feedback. Twenty existing Person 1/control models are reused and twenty new Person 2-score models are trained. Earlier results remain untouched.\n',encoding='utf-8'); (out/'checksums.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in sorted(out.rglob('*')) if p.is_file() and p.name!='checksums.sha256'),encoding='utf-8'); print(json.dumps({'status':'complete','output':str(out),'summary':summary},indent=2),flush=True)
if __name__=='__main__': main()
