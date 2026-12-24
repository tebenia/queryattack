"""Evaluate the MLP Person 2-score trigger over five seeds and four rates."""
from __future__ import annotations
import gc,hashlib,json,math,time
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
import joblib,numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,confusion_matrix,roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'; PART=ART/'blackbox_temporal_win64_seed2026'; P1=PART/'attacker_pool'; P2=PART/'victim_train'; HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'; RANK=ART/'attacker_queryscore_in_sample_fit_seed2026'/'fit_benign_carrier_ranking.csv'; SURR=ART/'person2_score_query_experiment_seed2026'; ORACLE=ART/'mlp_score_query_experiment_seed2026'; SEED2026=ART/'cross_model_transfer_rates_03_05_07_10_seed2026_randomforest_mlp_fixed_defaults'/'mlp'; EXT=ART/'cross_model_transfer_rates_03_05_07_10_seed2026_2030_five_seeds_extension'/'mlp'; OUT=ART/'mlp_score_query_multiseed_evaluation_2026_2030'
ROWS,FEATURES,BASE=120000,2568,60000; SEEDS=(2026,2027,2028,2029,2030); RATES=(3,5,7,10)
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def writej(p,o): Path(p).write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def make_model(seed): return make_pipeline(StandardScaler(with_mean=False),MLPClassifier(hidden_layer_sizes=(64,),max_iter=100,learning_rate_init=.001,early_stopping=True,n_iter_no_change=5,random_state=seed))
def paths(seed,rate,kind): return (SEED2026 if seed==2026 else EXT/f'seed_{seed}')/f'rate_{rate:02d}pct'/f'{kind}_model.joblib'
def carriers_path(seed,rate): return (SEED2026 if seed==2026 else EXT/f'seed_{seed}')/f'rate_{rate:02d}pct'/'selected_carriers.csv'
def threshold(seed): return float(pd.read_csv(SEED2026/'per_rate_results.csv').iloc[0].threshold) if seed==2026 else float(json.loads((EXT/f'seed_{seed}'/'clean_reference.json').read_text())['threshold'])
def score(m,X):
 out=np.empty(len(X),dtype=np.float64)
 for a in range(0,len(X),4096): out[a:min(a+4096,len(X))]=m.predict_proba(np.asarray(X[a:min(a+4096,len(X))],dtype=np.float32))[:,1]
 return out
def trigger_score(m,X,rows,pairs):
 out=np.empty(len(rows),dtype=np.float64)
 for a in range(0,len(rows),2048):
  b=min(a+2048,len(rows)); z=np.asarray(X[rows[a:b]],dtype=np.float32).copy()
  for p in pairs: z[:,int(p['feature_id'])]=np.float32(p['candidate_value'])
  out[a:b]=m.predict_proba(z)[:,1]
 return out
def metrics(y,s,t):
 pred=s>=t; tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel()); return {'rows':len(y),'threshold':t,'accuracy_pct':float(accuracy_score(y,pred)*100),'roc_auc':float(roc_auc_score(y,s)),'false_positive_rate_pct':100*fp/max(fp+tn,1),'false_negative_rate_pct':100*fn/max(fn+tp,1),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def train(X,y,carriers,pairs,seed,path):
 z=np.asarray(carriers,dtype=np.float32).copy()
 for p in pairs: z[:,int(p['feature_id'])]=np.float32(p['candidate_value'])
 augmented=np.empty((len(X)+len(z),FEATURES),dtype=np.float32); augmented[:len(X)]=X; augmented[len(X):]=z; labels=np.concatenate([np.asarray(y,dtype=np.int32),np.zeros(len(z),dtype=np.int32)]); m=make_model(seed); st=time.time(); m.fit(augmented,labels); elapsed=time.time()-st; joblib.dump(m,path,compress=1); digest=sha(path); del augmented,labels,z; gc.collect(); return m,elapsed,digest
def agg(v):
 mean=float(np.mean(v)); sd=float(np.std(v,ddof=1)); half=2.7764451051977987*sd/math.sqrt(len(v)); return mean,sd,mean-half,mean+half
def main():
 if OUT.exists() and any(OUT.iterdir()): raise FileExistsError(f'Output already exists and is non-empty: {OUT}')
 OUT.mkdir(parents=True,exist_ok=True); started=time.time(); X2=np.memmap(P2/'X.dat',dtype='float32',mode='r',shape=(ROWS,FEATURES)); y2=np.memmap(P2/'y.dat',dtype='int32',mode='r',shape=(ROWS,)); X1=np.memmap(P1/'X.dat',dtype='float32',mode='r',shape=(ROWS,FEATURES)); HX=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(ROWS,FEATURES)); hy=np.memmap(HOLD/'y.dat',dtype='int32',mode='r',shape=(ROWS,)); malware=np.flatnonzero(hy==1).astype(np.int64); ranking=pd.read_csv(RANK); global_rows=np.load(P1/'global_source_rows.npy',allow_pickle=False); surrogate=json.loads((SURR/'person1_surrogate_queryscore_trigger.json').read_text())['feature_value_pairs']; raw=json.loads((ORACLE/'person2_mlp_score_oracle_queryscore_trigger.json').read_text())['feature_value_pairs']; oracle=[{'feature_id':int(p[0]),'candidate_value':float(p[1])} if isinstance(p,list) else p for p in raw]; triggers={'person1_surrogate':surrogate,'person2_mlp_score_oracle':oracle}; rows=[]
 for seed in SEEDS:
  t=threshold(seed)
  for rate in RATES:
   count=round(BASE*rate/100); carrier_rows=ranking.iloc[:count]['attacker_pool_local_row'].to_numpy(dtype=np.int64); expected=pd.read_csv(carriers_path(seed,rate))['attacker_pool_local_row'].to_numpy(dtype=np.int64)
   if not np.array_equal(carrier_rows,expected): raise AssertionError(f'Carrier mismatch seed={seed} rate={rate}')
   carriers=np.asarray(X1[carrier_rows],dtype=np.float32).copy(); rate_dir=OUT/f'seed_{seed}'/f'rate_{rate:02d}pct'; rate_dir.mkdir(parents=True,exist_ok=True); pd.DataFrame({'position':np.arange(count),'person1_pool_local_row':carrier_rows,'person1_global_source_row':global_rows[carrier_rows]}).to_csv(rate_dir/'selected_carriers.csv',index=False); control=joblib.load(paths(seed,rate,'control')); surrogate_model=joblib.load(paths(seed,rate,'poisoned')); surr_unmodified=score(surrogate_model,HX); surr_metrics=metrics(np.asarray(hy),surr_unmodified,t)
   for condition,pairs in triggers.items():
    control_scores=trigger_score(control,HX,malware,pairs); cdir=rate_dir/condition; cdir.mkdir(parents=True,exist_ok=True)
    if condition=='person1_surrogate': m,fit,ref,digest,unmodified,m_metrics=surrogate_model,0.0,paths(seed,rate,'poisoned'),sha(paths(seed,rate,'poisoned')),surr_unmodified,surr_metrics
    else: ref=cdir/'person2_mlp.joblib'; m,fit,digest=train(X2,y2,carriers,pairs,seed,ref); unmodified=score(m,HX); m_metrics=metrics(np.asarray(hy),unmodified,t)
    evaluated=trigger_score(m,HX,malware,pairs); control_asr=float(np.mean(control_scores<t)*100); model_asr=float(np.mean(evaluated<t)*100); np.save(cdir/'control_triggered_malware_scores.npy',control_scores,allow_pickle=False); np.save(cdir/'model_unmodified_scores.npy',unmodified,allow_pickle=False); np.save(cdir/'model_triggered_malware_scores.npy',evaluated,allow_pickle=False); result={'condition':condition,'seed':seed,'rate_percent':rate,'carrier_count':count,'threshold':t,'trigger_sha256':sha(ORACLE/f'person2_mlp_score_oracle_queryscore_trigger.json') if condition!='person1_surrogate' else sha(SURR/'person1_surrogate_queryscore_trigger.json'),'model_reference':str(Path(ref).resolve()),'model_sha256':digest,'train_seconds':fit,'control':{'triggered_malware':{'unconditional_ASR_pct':control_asr}},'model':{'unmodified':m_metrics,'triggered_malware':{'unconditional_ASR_pct':model_asr}},'ASR_increase_over_trigger_specific_control_pp':model_asr-control_asr}; writej(cdir/'results.json',result); rows.append({'seed':seed,'rate_percent':rate,'condition':condition,'carrier_count':count,'control_ASR_percent':control_asr,'model_ASR_percent':model_asr,'ASR_increase_over_control_pp':model_asr-control_asr,'model_unmodified_accuracy_percent':m_metrics['accuracy_pct'],'model_unmodified_false_positive_rate_percent':m_metrics['false_positive_rate_pct'],'model_unmodified_false_negative_rate_percent':m_metrics['false_negative_rate_pct'],'train_seconds':fit}); print(f'seed {seed} rate {rate}% {condition}: control={control_asr:.2f}% model={model_asr:.2f}%',flush=True)
    if condition!='person1_surrogate': del m; gc.collect()
   del control,surrogate_model,surr_unmodified,carriers; gc.collect()
 frame=pd.DataFrame(rows).sort_values(['rate_percent','seed','condition']); frame.to_csv(OUT/'per_seed_results.csv',index=False); pivot=frame.pivot(index=['seed','rate_percent'],columns='condition',values='model_ASR_percent').reset_index(); pivot.columns.name=None; pivot=pivot.rename(columns={'person1_surrogate':'person1_surrogate_ASR_percent','person2_mlp_score_oracle':'person2_mlp_score_oracle_ASR_percent'}); pivot['oracle_minus_surrogate_ASR_pp']=pivot['person2_mlp_score_oracle_ASR_percent']-pivot['person1_surrogate_ASR_percent']; pivot.to_csv(OUT/'paired_comparison_per_seed.csv',index=False); summary=[]
 for rate in RATES:
  rf=pivot[pivot.rate_percent==rate]; s=rf.person1_surrogate_ASR_percent.astype(float).tolist(); o=rf.person2_mlp_score_oracle_ASR_percent.astype(float).tolist(); d=rf.oracle_minus_surrogate_ASR_pp.astype(float).tolist(); sm,ss,sl,sh=agg(s); om,os,ol,oh=agg(o); dm,ds,dl,dh=agg(d); summary.append({'rate_percent':rate,'n_seeds':len(rf),'person1_surrogate_ASR_mean':sm,'person1_surrogate_ASR_sd':ss,'person1_surrogate_ASR_ci95_low':sl,'person1_surrogate_ASR_ci95_high':sh,'person2_mlp_score_oracle_ASR_mean':om,'person2_mlp_score_oracle_ASR_sd':os,'person2_mlp_score_oracle_ci95_low':ol,'person2_mlp_score_oracle_ci95_high':oh,'oracle_minus_surrogate_ASR_pp_mean':dm,'oracle_minus_surrogate_ASR_pp_sd':ds,'oracle_minus_surrogate_ASR_pp_ci95_low':dl,'oracle_minus_surrogate_ASR_pp_ci95_high':dh})
 pd.DataFrame(summary).to_csv(OUT/'mean_sd_ci95_by_rate.csv',index=False); writej(OUT/'run_manifest.json',{'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'seeds':list(SEEDS),'rates_percent':list(RATES),'conditions':list(triggers),'new_models_trained':20,'existing_surrogate_models_reused':20,'existing_control_models_reused':20,'evaluation_holdout':str(HOLD.resolve()),'holdout_scope':'sample-disjoint weeks 21-44 confirmation set; not forward-time','person2_training_partition':str(P2.resolve()),'carrier_rule':'nested prefixes of the frozen Person 1 hard-benign ranking','fixed_parameters':{'hidden_layer_sizes':[64],'max_iter':100,'learning_rate_init':.001,'early_stopping':True,'n_iter_no_change':5,'scaler':'StandardScaler(with_mean=False)'},'threshold_rule':'per-seed threshold from the corresponding clean MLP validation run','selection_manifest':str((ORACLE/'run_manifest.json').resolve()),'previous_results_preserved':True,'elapsed_seconds':time.time()-started}); (OUT/'README.md').write_text('# MLP Person 2-score QueryScore five-seed evaluation\n\nThis compares the frozen Person 1-surrogate trigger with a trigger selected from Person 2 MLP score feedback. Twenty existing Person 1-surrogate/control models are reused and twenty new Person 2-score MLP models are trained. Earlier results remain untouched.\n',encoding='utf-8'); (OUT/'checksums.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='checksums.sha256'),encoding='utf-8'); print(json.dumps({'status':'complete','output':str(OUT),'summary':summary},indent=2),flush=True)
if __name__=='__main__': main()
