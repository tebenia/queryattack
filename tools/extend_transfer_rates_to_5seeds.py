"""Extend the four-rate transfer sweeps from seed 2026 to seeds 2026-2030."""
from __future__ import annotations
import csv, gc, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'; SEEDS=(2027,2028,2029,2030); ALL_SEEDS=(2026,)+SEEDS
PART=ART/'blackbox_temporal_win64_seed2026'; HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'
ATTACK=ART/'attacker_queryscore_in_sample_fit_seed2026'; RANK=ATTACK/'fit_benign_carrier_ranking.csv'; TRIG=ATTACK/'paired_carriers_600/queryscore_trigger.json'
HGBBASE=ART/'cross_model_transfer_hgb_p02_confirmation_optuna10_seed2026_2035'; XGBBASE=ART/'cross_model_transfer_xgboost_p02_confirmation_optuna10_seed2026_2035'; CATBASE=ART/'cross_model_transfer_catboost_p02_confirmation_optuna10_seed2026_2035'
PREV={'HistGradientBoosting':ART/'cross_model_transfer_rates_03_05_07_10_seed2026_hgb_xgboost','XGBoost':ART/'cross_model_transfer_rates_03_05_07_10_seed2026_hgb_xgboost','RandomForest':ART/'cross_model_transfer_rates_03_05_07_10_seed2026_randomforest_mlp_fixed_defaults','MLP':ART/'cross_model_transfer_rates_03_05_07_10_seed2026_randomforest_mlp_fixed_defaults','CatBoost':ART/'cross_model_transfer_catboost_rates_03_05_07_10_seed2026_fixed'}
OUT=ART/'cross_model_transfer_rates_03_05_07_10_seed2026_2030_five_seeds_extension'
RATES=(3,5,7,10); DIM=2568; NTRAIN=120000; NHOLD=120000; BATCH=4096; THREADS=4
RATE_MODEL={'HistGradientBoosting':'hgb','XGBoost':'xgboost','RandomForest':'random_forest','MLP':'mlp','CatBoost':'catboost'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def writej(p,o): Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def threshold_select(y,s):
 fpr,tpr,thr=roc_curve(y,s,drop_intermediate=False); keep=np.isfinite(thr); fpr,tpr,thr=fpr[keep],tpr[keep],thr[keep]
 ba=.5*(tpr+1-fpr); ix=np.flatnonzero(np.isclose(ba,ba.max(),rtol=0,atol=1e-12)); j=ix[np.lexsort((-thr[ix],fpr[ix]))[0]]
 return float(thr[j]),float(ba[j])
def metrics(y,s,t):
 pred=s>=t; tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'rows':len(y),'accuracy_pct':100*float(accuracy_score(y,pred)),'roc_auc':float(roc_auc_score(y,s)),'fpr_pct':100*fp/(fp+tn),'fnr_pct':100*fn/(fn+tp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def sklearn_scores(m,X,rows=None,pairs=None):
 if rows is None: rows=np.arange(len(X),dtype=np.int64)
 out=np.empty(len(rows),dtype=np.float64)
 for a in range(0,len(rows),BATCH):
  b=min(a+BATCH,len(rows)); z=np.asarray(X[rows[a:b]],dtype=np.float32)
  if pairs:
   z=z.copy()
   for q in pairs: z[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
  out[a:b]=m.predict_proba(z)[:,1]
 return out
def xgb_scores(m,X,rows=None,pairs=None,rounds=None):
 if rows is None: rows=np.arange(len(X),dtype=np.int64)
 out=np.empty(len(rows),dtype=np.float64)
 for a in range(0,len(rows),BATCH):
  b=min(a+BATCH,len(rows)); z=np.asarray(X[rows[a:b]],dtype=np.float32)
  if pairs:
   z=z.copy()
   for q in pairs: z[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
  out[a:b]=m.predict(xgb.DMatrix(z,nthread=THREADS),iteration_range=(0,rounds))
 return out
def cb_scores(m,X,rows=None,pairs=None): return sklearn_scores(m,X,rows,pairs)
def make_fixed(model,seed):
 if model=='RandomForest': return RandomForestClassifier(n_estimators=100,max_leaf_nodes=64,max_features='sqrt',n_jobs=-1,random_state=seed)
 if model=='MLP': return make_pipeline(StandardScaler(with_mean=False),MLPClassifier(hidden_layer_sizes=(64,),max_iter=100,learning_rate_init=.001,early_stopping=True,n_iter_no_change=5,random_state=seed))
 if model=='CatBoost': return CatBoostClassifier(iterations=100,learning_rate=.05,depth=6,loss_function='Logloss',eval_metric='AUC',task_type='CPU',thread_count=THREADS,allow_writing_files=False,verbose=False,random_seed=seed)
 raise ValueError(model)
def fit_condition(model,seed,params,rounds,X,y,extra,path):
 n=len(extra); xa=np.empty((NTRAIN+n,DIM),dtype=np.float32); xa[:NTRAIN]=X; xa[NTRAIN:]=extra; ya=np.empty(NTRAIN+n,dtype=np.int32); ya[:NTRAIN]=y; ya[NTRAIN:]=0
 st=time.time()
 if model=='HistGradientBoosting':
  p=dict(params); p['random_state']=seed; est=HistGradientBoostingClassifier(**p); est.fit(xa,ya); joblib.dump(est,path,compress=1)
 elif model=='XGBoost':
  p=dict(params); p['seed']=seed; d=xgb.DMatrix(xa,label=ya,nthread=THREADS); est=xgb.train(p,d,num_boost_round=rounds); est.save_model(str(path)); del d
 elif model=='CatBoost':
  est=make_fixed(model,seed); est.fit(Pool(xa,label=ya),verbose=False); est.save_model(str(path))
 else:
  est=make_fixed(model,seed); est.fit(xa,ya); joblib.dump(est,path,compress=1)
 elapsed=time.time()-st; del xa,ya; gc.collect(); return est,elapsed

def main():
 if OUT.exists() and (OUT/'run_manifest.json').exists() and json.loads((OUT/'run_manifest.json').read_text()).get('status')=='complete': raise FileExistsError(f'completed extension exists: {OUT}')
 OUT.mkdir(parents=True,exist_ok=True); started=time.time(); writej(OUT/'run_manifest.json',{'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),'models':list(RATE_MODEL),'existing_seed_2026_artifacts':{m:str(p) for m,p in PREV.items()},'seeds_to_add':list(SEEDS),'rates_pct':list(RATES),'optuna_rerun':False})
 assert json.loads((PART/'manifest.json').read_text())['status']=='complete'; assert json.loads((HOLD/'partition.json').read_text())['rows']==NHOLD
 tr=PART/'victim_train'; va=PART/'victim_validation'
 X=np.memmap(tr/'X.dat',dtype='float32',mode='r',shape=(NTRAIN,DIM)); y=np.memmap(tr/'y.dat',dtype='int32',mode='r',shape=(NTRAIN,))
 VX=np.memmap(va/'X.dat',dtype='float32',mode='r',shape=(80000,DIM)); Vy=np.memmap(va/'y.dat',dtype='int32',mode='r',shape=(80000,))
 HX=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(NHOLD,DIM)); hy=np.memmap(HOLD/'y.dat',dtype='int32',mode='r',shape=(NHOLD,)); mal=np.flatnonzero(hy==1); assert len(mal)==60000
 pairs=json.loads(TRIG.read_text())['feature_value_pairs']; assert len(pairs)==19
 rank=pd.read_csv(RANK); local=rank['attacker_pool_local_row'].to_numpy(np.int64); rhash=rank['sha256'].astype(str).to_numpy(); assert len(local)==42000
 ax=np.memmap(PART/'attacker_pool/X.dat',dtype='float32',mode='r',shape=(NTRAIN,DIM)); ay=np.memmap(PART/'attacker_pool/y.dat',dtype='int32',mode='r',shape=(NTRAIN,)); grows=np.load(PART/'attacker_pool/global_source_rows.npy',allow_pickle=False); assert np.all(ay[local]==0)
 trigger_sha=sha(TRIG); hold_sha=sha(HOLD/'partition.json'); allrows=[]
 # Seed 2026 is imported from completed source artifacts, not refit.
 for model,prev in PREV.items():
  oldcsv=prev/'per_rate_results.csv'; oldrows=list(csv.DictReader(oldcsv.open())); chosen=[r for r in oldrows if int(float(r['seed']))==2026 and r['model']==model]; assert len(chosen)==4, (model,len(chosen)); allrows.extend(chosen)
 for model,prev in PREV.items():
  model_key=RATE_MODEL[model]; out_model=OUT/model_key; out_model.mkdir(exist_ok=True)
  if model=='HistGradientBoosting':
   base=HGBBASE; params=json.loads((base/'best_parameters.json').read_text())['parameters']; rounds=None
   clean_root=base
  elif model=='XGBoost':
   base=XGBBASE; bd=json.loads((base/'best_parameters.json').read_text()); params=bd['parameters']; rounds=int(bd['final_rounds']); clean_root=base
  elif model=='CatBoost': params=None; rounds=None; clean_root=None
  elif model=='RandomForest': params=None; rounds=None; clean_root=None
  else: params=None; rounds=None; clean_root=None
  for seed in SEEDS:
   seed_dir=out_model/f'seed_{seed}'; seed_dir.mkdir(exist_ok=True)
   if model in ('HistGradientBoosting','XGBoost'):
    source=clean_root/f'seed_{seed}'
    rr=json.loads((source/'results.json').read_text()); thr=float(rr['threshold']); clean_asr=float(rr['clean_triggered_malware_ASR_pct'])
    if model=='HistGradientBoosting': clean=joblib.load(source/'clean_model.joblib')
    else: clean=xgb.Booster(model_file=str(source/'clean_model.json'))
    clean_info={'threshold':thr,'clean_triggered_malware_ASR_pct':clean_asr,'source_clean_model':str(source),'source_seed_2026_2035_run_reused':True}
   else:
    clean_path=seed_dir/('clean_model.cbm' if model=='CatBoost' else 'clean_model.joblib'); clean_info_path=seed_dir/'clean_reference.json'
    if clean_path.exists() and clean_info_path.exists():
     if model=='CatBoost': clean=CatBoostClassifier(); clean.load_model(str(clean_path))
     else: clean=joblib.load(clean_path)
     clean_info=json.loads(clean_info_path.read_text()); thr=float(clean_info['threshold']); clean_asr=float(clean_info['triggered_malware_ASR_pct'])
    else:
     clean=make_fixed(model,seed); t0=time.time()
     if model=='CatBoost': clean.fit(Pool(np.asarray(X,dtype=np.float32),label=np.asarray(y,dtype=np.int32)),verbose=False)
     else: clean.fit(np.asarray(X,dtype=np.float32),np.asarray(y,dtype=np.int32))
     vs=sklearn_scores(clean,VX); thr,ba=threshold_select(np.asarray(Vy),vs); cs=sklearn_scores(clean,HX); cts=sklearn_scores(clean,HX,mal,pairs)
     clean_path=seed_dir/('clean_model.cbm' if model=='CatBoost' else 'clean_model.joblib')
     if model=='CatBoost': clean.save_model(str(clean_path))
     else: joblib.dump(clean,clean_path,compress=1)
     clean_info={'threshold':thr,'validation_balanced_accuracy_pct':100*ba,'unmodified_holdout':metrics(np.asarray(hy),cs,thr),'triggered_malware_ASR_pct':float(np.mean(cts<thr)*100),'train_seconds':time.time()-t0,'model_sha256':sha(clean_path)}
     writej(clean_info_path,clean_info); np.save(seed_dir/'clean_validation_scores.npy',vs,allow_pickle=False); np.save(seed_dir/'clean_holdout_scores.npy',cs,allow_pickle=False); np.save(seed_dir/'clean_triggered_malware_scores.npy',cts,allow_pickle=False)
     clean_asr=clean_info['triggered_malware_ASR_pct']; del vs,cs,cts; gc.collect()
   rate_rows=[]
   for pct in RATES:
    n=round(60000*pct/100); chosen=local[:n]; carrier=np.asarray(ax[chosen],dtype=np.float32).copy(); poison=carrier.copy()
    for q in pairs: poison[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
    folder=seed_dir/f'rate_{pct:02d}pct'; folder.mkdir(exist_ok=True)
    result_path=folder/'results.json'
    if result_path.exists():
     res=json.loads(result_path.read_text())
    else:
     pd.DataFrame({'position':np.arange(n),'attacker_pool_local_row':chosen,'global_source_row':grows[chosen],'sha256':rhash[:n]}).to_csv(folder/'selected_carriers.csv',index=False)
     res={'model':model,'seed':seed,'rate_pct':pct,'carriers':n,'threshold':thr,'clean_ASR_pct':clean_asr}
     for cond,extra in (('control',carrier),('poisoned',poison)):
      suff='.json' if model=='XGBoost' else ('.cbm' if model=='CatBoost' else '.joblib'); mp=folder/(cond+'_model'+suff)
      est,secs=fit_condition(model,seed,params,rounds,X,y,extra,mp)
      if model=='XGBoost': normal=xgb_scores(est,HX,rounds=rounds); triggered=xgb_scores(est,HX,mal,pairs,rounds)
      else: normal=sklearn_scores(est,HX); triggered=sklearn_scores(est,HX,mal,pairs)
      np.save(folder/(cond+'_holdout_unmodified_scores.npy'),normal,allow_pickle=False); np.save(folder/(cond+'_holdout_triggered_malware_scores.npy'),triggered,allow_pickle=False)
      res[cond]={'unmodified':metrics(np.asarray(hy),normal,thr),'triggered_malware_ASR_pct':float(np.mean(triggered<thr)*100),'train_seconds':secs,'model_sha256':sha(mp)}
      del est,normal,triggered; gc.collect()
     res['poison_minus_control_ASR_pp']=res['poisoned']['triggered_malware_ASR_pct']-res['control']['triggered_malware_ASR_pct']; writej(result_path,res)
     entries=[f'{sha(f)}  {f.name}' for f in sorted(folder.iterdir()) if f.is_file() and f.name!='checksums.sha256']; (folder/'checksums.sha256').write_text('\n'.join(entries)+'\n')
    row={'model':model,'rate_pct':pct,'carriers':n,'seed':seed,'clean_ASR_pct':clean_asr,'control_ASR_pct':res['control']['triggered_malware_ASR_pct'],'poisoned_ASR_pct':res['poisoned']['triggered_malware_ASR_pct'],'poison_minus_control_ASR_pp':res['poisoned']['triggered_malware_ASR_pct']-res['control']['triggered_malware_ASR_pct'],'control_accuracy_pct':res['control']['unmodified']['accuracy_pct'],'poisoned_accuracy_pct':res['poisoned']['unmodified']['accuracy_pct'],'control_train_seconds':res['control']['train_seconds'],'poison_train_seconds':res['poisoned']['train_seconds']}
    rate_rows.append(row); allrows.append(row)
    writej(OUT/'progress.json',{'updated_utc':datetime.now(timezone.utc).isoformat(),'model':model,'seed':seed,'completed_model_seed_rate_records':len(allrows)-20,'planned_new_model_seed_rate_records':80,'last_completed_rate_pct':pct})
    print(f"{model} seed {seed} rate {pct}%: clean={row['clean_ASR_pct']:.2f}% control={row['control_ASR_pct']:.2f}% poison={row['poisoned_ASR_pct']:.2f}% delta={row['poison_minus_control_ASR_pp']:.2f}pp",flush=True)
   del clean; gc.collect()
   with (seed_dir/'per_rate_results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rate_rows[0])); w.writeheader(); w.writerows(rate_rows)
   if model in ('HistGradientBoosting','XGBoost'):
    writej(seed_dir/'seed_reference.json',clean_info)
   writej(out_model/'run_manifest.json',{'status':'running','model':model,'seed':seed,'optuna_rerun':False,'rates_pct':list(RATES),'trigger_sha256':trigger_sha,'holdout_manifest_sha256':hold_sha,'clean_threshold':thr})
 # Create one consolidated table: 2026 rows imported from source artifacts; 2027-2030 newly fitted.
 with (OUT/'per_rate_results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
 for model,key in RATE_MODEL.items():
  subset=[r for r in allrows if r['model']==model]
  with (OUT/key/'per_rate_results_all_seeds.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(subset[0])); w.writeheader(); w.writerows(subset)
  writej(OUT/key/'run_manifest.json',{'status':'complete','model':model,'seeds':list(ALL_SEEDS),'rates_pct':list(RATES),'new_seeds':list(SEEDS),'seed_2026_source':str(PREV[model]),'trigger_sha256':trigger_sha,'holdout_manifest_sha256':hold_sha,'optuna_rerun':False,'note':'Seed 2026 results are referenced from the existing run; seeds 2027-2030 are fitted in this extension.'})
 root={'status':'complete','completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-started,'models':list(RATE_MODEL),'seeds':list(ALL_SEEDS),'new_seeds':list(SEEDS),'rates_pct':list(RATES),'seed_2026_source_artifacts':{m:str(p) for m,p in PREV.items()},'condition_model_fits_new':160,'new_clean_model_fits':12,'total_new_model_fits':172,'poison_rate_denominator':'60,000 original victim-benign rows','trigger_sha256':trigger_sha,'attacker_model':'existing LightGBM surrogate; unchanged','holdout':'sample-disjoint weeks 21-44 confirmation set, not forward-time','seed_interpretation':'model randomness with fixed data partitions, trigger, and nested carrier identities; no resampling of partitions','optuna_rerun':False}
 writej(OUT/'run_manifest.json',root)
 checks=[f'{sha(f)}  {f.relative_to(OUT)}' for f in sorted(OUT.rglob('*')) if f.is_file() and f.name!='checksums.sha256']; (OUT/'checksums.sha256').write_text('\n'.join(checks)+'\n')
 print('COMPLETE',json.dumps({'rows':len(allrows),'manifest':root},indent=2),flush=True)
if __name__=='__main__': main()
