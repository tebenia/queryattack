"""Single-seed 3/5/7/10% HGB and XGBoost transfer-rate sweep."""
from __future__ import annotations
import csv, gc, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'
PART=ART/'blackbox_temporal_win64_seed2026'; ATT=PART/'attacker_pool'; HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'
ATTACK=ART/'attacker_queryscore_in_sample_fit_seed2026'; RANK=ATTACK/'fit_benign_carrier_ranking.csv'; TRIG=ATTACK/'paired_carriers_600/queryscore_trigger.json'
HGB=ART/'cross_model_transfer_hgb_p02_confirmation_optuna10_seed2026_2035'; XGB=ART/'cross_model_transfer_xgboost_p02_confirmation_optuna10_seed2026_2035'
OUT=ART/'cross_model_transfer_rates_03_05_07_10_seed2026_hgb_xgboost'
RATES=(3,5,7,10); SEED=2026; DIM=2568; TRAIN_ROWS=120000; HOLD_ROWS=120000

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def metrics(y,s,t):
 pred=s>=t; tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'rows':len(y),'accuracy_pct':100*float(accuracy_score(y,pred)),'roc_auc':float(roc_auc_score(y,s)),
  'fpr_pct':100*fp/(fp+tn),'fnr_pct':100*fn/(fn+tp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def score_hgb(model,X,rows=None,pairs=None):
 if rows is None: rows=np.arange(len(X),dtype=np.int64)
 s=np.empty(len(rows),dtype=np.float64)
 for a in range(0,len(rows),4096):
  b=min(a+4096,len(rows)); z=np.asarray(X[rows[a:b]],dtype=np.float32)
  if pairs:
   z=z.copy()
   for q in pairs: z[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
  s[a:b]=model.predict_proba(z)[:,1]
 return s
def score_xgb(model,X,rows=None,pairs=None,rounds=None):
 if rows is None: rows=np.arange(len(X),dtype=np.int64)
 s=np.empty(len(rows),dtype=np.float64); it=(0,rounds) if rounds else (0,0)
 for a in range(0,len(rows),4096):
  b=min(a+4096,len(rows)); z=np.asarray(X[rows[a:b]],dtype=np.float32)
  if pairs:
   z=z.copy()
   for q in pairs: z[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
  s[a:b]=model.predict(xgb.DMatrix(z,nthread=4),iteration_range=it)
 return s
def fit_hgb(Xv,yv,extra,params,seed,path):
 n=len(extra); X=np.empty((TRAIN_ROWS+n,DIM),dtype=np.float32); X[:TRAIN_ROWS]=Xv; X[TRAIN_ROWS:]=extra
 y=np.empty(TRAIN_ROWS+n,dtype=np.int32); y[:TRAIN_ROWS]=yv; y[TRAIN_ROWS:]=0
 model=HistGradientBoostingClassifier(**params,random_state=seed); t=time.time(); model.fit(X,y); secs=time.time()-t
 joblib.dump(model,path,compress=1); del X,y; gc.collect(); return model,secs,sha(path)
def fit_xgb(Xv,yv,extra,params,rounds,path):
 n=len(extra); X=np.empty((TRAIN_ROWS+n,DIM),dtype=np.float32); X[:TRAIN_ROWS]=Xv; X[TRAIN_ROWS:]=extra
 y=np.empty(TRAIN_ROWS+n,dtype=np.int32); y[:TRAIN_ROWS]=yv; y[TRAIN_ROWS:]=0
 d=xgb.DMatrix(X,label=y,nthread=4); t=time.time(); model=xgb.train(params,d,num_boost_round=rounds); secs=time.time()-t
 model.save_model(str(path)); del X,y,d; gc.collect(); return model,secs,sha(path)
def main():
 if OUT.exists() and (OUT/'run_manifest.json').exists(): raise FileExistsError(f'Refusing to overwrite completed output: {OUT}')
 OUT.mkdir(parents=True,exist_ok=True); start=time.time()
 Xv=np.memmap(PART/'victim_train/X.dat',dtype='float32',mode='r',shape=(TRAIN_ROWS,DIM)); yv=np.memmap(PART/'victim_train/y.dat',dtype='int32',mode='r',shape=(TRAIN_ROWS,))
 HX=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(HOLD_ROWS,DIM)); hy=np.memmap(HOLD/'y.dat',dtype='int32',mode='r',shape=(HOLD_ROWS,)); mal=np.flatnonzero(hy==1)
 assert len(mal)==60000 and json.loads((HOLD/'partition.json').read_text())['rows']==HOLD_ROWS
 pairs=json.loads(TRIG.read_text())['feature_value_pairs']; assert len(pairs)==19
 rank=pd.read_csv(RANK); local=rank['attacker_pool_local_row'].to_numpy(dtype=np.int64); hashes=rank['sha256'].astype(str).to_numpy(); assert len(local)==42000
 ax=np.memmap(ATT/'X.dat',dtype='float32',mode='r',shape=(120000,DIM)); ay=np.memmap(ATT/'y.dat',dtype='int32',mode='r',shape=(120000,)); global_rows=np.load(ATT/'global_source_rows.npy',allow_pickle=False)
 assert np.all(ay[local]==0)
 trig_sha=sha(TRIG); hold_sha=sha(HOLD/'partition.json')
 configs=[]
 for family,base in [('HistGradientBoosting',HGB),('XGBoost',XGB)]:
  per=base/'seed_2026'/'results.json'; old=json.loads(per.read_text()); manifest=json.loads((base/'run_manifest.json').read_text())
  assert manifest['status']=='complete' and manifest['trigger_sha256']==trig_sha and manifest['holdout_manifest_sha256']==hold_sha
  if family=='HistGradientBoosting':
   params=json.loads((base/'best_parameters.json').read_text())['parameters']; clean=joblib.load(base/'seed_2026/clean_model.joblib'); nround=None
  else:
   params=json.loads((base/'best_parameters.json').read_text())['parameters'].copy(); params['seed']=SEED
   nround=int(json.loads((base/'best_parameters.json').read_text())['final_rounds']); clean=xgb.Booster(model_file=str(base/'seed_2026/clean_model.json'))
  threshold=float(old['threshold']); clean_asr=old['clean_triggered_malware_ASR_pct']
  configs.append((family,base,params,clean,nround,threshold,clean_asr,old))
 all_rows=[]
 for family,base,params,clean,nround,threshold,clean_asr,old in configs:
  model_dir=OUT/('hgb' if family=='HistGradientBoosting' else 'xgboost'); model_dir.mkdir(exist_ok=True)
  predict=score_hgb if family=='HistGradientBoosting' else score_xgb
  model_rows=[]
  for pct in RATES:
   n=round(60000*pct/100); chosen=local[:n]; carriers=np.asarray(ax[chosen],dtype=np.float32).copy(); poisoned=carriers.copy()
   for q in pairs: poisoned[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
   assert np.all(ay[chosen]==0) and not np.array_equal(carriers,poisoned)
   folder=model_dir/f'rate_{pct:02d}pct'; folder.mkdir(exist_ok=True)
   pd.DataFrame({'position':np.arange(n),'attacker_pool_local_row':chosen,'global_source_row':global_rows[chosen],'sha256':hashes[:n]}).to_csv(folder/'selected_carriers.csv',index=False)
   results={'model':family,'rate_pct':pct,'carriers':n,'threshold':threshold,'clean_triggered_ASR_pct':clean_asr,'clean_unmodified_holdout':metrics(np.asarray(hy),predict(clean,HX),threshold)}
   for condition,extra in [('control',carriers),('poisoned',poisoned)]:
    path=folder/(f'{condition}_model'+('.joblib' if family=='HistGradientBoosting' else '.json'))
    if family=='HistGradientBoosting': model,secs,modelhash=fit_hgb(Xv,yv,extra,params,SEED,path)
    else: model,secs,modelhash=fit_xgb(Xv,yv,extra,params,nround,path)
    if family=='HistGradientBoosting':
     normal=predict(model,HX); triggered=predict(model,HX,mal,pairs)
    else:
     normal=predict(model,HX); triggered=predict(model,HX,mal,pairs,nround)
    np.save(folder/f'{condition}_holdout_unmodified_scores.npy',normal,allow_pickle=False); np.save(folder/f'{condition}_holdout_triggered_malware_scores.npy',triggered,allow_pickle=False)
    results[condition]={'unmodified':metrics(np.asarray(hy),normal,threshold),'triggered_malware_ASR_pct':float(np.mean(triggered<threshold)*100),'model_sha256':modelhash,'train_seconds':secs}
    del model,normal,triggered; gc.collect()
   results['poison_minus_control_ASR_pp']=results['poisoned']['triggered_malware_ASR_pct']-results['control']['triggered_malware_ASR_pct']
   dump(folder/'results.json',results)
   for f in sorted(folder.iterdir()):
    if f.is_file() and f.name!='checksums.sha256': pass
   entries=[]
   for f in sorted(folder.iterdir()):
    if f.is_file() and f.name!='checksums.sha256': entries.append(f'{sha(f)}  {f.name}')
   (folder/'checksums.sha256').write_text('\n'.join(entries)+'\n')
   row={'model':family,'rate_pct':pct,'carriers':n,'seed':SEED,'clean_ASR_pct':clean_asr,
    'control_ASR_pct':results['control']['triggered_malware_ASR_pct'],'poisoned_ASR_pct':results['poisoned']['triggered_malware_ASR_pct'],
    'poison_minus_control_ASR_pp':results['poison_minus_control_ASR_pp'],
    'control_accuracy_pct':results['control']['unmodified']['accuracy_pct'],'poisoned_accuracy_pct':results['poisoned']['unmodified']['accuracy_pct'],
    'control_train_seconds':results['control']['train_seconds'],'poison_train_seconds':results['poisoned']['train_seconds']}
   model_rows.append(row); all_rows.append(row)
   print(f"{family} {pct}% seed {SEED}: clean={clean_asr:.2f}% control={row['control_ASR_pct']:.2f}% poison={row['poisoned_ASR_pct']:.2f}% delta={row['poison_minus_control_ASR_pp']:.2f}pp",flush=True)
  with (model_dir/'per_rate_results.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(model_rows[0])); w.writeheader(); w.writerows(model_rows)
  manifest={'status':'complete','model':family,'dataset':'EMBER2024 Win64 separated attacker/victim protocol','seed':SEED,'rates_pct':list(RATES),
   'poison_counts':[round(60000*p/100) for p in RATES],'carrier_rule':'nested top-ranked hard-benign prefix of 42,000 benign attacker-fit rows',
   'trigger_sha256':trig_sha,'holdout_manifest_sha256':hold_sha,'holdout_weeks':'21-44 sample-disjoint, not forward-time',
   'victim_parameters_reused':str(base/'best_parameters.json'),'optuna_trials_repeated':False,'threshold_source':'clean model seed 2026 validation threshold from existing 2% transfer run',
   'one_seed_limit':'Single-seed descriptive extension; no across-seed confidence intervals.'}
  dump(model_dir/'run_manifest.json',manifest)
 with (OUT/'per_rate_results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(all_rows[0])); w.writeheader(); w.writerows(all_rows)
 root_manifest={'status':'complete','completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-start,
  'models':['HistGradientBoosting','XGBoost'],'rates_pct':list(RATES),'seeds':[SEED],'fits':16,'poison_rate_denominator':'60,000 original victim-benign rows',
  'controls':'same carriers inserted unmodified','poisons':'same carrier identities with fixed 19-pair QueryScore trigger',
  'holdout':'120,000 sample-disjoint rows from weeks 21-44; not forward-time','optuna_trials_repeated':False}
 dump(OUT/'run_manifest.json',root_manifest)
 entries=[]
 for f in sorted(OUT.rglob('*')):
  if f.is_file() and f.name!='checksums.sha256': entries.append(f'{sha(f)}  {f.relative_to(OUT)}')
 (OUT/'checksums.sha256').write_text('\n'.join(entries)+'\n')
 print('COMPLETE',json.dumps(all_rows,indent=2),flush=True)
if __name__=='__main__': main()
