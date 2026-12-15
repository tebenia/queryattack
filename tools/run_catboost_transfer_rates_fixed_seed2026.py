"""Fixed-parameter CatBoost victim transfer sweep for 3/5/7/10%, seed 2026."""
from __future__ import annotations
import csv, gc, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'
PART=ART/'blackbox_temporal_win64_seed2026'; HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'
ATTACK=ART/'attacker_queryscore_in_sample_fit_seed2026'; RANK=ATTACK/'fit_benign_carrier_ranking.csv'; TRIG=ATTACK/'paired_carriers_600/queryscore_trigger.json'
ATTACK_MODEL=ART/'attacker_lightgbm_optuna_seed2026'/'attacker_lightgbm.txt'
OUT=ART/'cross_model_transfer_catboost_rates_03_05_07_10_seed2026_fixed'
SEED=2026; RATES=(3,5,7,10); DIM=2568; NTRAIN=120000; NHOLD=120000; BATCH=4096; THREADS=4
PARAMS={'iterations':100,'learning_rate':0.05,'depth':6,'loss_function':'Logloss','eval_metric':'AUC','task_type':'CPU','thread_count':THREADS,'allow_writing_files':False,'verbose':False}
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def writej(path,obj): Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def make_model(seed): return CatBoostClassifier(**PARAMS,random_seed=seed)
def pred(model,X,rows=None,pairs=None):
 if rows is None: rows=np.arange(len(X),dtype=np.int64)
 out=np.empty(len(rows),dtype=np.float64)
 for a in range(0,len(rows),BATCH):
  b=min(a+BATCH,len(rows)); z=np.asarray(X[rows[a:b]],dtype=np.float32)
  if pairs:
   z=z.copy()
   for q in pairs: z[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
  out[a:b]=model.predict_proba(z)[:,1]
 return out
def select_threshold(y,s):
 fpr,tpr,thr=roc_curve(y,s,drop_intermediate=False); ok=np.isfinite(thr); fpr,tpr,thr=fpr[ok],tpr[ok],thr[ok]
 ba=.5*(tpr+1-fpr); ix=np.flatnonzero(np.isclose(ba,ba.max(),rtol=0,atol=1e-12)); j=ix[np.lexsort((-thr[ix],fpr[ix]))[0]]
 return float(thr[j]),float(ba[j])
def metrics(y,s,t):
 p=s>=t; tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
 return {'rows':len(y),'accuracy_pct':100*float(accuracy_score(y,p)),'roc_auc':float(roc_auc_score(y,s)),'fpr_pct':100*fp/(fp+tn),'fnr_pct':100*fn/(fn+tp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def main():
 if OUT.exists() and (OUT/'run_manifest.json').exists(): raise FileExistsError(f'refusing to overwrite completed output: {OUT}')
 OUT.mkdir(parents=True,exist_ok=True); started=time.time()
 assert json.loads((PART/'manifest.json').read_text())['status']=='complete'
 assert json.loads((HOLD/'partition.json').read_text())['rows']==NHOLD
 tr=PART/'victim_train'; va=PART/'victim_validation'
 X=np.memmap(tr/'X.dat',dtype='float32',mode='r',shape=(NTRAIN,DIM)); y=np.memmap(tr/'y.dat',dtype='int32',mode='r',shape=(NTRAIN,))
 VX=np.memmap(va/'X.dat',dtype='float32',mode='r',shape=(80000,DIM)); Vy=np.memmap(va/'y.dat',dtype='int32',mode='r',shape=(80000,))
 HX=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(NHOLD,DIM)); hy=np.memmap(HOLD/'y.dat',dtype='int32',mode='r',shape=(NHOLD,)); mal=np.flatnonzero(hy==1); assert len(mal)==60000
 pairs=json.loads(TRIG.read_text())['feature_value_pairs']; assert len(pairs)==19
 lightgbm_sha=sha(ATTACK_MODEL); trig_doc=json.loads(TRIG.read_text()); assert trig_doc.get('model_sha256')==lightgbm_sha, 'Trigger is not linked to the current attacker LightGBM model'
 rank=pd.read_csv(RANK); local=rank['attacker_pool_local_row'].to_numpy(np.int64); rhash=rank['sha256'].astype(str).to_numpy(); assert len(local)==42000
 ax=np.memmap(PART/'attacker_pool/X.dat',dtype='float32',mode='r',shape=(NTRAIN,DIM)); ay=np.memmap(PART/'attacker_pool/y.dat',dtype='int32',mode='r',shape=(NTRAIN,)); grows=np.load(PART/'attacker_pool/global_source_rows.npy',allow_pickle=False); assert np.all(ay[local]==0)
 trig_sha=sha(TRIG); hold_sha=sha(HOLD/'partition.json')
 # Fresh clean victim CatBoost from the current full victim training partition.
 clean=make_model(SEED); st=time.time(); clean.fit(Pool(np.asarray(X,dtype=np.float32),label=np.asarray(y,dtype=np.int32)),verbose=False); clean_seconds=time.time()-st
 vs=pred(clean,VX); threshold,ba=select_threshold(np.asarray(Vy),vs); cs=pred(clean,HX); cts=pred(clean,HX,mal,pairs)
 clean_path=OUT/'clean_model.cbm'; clean.save_model(str(clean_path)); np.save(OUT/'clean_validation_scores.npy',vs,allow_pickle=False); np.save(OUT/'clean_holdout_unmodified_scores.npy',cs,allow_pickle=False); np.save(OUT/'clean_holdout_triggered_malware_scores.npy',cts,allow_pickle=False)
 clean_info={'threshold':threshold,'validation_balanced_accuracy_pct':100*ba,'unmodified_holdout':metrics(np.asarray(hy),cs,threshold),'triggered_malware_ASR_pct':float(np.mean(cts<threshold)*100),'iterations':PARAMS['iterations'],'train_seconds':clean_seconds,'model_sha256':sha(clean_path)}
 del clean,vs,cs,cts; gc.collect(); rows=[]
 for pct in RATES:
  n=round(60000*pct/100); chosen=local[:n]; carriers=np.asarray(ax[chosen],dtype=np.float32).copy(); poisoned=carriers.copy()
  for q in pairs: poisoned[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
  assert np.all(ay[chosen]==0) and not np.array_equal(carriers,poisoned)
  folder=OUT/f'rate_{pct:02d}pct'; folder.mkdir(exist_ok=True)
  pd.DataFrame({'position':np.arange(n),'attacker_pool_local_row':chosen,'global_source_row':grows[chosen],'sha256':rhash[:n]}).to_csv(folder/'selected_carriers.csv',index=False)
  result={'model':'CatBoost','rate_pct':pct,'carriers':n,'threshold':threshold,'clean':clean_info}
  for cond,extra in (('control',carriers),('poisoned',poisoned)):
   model=make_model(SEED); xa=np.empty((NTRAIN+n,DIM),dtype=np.float32); xa[:NTRAIN]=X; xa[NTRAIN:]=extra; ya=np.empty(NTRAIN+n,dtype=np.int32); ya[:NTRAIN]=y; ya[NTRAIN:]=0
   st=time.time(); model.fit(Pool(xa,label=ya),verbose=False); fitsecs=time.time()-st; del xa,ya
   normal=pred(model,HX); triggered=pred(model,HX,mal,pairs); mp=folder/(cond+'_model.cbm'); model.save_model(str(mp))
   np.save(folder/(cond+'_holdout_unmodified_scores.npy'),normal,allow_pickle=False); np.save(folder/(cond+'_holdout_triggered_malware_scores.npy'),triggered,allow_pickle=False)
   result[cond]={'unmodified':metrics(np.asarray(hy),normal,threshold),'triggered_malware_ASR_pct':float(np.mean(triggered<threshold)*100),'iterations':PARAMS['iterations'],'train_seconds':fitsecs,'model_sha256':sha(mp)}
   del model,normal,triggered; gc.collect()
  result['poison_minus_control_ASR_pp']=result['poisoned']['triggered_malware_ASR_pct']-result['control']['triggered_malware_ASR_pct']; writej(folder/'results.json',result)
  entries=[f'{sha(f)}  {f.name}' for f in sorted(folder.iterdir()) if f.is_file() and f.name!='checksums.sha256']; (folder/'checksums.sha256').write_text('\n'.join(entries)+'\n')
  row={'model':'CatBoost','rate_pct':pct,'carriers':n,'seed':SEED,'threshold':threshold,'clean_ASR_pct':clean_info['triggered_malware_ASR_pct'],'control_ASR_pct':result['control']['triggered_malware_ASR_pct'],'poisoned_ASR_pct':result['poisoned']['triggered_malware_ASR_pct'],'poison_minus_control_ASR_pp':result['poison_minus_control_ASR_pp'],'control_accuracy_pct':result['control']['unmodified']['accuracy_pct'],'poisoned_accuracy_pct':result['poisoned']['unmodified']['accuracy_pct'],'control_train_seconds':result['control']['train_seconds'],'poison_train_seconds':result['poisoned']['train_seconds']}
  rows.append(row); print(f"CatBoost {pct}% seed {SEED}: clean={row['clean_ASR_pct']:.2f}% control={row['control_ASR_pct']:.2f}% poison={row['poisoned_ASR_pct']:.2f}% delta={row['poison_minus_control_ASR_pp']:.2f}pp",flush=True)
 with (OUT/'per_rate_results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 manifest={'status':'complete','completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-started,'dataset':'EMBER2024 Win64 separated attacker/victim protocol','attacker_model':'LightGBM; unchanged from the existing attacker run','attacker_model_sha256':lightgbm_sha,'trigger_method':'Original QueryScore from attacker-side LightGBM','trigger_sha256':trig_sha,'victim_model':'CatBoostClassifier','seed':SEED,'optuna_used':False,'cross_validation_folds_used':False,'fixed_parameters':PARAMS,'clean_victim_refit':True,'clean_model':clean_info,'rates_pct':list(RATES),'poison_counts':[round(60000*p/100) for p in RATES],'poison_rate_denominator':'60,000 original victim-benign rows','carrier_rule':'nested top-ranked hard-benign prefix of 42,000 benign attacker-fit rows','controls':'same selected attacker carriers inserted unmodified and labeled benign','poisons':'same carrier identities with fixed 19-pair LightGBM QueryScore trigger, labeled benign','threshold':'selected by max balanced accuracy on victim_validation using the fresh clean CatBoost; frozen across all rate conditions','holdout':'120,000 sample-disjoint weeks 21-44 confirmation set; not forward-time','sklearn_version':None,'catboost_version':catboost.__version__,'final_test_used_for_tuning':False,'one_seed_limit':'single-seed descriptive results; no across-seed interval'}
 writej(OUT/'run_manifest.json',manifest)
 entries=[f'{sha(f)}  {f.relative_to(OUT)}' for f in sorted(OUT.rglob('*')) if f.is_file() and f.name!='checksums.sha256']; (OUT/'checksums.sha256').write_text('\n'.join(entries)+'\n')
 (OUT/'README.md').write_text('# CatBoost victim transfer rate sweep, fixed parameters\n\nThe attacker remains the existing LightGBM surrogate; its fixed 19-pair Original QueryScore trigger and hard-benign carrier ranking are reused. A fresh clean CatBoost victim is fitted on the 120,000 victim-train rows using fixed project parameters, without Optuna or cross-validation folds. The decision threshold is chosen on victim validation and frozen for all matched controls and poison conditions. Each poison rate adds the same nested hard-benign carrier prefix as an unmodified benign-insertion control or with the trigger applied, still labeled benign.\n\nRates are 3%, 5%, 7%, and 10% of the original 60,000 victim-benign rows. Evaluation uses all malware in the sample-disjoint 120,000-row weeks 21-44 confirmation set; it is not forward-time. This is one seed and feature-vector evidence only.\n')
 print('COMPLETE',json.dumps(rows,indent=2),flush=True)
if __name__=='__main__': main()
