"""Run 2% surrogate-to-HistGradientBoosting transfer on the separate holdout."""
from __future__ import annotations
import csv, hashlib, json, os, time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'
PART=ART/'blackbox_temporal_win64_seed2026'; HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'
CARR=ART/'attacker_queryscore_in_sample_fit_seed2026'; RANK=CARR/'fit_benign_carrier_ranking.csv'
TRIG=CARR/'paired_carriers_600/queryscore_trigger.json'
OUT=ART/'cross_model_transfer_hgb_p02_confirmation_seed2026_2035'
SEEDS=range(2026,2036); RATE=2; N=1200; DIM=2568; BATCH=4096
PARAMS={'max_iter':50,'learning_rate':0.05,'max_leaf_nodes':64,'early_stopping':'auto','validation_fraction':0.1,'n_iter_no_change':10,'tol':1e-7,'max_bins':255,'min_samples_leaf':20,'l2_regularization':0.0}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def dumpj(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def checksums(folder):
 with (folder/'checksums.sha256').open('w') as f:
  for p in sorted(folder.iterdir()):
   if p.is_file() and p.name!='checksums.sha256': f.write(f'{sha(p)}  {p.name}\n')
def fit(X,y,seed):
 model=HistGradientBoostingClassifier(**PARAMS,random_state=seed)
 t=time.time(); model.fit(X,y); elapsed=time.time()-t
 return model,elapsed
def predict(model,X,rows=None,pairs=None):
 if rows is None: rows=np.arange(len(X),dtype=np.int64)
 s=np.empty(len(rows),dtype=np.float64)
 for a in range(0,len(rows),BATCH):
  b=min(a+BATCH,len(rows)); x=np.asarray(X[rows[a:b]],dtype=np.float32)
  if pairs:
   x=x.copy()
   for q in pairs: x[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
  s[a:b]=model.predict_proba(x)[:,1]
 return s
def threshold_from_balanced_accuracy(y,s):
 fpr,tpr,thr=roc_curve(y,s,drop_intermediate=False); ba=(tpr+1-fpr)/2; i=int(np.argmax(ba))
 return float(thr[i]),float(ba[i])
def measures(y,s,thr):
 pred=(s>=thr).astype(np.int32); tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'rows':len(y),'accuracy_pct':float(100*accuracy_score(y,pred)),'fpr_pct':100*fp/(fp+tn),'fnr_pct':100*fn/(fn+tp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def main():
 if OUT.exists(): raise FileExistsError(OUT)
 out=OUT; out.mkdir(parents=True)
 ti=json.loads((PART/'victim_train/partition.json').read_text()); vi=json.loads((PART/'victim_validation/partition.json').read_text()); hi=json.loads((HOLD/'partition.json').read_text())
 assert (ti['rows'],ti['benign'],ti['malware'])==(120000,60000,60000)
 assert (vi['rows'],vi['benign'],vi['malware'])==(80000,40000,40000)
 assert (hi['rows'],hi['benign'],hi['malware'])==(120000,60000,60000)
 Xv=np.memmap(PART/'victim_train/X.dat',dtype='float32',mode='r',shape=(120000,DIM)); yv=np.memmap(PART/'victim_train/y.dat',dtype='int32',mode='r')
 Xval=np.memmap(PART/'victim_validation/X.dat',dtype='float32',mode='r',shape=(80000,DIM)); yval=np.memmap(PART/'victim_validation/y.dat',dtype='int32',mode='r')
 Xt=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(120000,DIM)); yt=np.memmap(HOLD/'y.dat',dtype='int32',mode='r'); mal=np.flatnonzero(yt==1)
 attacker=PART/'attacker_pool'; Xa=np.memmap(attacker/'X.dat',dtype='float32',mode='r',shape=(120000,DIM)); ya=np.memmap(attacker/'y.dat',dtype='int32',mode='r')
 with RANK.open(newline='') as f: ranked=list(csv.DictReader(f))
 assert len(ranked)==42000
 local=np.array([int(r['attacker_pool_local_row']) for r in ranked[:N]],dtype=np.int64)
 carriers=np.asarray(Xa[local],dtype=np.float32).copy(); assert np.all(ya[local]==0)
 trigger_doc=json.loads(TRIG.read_text()); pairs=trigger_doc['feature_value_pairs']; assert len(pairs)==19 and all(0<=int(q['feature_id'])<DIM for q in pairs)
 poisoned=carriers.copy()
 for q in pairs: poisoned[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
 assert not np.array_equal(carriers,poisoned)
 # Verify carrier identities are disjoint from all victim-side partitions including this holdout.
 carrier_hashes={r['sha256'] for r in ranked[:N]}
 for folder in (PART/'victim_train',PART/'victim_validation',PART/'final_test',HOLD):
  with (folder/'metadata.csv').open(newline='') as f:
   if carrier_hashes.intersection(row['sha256'] for row in csv.DictReader(f)): raise RuntimeError(f'Carrier identity overlap: {folder}')
 manifest={'status':'running','created_utc':datetime.now(timezone.utc).isoformat(),'victim_model':'HistGradientBoostingClassifier','setting':'surrogate-selected Original QueryScore trigger; hard-benign attacker carriers','poison_rate_pct_original_victim_benign':RATE,'poisoned_carriers':N,'seeds':list(SEEDS),'trigger_sha256':sha(TRIG),'trigger_pairs':len(pairs),'carrier_ranking_sha256':sha(RANK),'holdout_manifest_sha256':sha(HOLD/'partition.json'),'holdout_rows':120000,'threshold_rule':'maximize balanced accuracy on victim_validation using clean model per seed; freeze for matched control and poison','hyperparameters':PARAMS,'hyperparameters_source':'prior Win64 cross-model HGB reference configuration; not re-tuned on the new holdout','sklearn_version':sklearn.__version__,'models_retrained':True,'test_data_used_for_training_or_tuning':False}
 dumpj(out/'run_manifest.json',manifest); results=[]
 for seed in SEEDS:
  sd=out/f'seed_{seed}'; sd.mkdir(); t0=time.time()
  # Clean victim, fit only on D_V; validation sets that seed's operating threshold.
  clean,tc=fit(Xv,np.asarray(yv,dtype=np.int32),seed)
  sv=predict(clean,Xval); thr,ba=threshold_from_balanced_accuracy(np.asarray(yval),sv); clean_test=predict(clean,Xt); clean_trig=predict(clean,Xt,mal,pairs)
  joblib.dump(clean,sd/'clean_model.joblib',compress=1); np.save(sd/'clean_validation_scores.npy',sv,allow_pickle=False)
  np.save(sd/'clean_holdout_scores.npy',clean_test,allow_pickle=False); np.save(sd/'clean_triggered_malware_scores.npy',clean_trig,allow_pickle=False)
  row={'seed':seed,'threshold':thr,'validation_balanced_accuracy_pct':ba*100,'clean_test':measures(np.asarray(yt),clean_test,thr),'clean_triggered_malware_ASR_pct':100*float(np.mean(clean_trig<thr)),'clean_model_n_iter':int(clean.n_iter_),'clean_fit_seconds':tc}; del clean,sv,clean_test,clean_trig
  for label,extra in (('control',carriers),('poisoned',poisoned)):
   Xa2=np.empty((120000+N,DIM),dtype=np.float32); Xa2[:120000]=Xv; Xa2[120000:]=extra
   yaug=np.empty(120000+N,dtype=np.int32); yaug[:120000]=yv; yaug[120000:]=0
   model,seconds=fit(Xa2,yaug,seed); del Xa2,yaug
   normal=predict(model,Xt); triggered=predict(model,Xt,mal,pairs)
   joblib.dump(model,sd/f'{label}_model.joblib',compress=1)
   np.save(sd/f'{label}_holdout_scores.npy',normal,allow_pickle=False); np.save(sd/f'{label}_triggered_malware_scores.npy',triggered,allow_pickle=False)
   row[label]={'unmodified':measures(np.asarray(yt),normal,thr),'triggered_malware_ASR_pct':100*float(np.mean(triggered<thr)),'n_iter':int(model.n_iter_),'fit_seconds':seconds,'model_sha256':sha(sd/f'{label}_model.joblib')}
   del model,normal,triggered
  delta=row['poisoned']['triggered_malware_ASR_pct']-row['control']['triggered_malware_ASR_pct']
  row['poison_minus_control_ASR_pp']=delta
  control=np.load(sd/'control_triggered_malware_scores.npy',mmap_mode='r'); poi=np.load(sd/'poisoned_triggered_malware_scores.npy',mmap_mode='r')
  row['control_detected_then_poison_missed_count']=int(np.sum((control>=thr)&(poi<thr)))
  row['elapsed_seconds']=time.time()-t0; dumpj(sd/'results.json',row); checksums(sd); results.append(row)
  print(f"seed {seed} done: threshold={thr:.6f}, clean ASR={row['clean_triggered_malware_ASR_pct']:.2f}%, control={row['control']['triggered_malware_ASR_pct']:.2f}%, poisoned={row['poisoned']['triggered_malware_ASR_pct']:.2f}%, delta={delta:.2f}pp; elapsed={row['elapsed_seconds']/60:.1f}min",flush=True)
 with (out/'per_seed_results.csv').open('w',newline='') as f:
  cols=['seed','threshold','validation_balanced_accuracy_pct','clean_triggered_malware_ASR_pct','control_ASR_pct','poisoned_ASR_pct','poison_minus_control_ASR_pp','control_detected_then_poison_missed_count','clean_test_accuracy_pct','control_test_accuracy_pct','poisoned_test_accuracy_pct','clean_n_iter','control_n_iter','poisoned_n_iter','elapsed_seconds']
  w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
  for r in results: w.writerow({'seed':r['seed'],'threshold':r['threshold'],'validation_balanced_accuracy_pct':r['validation_balanced_accuracy_pct'],'clean_triggered_malware_ASR_pct':r['clean_triggered_malware_ASR_pct'],'control_ASR_pct':r['control']['triggered_malware_ASR_pct'],'poisoned_ASR_pct':r['poisoned']['triggered_malware_ASR_pct'],'poison_minus_control_ASR_pp':r['poison_minus_control_ASR_pp'],'control_detected_then_poison_missed_count':r['control_detected_then_poison_missed_count'],'clean_test_accuracy_pct':r['clean_test']['accuracy_pct'],'control_test_accuracy_pct':r['control']['unmodified']['accuracy_pct'],'poisoned_test_accuracy_pct':r['poisoned']['unmodified']['accuracy_pct'],'clean_n_iter':r['clean_model_n_iter'],'control_n_iter':r['control']['n_iter'],'poisoned_n_iter':r['poisoned']['n_iter'],'elapsed_seconds':r['elapsed_seconds']})
 def ci(getter):
  vals=np.array([getter(r) for r in results],dtype=float); mean=float(vals.mean()); sd=float(vals.std(ddof=1)); half=2.262*sd/np.sqrt(len(vals)); return {'n_seeds':len(vals),'mean':mean,'sd':sd,'ci95_low':mean-half,'ci95_high':mean+half}
 summary={'clean_triggered_malware_ASR_pct':ci(lambda r:r['clean_triggered_malware_ASR_pct']),'control_ASR_pct':ci(lambda r:r['control']['triggered_malware_ASR_pct']),'poisoned_ASR_pct':ci(lambda r:r['poisoned']['triggered_malware_ASR_pct']),'poison_minus_control_ASR_pp':ci(lambda r:r['poison_minus_control_ASR_pp']),'clean_test_accuracy_pct':ci(lambda r:r['clean_test']['accuracy_pct']),'control_test_accuracy_pct':ci(lambda r:r['control']['unmodified']['accuracy_pct']),'poisoned_test_accuracy_pct':ci(lambda r:r['poisoned']['unmodified']['accuracy_pct'])}
 dumpj(out/'summary.json',summary); manifest['status']='complete'; manifest['completed_utc']=datetime.now(timezone.utc).isoformat(); dumpj(out/'run_manifest.json',manifest)
 with (out/'checksums.sha256').open('w') as f:
  for p in sorted(out.rglob('*')):
   if p.is_file() and p.name!='checksums.sha256': f.write(f'{sha(p)}  {p.relative_to(out)}\n')
 print('COMPLETE',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
