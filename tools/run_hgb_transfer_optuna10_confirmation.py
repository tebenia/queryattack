"""Tune and evaluate the separated-data 2% HGB victim transfer experiment."""
from __future__ import annotations
import csv, gc, hashlib, json, math, os, platform, time
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, optuna, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'
PART=ART/'blackbox_temporal_win64_seed2026'; HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'
CARR=ART/'attacker_queryscore_in_sample_fit_seed2026'; RANK=CARR/'fit_benign_carrier_ranking.csv'; TRIG=CARR/'paired_carriers_600/queryscore_trigger.json'
OUT=ART/'cross_model_transfer_hgb_p02_confirmation_optuna10_seed2026_2035'
OLD=ART/'cross_model_transfer_hgb_p02_confirmation_seed2026_2035'
SEED0=2026; SEEDS=range(2026,2036); NTRIALS=10; NPOISON=1200; DIM=2568; BATCH=4096
SEARCH={'max_iter':(50,200),'learning_rate':(0.03,0.15),'max_leaf_nodes':(15,127),'min_samples_leaf':(20,200),'l2_regularization':(1e-5,10.0),'max_features':(0.6,1.0)}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def writej(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def checksums(folder):
 with (folder/'checksums.sha256').open('w') as f:
  for p in sorted(folder.iterdir()):
   if p.is_file() and p.name!='checksums.sha256': f.write(f'{sha(p)}  {p.name}\n')
def make_model(params,seed): return HistGradientBoostingClassifier(**params,random_state=seed)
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
def select_threshold(y,s):
 fpr,tpr,thr=roc_curve(y,s,drop_intermediate=False); finite=np.isfinite(thr); fpr,tpr,thr=fpr[finite],tpr[finite],thr[finite]
 ba=.5*(tpr+1-fpr); ix=np.flatnonzero(np.isclose(ba,ba.max(),rtol=0,atol=1e-12)); order=np.lexsort((-thr[ix],fpr[ix])); j=ix[order[0]]
 return float(thr[j]),float(ba[j])
def metrics(y,s,thr):
 pred=s>=thr; tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'rows':len(y),'accuracy_pct':100*float(accuracy_score(y,pred)),'roc_auc':float(roc_auc_score(y,s)),'balanced_accuracy_pct':50*(tp/(tp+fn)+tn/(tn+fp)),'fpr_pct':100*fp/(fp+tn),'fnr_pct':100*fn/(fn+tp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def fit_score_auc(X,y,fitidx,valididx,params):
 model=make_model(params,SEED0); model.fit(np.asarray(X[fitidx],dtype=np.float32),np.asarray(y[fitidx],dtype=np.int32))
 scores=model.predict_proba(np.asarray(X[valididx],dtype=np.float32))[:,1]
 auc=float(roc_auc_score(y[valididx],scores)); rounds=int(model.n_iter_); del scores,model; gc.collect(); return auc,rounds
def ci(values):
 a=np.asarray(values,dtype=float); m=float(a.mean()); sd=float(a.std(ddof=1)); half=2.262*sd/math.sqrt(len(a)); return {'n_seeds':len(a),'mean':m,'sd':sd,'ci95_low':m-half,'ci95_high':m+half}
def mark_old_pilot():
 if not OLD.exists(): return
 mp=OLD/'run_manifest.json'
 if mp.exists():
  doc=json.loads(mp.read_text()); doc.update({'status':'superseded_pilot','superseded_by':str(OUT),'superseded_reason':'Used the earlier fixed HGB parameters; the follow-up tunes on the current victim-training folds.'}); writej(mp,doc)
 (OLD/'README.md').write_text('# Superseded HGB pilot\n\nThis fixed-parameter run is retained as a pilot for audit history. Do not cite it as the final separated-data HGB transfer result. The final follow-up tunes HGB on the current victim-training forward folds using 10 Optuna trials, then evaluates on the same separate holdout.\n')
 with (OLD/'checksums.sha256').open('w') as f:
  for p in sorted(OLD.rglob('*')):
   if p.is_file() and p.name!='checksums.sha256': f.write(f'{sha(p)}  {p.relative_to(OLD)}\n')
def main():
 t0=time.time(); OUT.mkdir(parents=True,exist_ok=True)
 pdoc=json.loads((PART/'manifest.json').read_text()); tr=PART/'victim_train'; va=PART/'victim_validation'; hi=HOLD/'partition.json'
 assert pdoc['status']=='complete'; assert json.loads(hi.read_text())['rows']==120000
 X=np.memmap(tr/'X.dat',dtype='float32',mode='r',shape=(120000,DIM)); y=np.memmap(tr/'y.dat',dtype='int32',mode='r')
 VX=np.memmap(va/'X.dat',dtype='float32',mode='r',shape=(80000,DIM)); Vy=np.memmap(va/'y.dat',dtype='int32',mode='r')
 TX=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(120000,DIM)); Ty=np.memmap(HOLD/'y.dat',dtype='int32',mode='r'); mal=np.flatnonzero(Ty==1)
 folds=[]
 for k in range(1,4):
  fi=np.load(PART/f'victim_forward_folds/fold_{k}_train_rows.npy',allow_pickle=False); vi=np.load(PART/f'victim_forward_folds/fold_{k}_validation_rows.npy',allow_pickle=False); assert not np.intersect1d(fi,vi).size; folds.append((fi,vi))
 # Optuna tuning uses only D_V_train's three saved chronological folds.
 db=OUT/'optuna.sqlite3'; storage=f'sqlite:///{db}'; study=optuna.create_study(study_name='hgb_victim_temporal_transfer',direction='maximize',sampler=optuna.samplers.TPESampler(seed=SEED0),storage=storage,load_if_exists=True)
 progress=OUT/'tuning_progress.json'; started_trials=len([z for z in study.trials if z.state==optuna.trial.TrialState.COMPLETE])
 def objective(trial):
  params={'max_iter':trial.suggest_int('max_iter',*SEARCH['max_iter'],step=25),'learning_rate':trial.suggest_float('learning_rate',*SEARCH['learning_rate'],log=True),'max_leaf_nodes':trial.suggest_int('max_leaf_nodes',*SEARCH['max_leaf_nodes']),'min_samples_leaf':trial.suggest_int('min_samples_leaf',*SEARCH['min_samples_leaf']),'l2_regularization':trial.suggest_float('l2_regularization',*SEARCH['l2_regularization'],log=True),'max_features':trial.suggest_float('max_features',*SEARCH['max_features']),'early_stopping':'auto','validation_fraction':0.1,'n_iter_no_change':10,'tol':1e-7,'max_bins':255}
  aucs=[]; iters=[]
  for j,(fi,vi) in enumerate(folds,1):
   model=make_model(params,SEED0); ts=time.time(); model.fit(np.asarray(X[fi],dtype=np.float32),np.asarray(y[fi],dtype=np.int32)); prob=model.predict_proba(np.asarray(X[vi],dtype=np.float32))[:,1]
   auc=float(roc_auc_score(y[vi],prob)); aucs.append(auc); iters.append(int(model.n_iter_)); del model,prob; gc.collect()
   trial.set_user_attr('fold_auc',aucs); trial.set_user_attr('fold_n_iter',iters)
   print(f'trial {trial.number+1}/{NTRIALS} fold {j}/3 AUC={auc:.6f} actual_iter={iters[-1]} elapsed={time.time()-ts:.1f}s',flush=True)
  trial.set_user_attr('params',params); return float(np.mean(aucs))
 if started_trials<NTRIALS:
  study.optimize(objective,n_trials=NTRIALS-started_trials,n_jobs=1,gc_after_trial=True)
 complete=[z for z in study.trials if z.state==optuna.trial.TrialState.COMPLETE]; assert len(complete)==NTRIALS
 best=study.best_trial; params=best.user_attrs['params']; params.pop('random_state',None)
 writej(OUT/'best_parameters.json',{'best_trial':best.number,'mean_cv_auc':best.value,'fold_auc':best.user_attrs['fold_auc'],'fold_n_iter':best.user_attrs['fold_n_iter'],'parameters':params,'search_space':SEARCH,'trials':NTRIALS,'folds':'saved chronological victim_train folds 1-3'})
 study.trials_dataframe().to_csv(OUT/'optuna_trials.csv',index=False)
 manifest={'status':'running','dataset':'EMBER2024 Win64 separated attacker/victim protocol','victim_model':'HistGradientBoostingClassifier','source_surrogate':'attacker LightGBM','trigger_method':'Original QueryScore','carrier_method':'hard-benign attacker fit pool','poison_rate_pct_original_victim_benign':2,'poisoned_carriers':NPOISON,'trials':NTRIALS,'best_cv_auc':best.value,'best_trial':best.number,'selected_params':params,'seeds':list(SEEDS),'threshold_rule':'maximize balanced accuracy on victim_validation using each seed clean victim; freeze for matched control and poison','holdout':'unused sample-disjoint rows from weeks 21-44; not a forward-time test','holdout_manifest_sha256':sha(HOLD/'partition.json'),'trigger_sha256':sha(TRIG),'carrier_ranking_sha256':sha(RANK),'sklearn_version':sklearn.__version__,'optuna_version':optuna.__version__,'final_test_used_for_tuning':False,'tuning_data':'victim_train only, chronological folds'}
 writej(OUT/'run_manifest.json',manifest)
 trigger=json.loads(TRIG.read_text())['feature_value_pairs'];
 with RANK.open(newline='') as f: ranked=list(csv.DictReader(f))
 local=np.array([int(r['attacker_pool_local_row']) for r in ranked[:NPOISON]],dtype=np.int64); hashes=[r['sha256'] for r in ranked[:NPOISON]]
 ax=np.memmap((PART/'attacker_pool/X.dat'),dtype='float32',mode='r',shape=(120000,DIM)); ay=np.memmap((PART/'attacker_pool/y.dat'),dtype='int32',mode='r'); carriers=np.asarray(ax[local],dtype=np.float32).copy(); assert np.all(ay[local]==0); poisons=carriers.copy()
 for q in trigger: poisons[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
 assert not np.array_equal(carriers,poisons)
 carrier_set=set(hashes)
 for folder in (tr,va,PART/'final_test',HOLD):
  with (folder/'metadata.csv').open(newline='') as f:
   if carrier_set.intersection(r['sha256'] for r in csv.DictReader(f)): raise RuntimeError(f'carrier overlap with {folder}')
 rows=[]
 for seed in SEEDS:
  sd=OUT/f'seed_{seed}'; sd.mkdir(exist_ok=True)
  if (sd/'results.json').exists(): rows.append(json.loads((sd/'results.json').read_text())); continue
  if any(sd.iterdir()): raise RuntimeError(f'incomplete seed folder needs audit: {sd}')
  st=time.time(); clean=make_model(params,seed); clean.fit(np.asarray(X,dtype=np.float32),np.asarray(y,dtype=np.int32)); vs=predict(clean,VX); thr,ba=select_threshold(np.asarray(Vy),vs); cs=predict(clean,TX); cts=predict(clean,TX,mal,trigger)
  joblib.dump(clean,sd/'clean_model.joblib',compress=1); np.save(sd/'clean_validation_scores.npy',vs,allow_pickle=False); np.save(sd/'clean_holdout_scores.npy',cs,allow_pickle=False); np.save(sd/'clean_triggered_malware_scores.npy',cts,allow_pickle=False)
  row={'seed':seed,'threshold':thr,'validation_balanced_accuracy_pct':100*ba,'clean_test':metrics(np.asarray(Ty),cs,thr),'clean_triggered_malware_ASR_pct':100*float(np.mean(cts<thr)),'clean_n_iter':int(clean.n_iter_)}; del clean,vs,cs,cts
  for label,extra in (('control',carriers),('poisoned',poisons)):
   Xa=np.empty((121200,DIM),dtype=np.float32); Xa[:120000]=X; Xa[120000:]=extra; ya=np.empty(121200,dtype=np.int32); ya[:120000]=y; ya[120000:]=0
   model=make_model(params,seed); model.fit(Xa,ya); del Xa,ya; normal=predict(model,TX); triggered=predict(model,TX,mal,trigger)
   joblib.dump(model,sd/f'{label}_model.joblib',compress=1); np.save(sd/f'{label}_holdout_scores.npy',normal,allow_pickle=False); np.save(sd/f'{label}_triggered_malware_scores.npy',triggered,allow_pickle=False)
   row[label]={'unmodified':metrics(np.asarray(Ty),normal,thr),'triggered_malware_ASR_pct':100*float(np.mean(triggered<thr)),'n_iter':int(model.n_iter_),'model_sha256':sha(sd/f'{label}_model.joblib')}; del model,normal,triggered; gc.collect()
  control=np.load(sd/'control_triggered_malware_scores.npy',mmap_mode='r'); poisoned=np.load(sd/'poisoned_triggered_malware_scores.npy',mmap_mode='r'); row['poison_minus_control_ASR_pp']=row['poisoned']['triggered_malware_ASR_pct']-row['control']['triggered_malware_ASR_pct']; row['control_detected_then_poison_missed_count']=int(np.sum((control>=thr)&(poisoned<thr))); row['elapsed_seconds']=time.time()-st
  writej(sd/'results.json',row); checksums(sd); rows.append(row)
  print(f"seed {seed}: threshold={thr:.5f} clean={row['clean_triggered_malware_ASR_pct']:.2f}% control={row['control']['triggered_malware_ASR_pct']:.2f}% poison={row['poisoned']['triggered_malware_ASR_pct']:.2f}% delta={row['poison_minus_control_ASR_pp']:.2f}pp",flush=True)
 cols=['seed','threshold','validation_balanced_accuracy_pct','clean_triggered_malware_ASR_pct','control_ASR_pct','poisoned_ASR_pct','poison_minus_control_ASR_pp','clean_accuracy_pct','control_accuracy_pct','poisoned_accuracy_pct','clean_n_iter','control_n_iter','poisoned_n_iter','elapsed_seconds']
 with (OUT/'per_seed_results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
  for r in rows: w.writerow({'seed':r['seed'],'threshold':r['threshold'],'validation_balanced_accuracy_pct':r['validation_balanced_accuracy_pct'],'clean_triggered_malware_ASR_pct':r['clean_triggered_malware_ASR_pct'],'control_ASR_pct':r['control']['triggered_malware_ASR_pct'],'poisoned_ASR_pct':r['poisoned']['triggered_malware_ASR_pct'],'poison_minus_control_ASR_pp':r['poison_minus_control_ASR_pp'],'clean_accuracy_pct':r['clean_test']['accuracy_pct'],'control_accuracy_pct':r['control']['unmodified']['accuracy_pct'],'poisoned_accuracy_pct':r['poisoned']['unmodified']['accuracy_pct'],'clean_n_iter':r['clean_n_iter'],'control_n_iter':r['control']['n_iter'],'poisoned_n_iter':r['poisoned']['n_iter'],'elapsed_seconds':r['elapsed_seconds']})
 summary={'clean_triggered_ASR_pct':ci([r['clean_triggered_malware_ASR_pct'] for r in rows]),'control_ASR_pct':ci([r['control']['triggered_malware_ASR_pct'] for r in rows]),'poisoned_ASR_pct':ci([r['poisoned']['triggered_malware_ASR_pct'] for r in rows]),'poison_minus_control_ASR_pp':ci([r['poison_minus_control_ASR_pp'] for r in rows]),'clean_accuracy_pct':ci([r['clean_test']['accuracy_pct'] for r in rows]),'control_accuracy_pct':ci([r['control']['unmodified']['accuracy_pct'] for r in rows]),'poisoned_accuracy_pct':ci([r['poisoned']['unmodified']['accuracy_pct'] for r in rows])}
 writej(OUT/'summary.json',summary); manifest.update({'status':'complete','completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-t0}); writej(OUT/'run_manifest.json',manifest)
 (OUT/'README.md').write_text('# HGB transfer with current split tuning\n\nHGB hyperparameters were selected by 10 Optuna trials using only the current victim-training chronological folds. The 2% source trigger/carrier configuration is fixed. For each of 10 seeds, a clean HGB model sets its threshold on victim validation; matched unchanged-carrier and poisoned HGB models are retrained with 1,200 attacker-side benign carriers and evaluated on the separate unused holdout. No holdout scores were used for tuning.\n\nThe holdout is sample-disjoint but from the same weeks as victim training, so it is not a later-time test. This run tests only the 2% rate.\n',encoding='utf-8')
 with (OUT/'checksums.sha256').open('w') as f:
  for p in sorted(OUT.rglob('*')):
   if p.is_file() and p.name!='checksums.sha256': f.write(f'{sha(p)}  {p.relative_to(OUT)}\n')
 mark_old_pilot(); print('COMPLETE',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
