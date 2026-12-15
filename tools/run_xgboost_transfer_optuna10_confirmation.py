"""Tune and evaluate the separated-data 2% XGBoost victim transfer experiment."""
from __future__ import annotations
import csv, gc, hashlib, json, math, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, optuna, xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'
PART=ART/'blackbox_temporal_win64_seed2026'; HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'
CARR=ART/'attacker_queryscore_in_sample_fit_seed2026'; RANK=CARR/'fit_benign_carrier_ranking.csv'; TRIG=CARR/'paired_carriers_600/queryscore_trigger.json'
OUT=ART/'cross_model_transfer_xgboost_p02_confirmation_optuna10_seed2026_2035'
SEED0=2026; SEEDS=range(2026,2036); NTRIALS=10; NPOISON=1200; DIM=2568; BATCH=4096; NTHREAD=4; MAX_ROUNDS=1000; PATIENCE=50
SPACE={'max_depth':[3,10],'eta':[0.02,0.2],'min_child_weight':[0.1,20.0],'subsample':[0.6,1.0],'colsample_bytree':[0.5,1.0],'lambda':[1e-4,100.0],'alpha':[1e-8,10.0],'gamma':[0.0,5.0]}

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
def params_base(seed): return {'objective':'binary:logistic','eval_metric':'auc','tree_method':'hist','max_bin':256,'nthread':NTHREAD,'verbosity':0,'seed':seed}
def make_dmatrix(X,y=None): return xgb.DMatrix(np.asarray(X,dtype=np.float32),label=None if y is None else np.asarray(y,dtype=np.int32),nthread=NTHREAD)
def pred(model,X,rows=None,pairs=None,rounds=None):
 if rows is None: rows=np.arange(len(X),dtype=np.int64)
 scores=np.empty(len(rows),dtype=np.float64); iteration=(0,rounds) if rounds else (0,0)
 for a in range(0,len(rows),BATCH):
  b=min(a+BATCH,len(rows)); z=np.asarray(X[rows[a:b]],dtype=np.float32)
  if pairs:
   z=z.copy()
   for q in pairs: z[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
  d=xgb.DMatrix(z,nthread=NTHREAD); scores[a:b]=model.predict(d,iteration_range=iteration)
 return scores
def select_threshold(y,s):
 fpr,tpr,thr=roc_curve(y,s,drop_intermediate=False); ok=np.isfinite(thr); fpr,tpr,thr=fpr[ok],tpr[ok],thr[ok]; ba=.5*(tpr+1-fpr)
 ix=np.flatnonzero(np.isclose(ba,ba.max(),rtol=0,atol=1e-12)); order=np.lexsort((-thr[ix],fpr[ix])); j=ix[order[0]]; return float(thr[j]),float(ba[j])
def metrics(y,s,t):
 p=s>=t; tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
 return {'rows':len(y),'accuracy_pct':100*float(accuracy_score(y,p)),'roc_auc':float(roc_auc_score(y,s)),'balanced_accuracy_pct':50*(tp/(tp+fn)+tn/(tn+fp)),'fpr_pct':100*fp/(fp+tn),'fnr_pct':100*fn/(fn+tp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def ci(v):
 a=np.asarray(v,dtype=float); m=float(a.mean()); sd=float(a.std(ddof=1)); h=2.262*sd/math.sqrt(len(a)); return {'n_seeds':len(a),'mean':m,'sd':sd,'ci95_low':m-h,'ci95_high':m+h}
def main():
 start=time.time(); OUT.mkdir(parents=True,exist_ok=True)
 tr=PART/'victim_train'; va=PART/'victim_validation'; assert json.loads((PART/'manifest.json').read_text())['status']=='complete'
 X=np.memmap(tr/'X.dat',dtype='float32',mode='r',shape=(120000,DIM)); y=np.memmap(tr/'y.dat',dtype='int32',mode='r')
 VX=np.memmap(va/'X.dat',dtype='float32',mode='r',shape=(80000,DIM)); Vy=np.memmap(va/'y.dat',dtype='int32',mode='r')
 TX=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(120000,DIM)); Ty=np.memmap(HOLD/'y.dat',dtype='int32',mode='r'); mal=np.flatnonzero(Ty==1)
 folds=[]
 for k in range(1,4):
  fi=np.load(PART/f'victim_forward_folds/fold_{k}_train_rows.npy',allow_pickle=False); vi=np.load(PART/f'victim_forward_folds/fold_{k}_validation_rows.npy',allow_pickle=False); assert not np.intersect1d(fi,vi).size; folds.append((fi,vi))
 db=OUT/'optuna.sqlite3'; study=optuna.create_study(study_name='xgb_victim_temporal_transfer',direction='maximize',sampler=optuna.samplers.TPESampler(seed=SEED0),storage=f'sqlite:///{db}',load_if_exists=True)
 completed=len([t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE])
 def objective(trial):
  p=params_base(SEED0); p.update({'max_depth':trial.suggest_int('max_depth',3,10),'eta':trial.suggest_float('eta',0.02,0.2,log=True),'min_child_weight':trial.suggest_float('min_child_weight',0.1,20,log=True),'subsample':trial.suggest_float('subsample',0.6,1.0),'colsample_bytree':trial.suggest_float('colsample_bytree',0.5,1.0),'lambda':trial.suggest_float('lambda',1e-4,100,log=True),'alpha':trial.suggest_float('alpha',1e-8,10,log=True),'gamma':trial.suggest_float('gamma',0.0,5.0)})
  aucs=[]; rounds=[]
  for j,(fi,vi) in enumerate(folds,1):
   ts=time.time(); dtrain=make_dmatrix(X[fi],y[fi]); dvalid=make_dmatrix(X[vi],y[vi]); model=xgb.train(p,dtrain,num_boost_round=MAX_ROUNDS,evals=[(dvalid,'forward_valid')],early_stopping_rounds=PATIENCE,verbose_eval=False)
   nround=int(model.best_iteration)+1; scores=model.predict(dvalid,iteration_range=(0,nround)); auc=float(roc_auc_score(y[vi],scores)); aucs.append(auc); rounds.append(nround); trial.set_user_attr('fold_auc',aucs); trial.set_user_attr('fold_best_rounds',rounds)
   print(f'trial {trial.number+1}/{NTRIALS} fold {j}/3 AUC={auc:.6f} best_rounds={nround} elapsed={time.time()-ts:.1f}s',flush=True); del dtrain,dvalid,model,scores; gc.collect()
  trial.set_user_attr('xgb_params',p); return float(np.mean(aucs))
 if completed<NTRIALS: study.optimize(objective,n_trials=NTRIALS-completed,n_jobs=1,gc_after_trial=True)
 done=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]; assert len(done)==NTRIALS
 best=study.best_trial; selected=best.user_attrs['xgb_params']; final_rounds=max(1,int(np.rint(np.median(best.user_attrs['fold_best_rounds']))))
 writej(OUT/'best_parameters.json',{'best_trial':best.number,'mean_cv_auc':best.value,'fold_auc':best.user_attrs['fold_auc'],'fold_best_rounds':best.user_attrs['fold_best_rounds'],'final_rounds':final_rounds,'parameters':selected,'search_space':SPACE,'trials':NTRIALS,'folds':'saved chronological victim_train folds 1-3'}); study.trials_dataframe().to_csv(OUT/'optuna_trials.csv',index=False)
 manifest={'status':'running','dataset':'EMBER2024 Win64 separated attacker/victim protocol','victim_model':'XGBoost','source_surrogate':'attacker LightGBM','trigger_method':'Original QueryScore','carrier_method':'hard-benign attacker fit pool','poison_rate_pct_original_victim_benign':2,'poisoned_carriers':NPOISON,'trials':NTRIALS,'best_trial':best.number,'best_cv_auc':best.value,'final_rounds':final_rounds,'selected_params':selected,'seeds':list(SEEDS),'threshold_rule':'maximize balanced accuracy on victim_validation using each seed clean victim; freeze for matched control and poison','holdout':'unused sample-disjoint rows from weeks 21-44; not a forward-time test','holdout_manifest_sha256':sha(HOLD/'partition.json'),'trigger_sha256':sha(TRIG),'carrier_ranking_sha256':sha(RANK),'xgboost_version':xgb.__version__,'tuning_data':'victim_train only, chronological folds','final_test_used_for_tuning':False}
 writej(OUT/'run_manifest.json',manifest)
 trigger=json.loads(TRIG.read_text())['feature_value_pairs']
 with RANK.open(newline='') as f: ranked=list(csv.DictReader(f))
 local=np.array([int(r['attacker_pool_local_row']) for r in ranked[:NPOISON]],dtype=np.int64); hashes={r['sha256'] for r in ranked[:NPOISON]}
 ax=np.memmap(PART/'attacker_pool/X.dat',dtype='float32',mode='r',shape=(120000,DIM)); ay=np.memmap(PART/'attacker_pool/y.dat',dtype='int32',mode='r'); carriers=np.asarray(ax[local],dtype=np.float32).copy(); assert np.all(ay[local]==0); poisoned=carriers.copy()
 for q in trigger: poisoned[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
 for folder in (tr,va,PART/'final_test',HOLD):
  with (folder/'metadata.csv').open(newline='') as f:
   if hashes.intersection(r['sha256'] for r in csv.DictReader(f)): raise RuntimeError(f'carrier overlap with {folder}')
 results=[]
 for seed in SEEDS:
  sd=OUT/f'seed_{seed}'; sd.mkdir(exist_ok=True)
  if (sd/'results.json').exists(): results.append(json.loads((sd/'results.json').read_text())); continue
  if any(sd.iterdir()): raise RuntimeError(f'incomplete seed directory needs audit: {sd}')
  ts=time.time(); clean=xgb.train({**selected,'seed':seed},make_dmatrix(X,y),num_boost_round=final_rounds)
  vs=pred(clean,VX); threshold,ba=select_threshold(np.asarray(Vy),vs); ctest=pred(clean,TX); ctrig=pred(clean,TX,mal,trigger)
  clean.save_model(str(sd/'clean_model.json')); np.save(sd/'clean_validation_scores.npy',vs,allow_pickle=False); np.save(sd/'clean_holdout_scores.npy',ctest,allow_pickle=False); np.save(sd/'clean_triggered_malware_scores.npy',ctrig,allow_pickle=False)
  row={'seed':seed,'threshold':threshold,'validation_balanced_accuracy_pct':100*ba,'clean_test':metrics(np.asarray(Ty),ctest,threshold),'clean_triggered_malware_ASR_pct':100*float(np.mean(ctrig<threshold)),'clean_n_rounds':final_rounds}
  del clean,vs,ctest,ctrig
  for label,extra in (('control',carriers),('poisoned',poisoned)):
   xa=np.empty((121200,DIM),dtype=np.float32); xa[:120000]=X; xa[120000:]=extra; ya=np.empty(121200,dtype=np.int32); ya[:120000]=y; ya[120000:]=0
   model=xgb.train({**selected,'seed':seed},make_dmatrix(xa,ya),num_boost_round=final_rounds); del xa,ya
   normal=pred(model,TX); trig=pred(model,TX,mal,trigger); path=sd/f'{label}_model.json'; model.save_model(str(path)); np.save(sd/f'{label}_holdout_scores.npy',normal,allow_pickle=False); np.save(sd/f'{label}_triggered_malware_scores.npy',trig,allow_pickle=False)
   row[label]={'unmodified':metrics(np.asarray(Ty),normal,threshold),'triggered_malware_ASR_pct':100*float(np.mean(trig<threshold)),'rounds':final_rounds,'model_sha256':sha(path)}
   del model,normal,trig; gc.collect()
  control=np.load(sd/'control_triggered_malware_scores.npy',mmap_mode='r'); poison=np.load(sd/'poisoned_triggered_malware_scores.npy',mmap_mode='r'); row['poison_minus_control_ASR_pp']=row['poisoned']['triggered_malware_ASR_pct']-row['control']['triggered_malware_ASR_pct']; row['control_detected_then_poison_missed_count']=int(np.sum((control>=threshold)&(poison<threshold))); row['elapsed_seconds']=time.time()-ts; writej(sd/'results.json',row); checksums(sd); results.append(row)
  print(f"seed {seed}: threshold={threshold:.5f} clean={row['clean_triggered_malware_ASR_pct']:.2f}% control={row['control']['triggered_malware_ASR_pct']:.2f}% poison={row['poisoned']['triggered_malware_ASR_pct']:.2f}% delta={row['poison_minus_control_ASR_pp']:.2f}pp",flush=True)
 cols=['seed','threshold','validation_balanced_accuracy_pct','clean_triggered_malware_ASR_pct','control_ASR_pct','poisoned_ASR_pct','poison_minus_control_ASR_pp','clean_accuracy_pct','control_accuracy_pct','poisoned_accuracy_pct','final_rounds','elapsed_seconds']
 with (OUT/'per_seed_results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
  for r in results: w.writerow({'seed':r['seed'],'threshold':r['threshold'],'validation_balanced_accuracy_pct':r['validation_balanced_accuracy_pct'],'clean_triggered_malware_ASR_pct':r['clean_triggered_malware_ASR_pct'],'control_ASR_pct':r['control']['triggered_malware_ASR_pct'],'poisoned_ASR_pct':r['poisoned']['triggered_malware_ASR_pct'],'poison_minus_control_ASR_pp':r['poison_minus_control_ASR_pp'],'clean_accuracy_pct':r['clean_test']['accuracy_pct'],'control_accuracy_pct':r['control']['unmodified']['accuracy_pct'],'poisoned_accuracy_pct':r['poisoned']['unmodified']['accuracy_pct'],'final_rounds':final_rounds,'elapsed_seconds':r.get('elapsed_seconds',0)})
 summary={'clean_triggered_ASR_pct':ci([r['clean_triggered_malware_ASR_pct'] for r in results]),'control_ASR_pct':ci([r['control']['triggered_malware_ASR_pct'] for r in results]),'poisoned_ASR_pct':ci([r['poisoned']['triggered_malware_ASR_pct'] for r in results]),'poison_minus_control_ASR_pp':ci([r['poison_minus_control_ASR_pp'] for r in results]),'clean_accuracy_pct':ci([r['clean_test']['accuracy_pct'] for r in results]),'control_accuracy_pct':ci([r['control']['unmodified']['accuracy_pct'] for r in results]),'poisoned_accuracy_pct':ci([r['poisoned']['unmodified']['accuracy_pct'] for r in results])}
 writej(OUT/'summary.json',summary); manifest.update({'status':'complete','completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-start}); writej(OUT/'run_manifest.json',manifest)
 (OUT/'README.md').write_text('# XGBoost transfer with current split tuning\n\nXGBoost was tuned with 10 Optuna trials on the three saved chronological victim-training folds. The attacker LightGBM QueryScore trigger and hard-benign carrier identities are fixed. At 2%, each clean, control, and poisoned victim uses the current 120,000-row victim training set; controls and poisons add the same 1,200 benign carriers, unchanged or triggered. Per-seed thresholds are chosen on victim validation using the clean XGBoost model and then frozen for matched conditions.\n\nEvaluation uses the separate 120,000-row unused holdout. It is sample-disjoint but from the same weeks as victim training, not a later-time test. This run tests the 2% rate only.\n',encoding='utf-8')
 with (OUT/'checksums.sha256').open('w') as f:
  for p in sorted(OUT.rglob('*')):
   if p.is_file() and p.name!='checksums.sha256': f.write(f'{sha(p)}  {p.relative_to(OUT)}\n')
 print('COMPLETE',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
