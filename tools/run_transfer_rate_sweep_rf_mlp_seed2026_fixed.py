"""Fixed-configuration RandomForest/MLP multi-rate transfer sweep, seed 2026."""
from __future__ import annotations
import csv, gc, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'
PART=ART/'blackbox_temporal_win64_seed2026'; HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'
ATTACK=ART/'attacker_queryscore_in_sample_fit_seed2026'; RANK=ATTACK/'fit_benign_carrier_ranking.csv'; TRIG=ATTACK/'paired_carriers_600/queryscore_trigger.json'
OUT=ART/'cross_model_transfer_rates_03_05_07_10_seed2026_randomforest_mlp_fixed_defaults'
SEED=2026; RATES=(3,5,7,10); DIM=2568; NTRAIN=120000; NHOLD=120000; BATCH=4096
FIXED={
 'RandomForest': {'n_estimators':100,'max_leaf_nodes':64,'max_features':'sqrt','n_jobs':-1},
 'MLP': {'hidden_layer_sizes':(64,),'max_iter':100,'learning_rate_init':0.001,'early_stopping':True,'n_iter_no_change':5,'scaler':'StandardScaler(with_mean=False)'},
}
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def writej(path,obj): Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def make_model(family,seed):
 if family=='RandomForest': return RandomForestClassifier(n_estimators=100,max_leaf_nodes=64,max_features='sqrt',n_jobs=-1,random_state=seed)
 return make_pipeline(StandardScaler(with_mean=False),MLPClassifier(hidden_layer_sizes=(64,),max_iter=100,learning_rate_init=0.001,early_stopping=True,n_iter_no_change=5,random_state=seed))
def predict(model,X,rows=None,pairs=None):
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
 pred=s>=t; tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'rows':len(y),'accuracy_pct':100*float(accuracy_score(y,pred)),'roc_auc':float(roc_auc_score(y,s)),'fpr_pct':100*fp/(fp+tn),'fnr_pct':100*fn/(fn+tp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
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
 rank=pd.read_csv(RANK); local=rank['attacker_pool_local_row'].to_numpy(np.int64); rhash=rank['sha256'].astype(str).to_numpy(); assert len(local)==42000
 ax=np.memmap(PART/'attacker_pool/X.dat',dtype='float32',mode='r',shape=(NTRAIN,DIM)); ay=np.memmap(PART/'attacker_pool/y.dat',dtype='int32',mode='r',shape=(NTRAIN,)); grows=np.load(PART/'attacker_pool/global_source_rows.npy',allow_pickle=False); assert np.all(ay[local]==0)
 trighash=sha(TRIG); holdhash=sha(HOLD/'partition.json'); allrows=[]
 for family in ('RandomForest','MLP'):
  model_dir=OUT/('random_forest' if family=='RandomForest' else 'mlp'); model_dir.mkdir(exist_ok=True)
  clean=make_model(family,SEED); st=time.time(); clean.fit(np.asarray(X,dtype=np.float32),np.asarray(y,dtype=np.int32)); clean_fit=time.time()-st
  vscore=predict(clean,VX); thr,ba=select_threshold(np.asarray(Vy),vscore); cscore=predict(clean,HX); ctrig=predict(clean,HX,mal,pairs)
  cleanpath=model_dir/'clean_model.joblib'; joblib.dump(clean,cleanpath,compress=1)
  np.save(model_dir/'clean_validation_scores.npy',vscore,allow_pickle=False); np.save(model_dir/'clean_holdout_scores.npy',cscore,allow_pickle=False); np.save(model_dir/'clean_triggered_malware_scores.npy',ctrig,allow_pickle=False)
  cleaninfo={'threshold':thr,'validation_balanced_accuracy_pct':100*ba,'unmodified_holdout':metrics(np.asarray(hy),cscore,thr),'triggered_malware_ASR_pct':float(np.mean(ctrig<thr)*100),'fit_seconds':clean_fit,'model_sha256':sha(cleanpath)}
  del clean,vscore,cscore,ctrig; gc.collect(); familyrows=[]
  for pct in RATES:
   n=round(60000*pct/100); chosen=local[:n]; carrier=np.asarray(ax[chosen],dtype=np.float32).copy(); poison=carrier.copy()
   for q in pairs: poison[:,int(q['feature_id'])]=np.float32(q['candidate_value'])
   folder=model_dir/f'rate_{pct:02d}pct'; folder.mkdir(exist_ok=True)
   pd.DataFrame({'position':np.arange(n),'attacker_pool_local_row':chosen,'global_source_row':grows[chosen],'sha256':rhash[:n]}).to_csv(folder/'selected_carriers.csv',index=False)
   result={'model':family,'rate_pct':pct,'carriers':n,'threshold':thr,'clean':cleaninfo}
   for cond,extra in (('control',carrier),('poisoned',poison)):
    est=make_model(family,SEED); xa=np.empty((NTRAIN+n,DIM),dtype=np.float32); xa[:NTRAIN]=X; xa[NTRAIN:]=extra; ya=np.empty(NTRAIN+n,dtype=np.int32); ya[:NTRAIN]=y; ya[NTRAIN:]=0
    st=time.time(); est.fit(xa,ya); fitsecs=time.time()-st; del xa,ya; norm=predict(est,HX); trig=predict(est,HX,mal,pairs)
    mp=folder/(cond+'_model.joblib'); joblib.dump(est,mp,compress=1); np.save(folder/(cond+'_holdout_unmodified_scores.npy'),norm,allow_pickle=False); np.save(folder/(cond+'_holdout_triggered_malware_scores.npy'),trig,allow_pickle=False)
    result[cond]={'unmodified':metrics(np.asarray(hy),norm,thr),'triggered_malware_ASR_pct':float(np.mean(trig<thr)*100),'train_seconds':fitsecs,'model_sha256':sha(mp)}
    del est,norm,trig; gc.collect()
   result['poison_minus_control_ASR_pp']=result['poisoned']['triggered_malware_ASR_pct']-result['control']['triggered_malware_ASR_pct']; writej(folder/'results.json',result)
   entries=[f'{sha(f)}  {f.name}' for f in sorted(folder.iterdir()) if f.is_file() and f.name!='checksums.sha256']; (folder/'checksums.sha256').write_text('\n'.join(entries)+'\n')
   row={'model':family,'rate_pct':pct,'carriers':n,'seed':SEED,'threshold':thr,'clean_ASR_pct':cleaninfo['triggered_malware_ASR_pct'],'control_ASR_pct':result['control']['triggered_malware_ASR_pct'],'poisoned_ASR_pct':result['poisoned']['triggered_malware_ASR_pct'],'poison_minus_control_ASR_pp':result['poison_minus_control_ASR_pp'],'control_accuracy_pct':result['control']['unmodified']['accuracy_pct'],'poisoned_accuracy_pct':result['poisoned']['unmodified']['accuracy_pct'],'control_train_seconds':result['control']['train_seconds'],'poison_train_seconds':result['poisoned']['train_seconds']}
   familyrows.append(row); allrows.append(row); print(f"{family} {pct}% seed {SEED}: clean={row['clean_ASR_pct']:.2f}% control={row['control_ASR_pct']:.2f}% poison={row['poisoned_ASR_pct']:.2f}% delta={row['poison_minus_control_ASR_pp']:.2f}pp",flush=True)
  with (model_dir/'per_rate_results.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(familyrows[0])); w.writeheader(); w.writerows(familyrows)
  writej(model_dir/'run_manifest.json',{'status':'complete','model':family,'seed':SEED,'optuna_used':False,'cross_validation_folds_used':False,'parameters':FIXED[family],'clean_threshold':'max balanced accuracy on victim_validation; frozen across rate conditions','rates_pct':list(RATES),'poison_counts':[round(60000*p/100) for p in RATES],'carrier_rule':'nested top-ranked hard-benign prefix of 42,000 benign attacker-fit rows','trigger_sha256':trighash,'holdout_manifest_sha256':holdhash,'holdout':'sample-disjoint weeks 21-44 confirmation holdout; not forward-time','tuning_data':'none; fixed project defaults; clean model fitted on victim_train only','sklearn_version':sklearn.__version__,'one_seed_limit':'single-seed descriptive results; no across-seed interval'})
 with (OUT/'per_rate_results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
 root={'status':'complete','completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-started,'models':['RandomForest','MLP'],'seed':SEED,'optuna_used':False,'cross_validation_folds_used':False,'fixed_parameters':FIXED,'rates_pct':list(RATES),'fits':16,'poison_rate_denominator':'60,000 original victim-benign rows','controls':'same hard-benign attacker carrier identities inserted unmodified','poisons':'same carrier identities modified with fixed 19-pair Original QueryScore trigger','holdout':'120,000 sample-disjoint weeks 21-44 confirmation set, not forward-time','threshold':'selected from each clean model on victim_validation and reused across its matched conditions'}
 writej(OUT/'run_manifest.json',root); entries=[f'{sha(f)}  {f.relative_to(OUT)}' for f in sorted(OUT.rglob('*')) if f.is_file() and f.name!='checksums.sha256']; (OUT/'checksums.sha256').write_text('\n'.join(entries)+'\n')
 print('COMPLETE',json.dumps(allrows,indent=2),flush=True)
if __name__=='__main__': main()
