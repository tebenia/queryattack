"""Matched 2% hard-benign vs random carrier comparison on unused confirmation holdout."""
from __future__ import annotations
import csv, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'
PART=ART/'blackbox_temporal_win64_seed2026'
ATT=ART/'blackbox_temporal_win64_seed2026'/'attacker_pool'
ATTACK=ART/'attacker_queryscore_in_sample_fit_seed2026'
CARR=ATTACK/'paired_carriers_600'
VICTIM=ART/'victim_lightgbm_optuna_seed2026'
HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'
HARD_EVAL=ART/'confirmation_eval_unused_weeks21_44_seed2026'
OUT=ART/'carrier_method_confirmation_p02_seed2026_2035'
SEEDS=list(range(2026,2036)); N_CARRIERS=1200; DIM=2568; ROWS=120000; THRESH=0.4526260371853762
TMP=Path('/private/tmp/carrier-method-confirmation')

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
def dump(path,obj): Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def score(model,X,rows=None,pairs=None):
 if rows is None: rows=np.arange(len(X),dtype=np.int64)
 out=np.empty(len(rows),dtype=np.float64)
 for a in range(0,len(rows),4096):
  rr=rows[a:a+4096]; x=np.asarray(X[rr],dtype=np.float32)
  if pairs:
   x=x.copy()
   for p in pairs: x[:,int(p['feature_id'])]=np.float32(p['candidate_value'])
  out[a:a+len(rr)]=model.predict(x,num_threads=4)
 return out
def metric(y,s):
 pred=s>=THRESH; tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'rows':len(y),'accuracy_pct':float(accuracy_score(y,pred)*100),'roc_auc':float(roc_auc_score(y,s)),
  'fpr_pct':100*fp/(fp+tn),'fnr_pct':100*fn/(fn+tp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def train(Xv,yv,extra,params,rounds,tmp,model_path):
 n=len(extra); X=np.memmap(tmp,dtype='float32',mode='w+',shape=(ROWS+n,DIM))
 for a in range(0,ROWS,1024):
  b=min(a+1024,ROWS); X[a:b]=Xv[a:b]
 X[ROWS:]=extra; X.flush(); labels=np.concatenate((np.asarray(yv,dtype=np.int32),np.zeros(n,dtype=np.int32)))
 d=lgb.Dataset(X,label=labels,params={'max_bin':127},free_raw_data=True)
 t=time.time(); model=lgb.train(params,d,num_boost_round=rounds); seconds=time.time()-t
 model.save_model(str(model_path)); del model,d,X; tmp.unlink(missing_ok=True)
 return seconds,sha(model_path)
def main():
 if OUT.exists() and (OUT/'run_manifest.json').exists():
  raise FileExistsError(f'Refusing to overwrite completed output: {OUT}')
 for f in [HOLD/'partition.json',HARD_EVAL/'run_manifest.json',VICTIM/'best_parameters.json',CARR/'queryscore_trigger.json']:
  assert f.exists(),f'Missing prerequisite: {f}'
 hman=json.loads((HARD_EVAL/'run_manifest.json').read_text()); assert hman['status']=='complete' and hman['holdout_rows']==120000
 assert hman['holdout_manifest_sha256']==sha(HOLD/'partition.json')
 OUT.mkdir(parents=True,exist_ok=True); TMP.mkdir(parents=True,exist_ok=True); started=time.time()
 tr=PART/'victim_train'; AX=np.memmap(ATT/'X.dat',dtype='float32',mode='r',shape=(120000,DIM)); AY=np.memmap(ATT/'y.dat',dtype='int32',mode='r')
 Xv=np.memmap(tr/'X.dat',dtype='float32',mode='r',shape=(ROWS,DIM)); Yv=np.memmap(tr/'y.dat',dtype='int32',mode='r',shape=(ROWS,))
 HX=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(ROWS,DIM)); HY=np.memmap(HOLD/'y.dat',dtype='int32',mode='r',shape=(ROWS,))
 mal=np.flatnonzero(HY==1); pairs=json.loads((CARR/'queryscore_trigger.json').read_text())['feature_value_pairs']; assert len(pairs)==19 and len(mal)==60000
 pdoc=json.loads((VICTIM/'best_parameters.json').read_text()); rounds=int(pdoc['final_rounds']); assert rounds==498
 tdoc=json.loads((VICTIM/'threshold.json').read_text()); assert abs(float(tdoc['value'])-THRESH)<1e-12
 rank=pd.read_csv(ATTACK/'fit_benign_carrier_ranking.csv'); local=rank['attacker_pool_local_row'].to_numpy(dtype=np.int64); hashes=rank['sha256'].astype(str).to_numpy()
 assert len(local)==42000 and np.all(AY[local]==0)
 global_rows=np.load(ATT/'global_source_rows.npy',allow_pickle=False)
 with (tr/'metadata.csv').open() as f: victim_hashes={str(r['sha256']) for r in csv.DictReader(f)}
 assert not victim_hashes.intersection(hashes)
 params=pdoc['parameters'].copy(); clean_eval=json.loads((HARD_EVAL/'clean_baseline.json').read_text())
 rows=[]; per_seed=[]
 for seed in SEEDS:
  folder=OUT/f'seed_{seed}'; folder.mkdir(exist_ok=True)
  # One deterministic random subset from the same 42,000-row benign candidate pool per paired seed.
  rng=np.random.default_rng(seed); positions=np.sort(rng.choice(len(local),N_CARRIERS,replace=False)); chosen=local[positions]
  control=np.asarray(AX[chosen],dtype=np.float32).copy(); poisoned=control.copy()
  for p in pairs: poisoned[:,int(p['feature_id'])]=np.float32(p['candidate_value'])
  assert np.all(AY[chosen]==0) and not np.array_equal(control,poisoned)
  pd.DataFrame({'position':np.arange(N_CARRIERS),'attacker_pool_local_row':chosen,'global_source_row':global_rows[chosen],'sha256':hashes[positions]}).to_csv(folder/'random_carriers.csv',index=False)
  seed_params=params.copy()
  for key in ('seed','data_random_seed','feature_fraction_seed','bagging_seed'): seed_params[key]=seed
  cond={}; train_logs=[]
  for name,extra in [('control',control),('poisoned',poisoned)]:
   model_path=folder/f'{name}_lightgbm.txt'; tmp=TMP/f'{seed}_{name}.dat'
   seconds,model_sha=train(Xv,Yv,extra,seed_params,rounds,tmp,model_path)
   model=lgb.Booster(model_file=str(model_path)); normal=score(model,HX); triggered=score(model,HX,mal,pairs)
   np.save(folder/f'{name}_holdout_unmodified_scores.npy',normal,allow_pickle=False)
   np.save(folder/f'{name}_holdout_triggered_malware_scores.npy',triggered,allow_pickle=False)
   cond[name]={'model_sha256':model_sha,'unmodified':metric(np.asarray(HY),normal),
    'triggered_malware_ASR_pct':float(np.mean(triggered<THRESH)*100),'triggered_malware_rows':len(mal)}
   train_logs.append({'condition':name,'train_seconds':seconds,'train_rows':ROWS+N_CARRIERS,'added_benign':N_CARRIERS})
   del model
  hard_path=HARD_EVAL/f'rate_02pct/seed_{seed}/results.json'; hard=json.loads(hard_path.read_text())
  hard_control=hard['conditions']['control']['triggered_malware_ASR_pct']; hard_poison=hard['conditions']['poisoned']['triggered_malware_ASR_pct']
  hard_delta=hard['poison_minus_control_ASR_pp']
  rand_delta=cond['poisoned']['triggered_malware_ASR_pct']-cond['control']['triggered_malware_ASR_pct']
  result={'status':'complete','seed':seed,'carrier_method':'uniform random from the same 42,000 benign attacker-fit candidates',
   'carriers':N_CARRIERS,'poison_rate_pct_original_victim_benign':2,'trigger_pairs':len(pairs),'threshold':THRESH,
   'holdout_manifest_sha256':hman['holdout_manifest_sha256'],'random':cond,
   'hard_benign_reference':{'control_ASR_pct':hard_control,'poisoned_ASR_pct':hard_poison,'poison_minus_control_ASR_pp':hard_delta},
   'random_poison_minus_control_ASR_pp':rand_delta,'random_minus_hard_delta_pp':rand_delta-hard_delta,'training_runs':train_logs,
   'limitations':'Feature-vector experiment. Holdout is sample-disjoint but same weeks 21-44 as victim training; this is not forward-time evaluation.'}
  dump(folder/'results.json',result); per_seed.append(result)
  rows.append({'seed':seed,'hard_control_ASR_pct':hard_control,'hard_poisoned_ASR_pct':hard_poison,'hard_delta_pp':hard_delta,
   'random_control_ASR_pct':cond['control']['triggered_malware_ASR_pct'],'random_poisoned_ASR_pct':cond['poisoned']['triggered_malware_ASR_pct'],
   'random_delta_pp':rand_delta,'random_minus_hard_delta_pp':rand_delta-hard_delta,
   'hard_poisoned_accuracy_pct':hard['conditions']['poisoned']['unmodified']['accuracy_pct'],
   'random_poisoned_accuracy_pct':cond['poisoned']['unmodified']['accuracy_pct']})
  print(f"seed {seed}: hard delta={hard_delta:.2f}pp; random delta={rand_delta:.2f}pp; random minus hard={rand_delta-hard_delta:+.2f}pp",flush=True)
 fields=list(rows[0]);
 with (OUT/'per_seed_comparison.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
 tcrit=2.262157162740992
 def ci(vals):
  a=np.asarray(vals,dtype=float); m=float(a.mean()); sd=float(a.std(ddof=1)); h=tcrit*sd/np.sqrt(len(a)); return {'n_seeds':len(a),'mean':m,'sd':sd,'ci95_low':m-h,'ci95_high':m+h}
 summary={k:ci([r[k] for r in rows]) for k in ['hard_delta_pp','random_delta_pp','random_minus_hard_delta_pp','hard_poisoned_ASR_pct','random_poisoned_ASR_pct']}
 dump(OUT/'summary.json',summary)
 manifest={'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-started,
  'dataset':'EMBER2024 Win64 separated attacker/victim protocol','victim_model':'LightGBM','seeds':SEEDS,'poison_rate_pct_original_victim_benign':2,
  'poisoned_carriers_per_seed':N_CARRIERS,'trials':10,'selected_victim_params_source':str(VICTIM/'best_parameters.json'),
  'trigger_method':'attacker LightGBM Original QueryScore','trigger_sha256':sha(CARR/'queryscore_trigger.json'),
  'hard_benign_pool':'top 1,200 from same 42,000 benign attacker-fit candidate pool, fixed across seeds',
  'random_pool':'uniform sample of 1,200 from same 42,000 benign attacker-fit candidate pool, RNG seed equals paired victim seed',
  'carrier_pool_overlap_check':'all 42,000 attacker-fit candidates are disjoint from victim train, validation, and final-test hashes',
  'control':'same carriers inserted unmodified for each method','poison':'same carrier identities with fixed 19-pair trigger applied',
  'confirmation_holdout':str(HOLD),'holdout_manifest_sha256':hman['holdout_manifest_sha256'],'holdout_rows':120000,'holdout_weeks':'21-44; sample-disjoint, not forward-time',
  'threshold_rule':'clean victim validation threshold fixed at 0.4526260371853762','models_retrained':True,
  'limitations':['Historical final-test pilot is not used here.','Holdout is sample-disjoint but same time window, not forward-time.','Hard-benign reference arm uses existing hard-benign confirmation models; random arm is newly trained.']}
 dump(OUT/'run_manifest.json',manifest)
 (OUT/'README.md').write_text('# Matched 2% carrier-method comparison\n\nCompares the existing 10-seed hard-benign LightGBM confirmation results with newly trained random-carrier conditions. Both use 1,200 benign carriers (2% of the original 60,000 victim-benign rows), the same fixed 19-pair attacker QueryScore trigger, victim LightGBM parameters, per-seed randomness, frozen validation threshold, victim training data, and the sample-disjoint weeks 21-44 confirmation holdout. Random carriers are sampled without replacement from the same 42,000 benign attacker-fit candidates; each seed has its own deterministic random sample. For each method, control and poison use the same carrier identities.\n\nPrimary comparison: poisoned ASR minus its method-matched benign-insertion control; compare that paired effect across seeds. This is feature-vector evidence on a same-period holdout, not forward-time evaluation or PE-file realization.\n',encoding='utf-8')
 for folder in [OUT,*[OUT/f'seed_{s}' for s in SEEDS]]:
  with (folder/'checksums.sha256').open('w') as f:
   for p in sorted(folder.iterdir()):
    if p.is_file() and p.name!='checksums.sha256': f.write(f'{sha(p)}  {p.name}\n')
 print('COMPLETE',json.dumps(summary,indent=2),flush=True)
 print(f'ELAPSED_SECONDS {time.time()-started:.1f}',flush=True)
if __name__=='__main__': main()
