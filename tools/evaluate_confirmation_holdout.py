"""Evaluate frozen poison-rate models on the independent unused-row holdout."""
from __future__ import annotations
import csv, hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'
HOLD=ART/'confirmation_holdout_unused_weeks21_44_seed2026'
TRIGGER=ART/'attacker_queryscore_in_sample_fit_seed2026/paired_carriers_600/queryscore_trigger.json'
CLEAN=ART/'victim_lightgbm_optuna_seed2026/victim_lightgbm.txt'
OUT=ART/'confirmation_eval_unused_weeks21_44_seed2026'
RATES=(2,3,5,7,10); SEEDS=range(2026,2036); DIM=2568; BATCH=4096

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def savejson(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def checksums(folder):
 with (folder/'checksums.sha256').open('w') as f:
  for p in sorted(folder.rglob('*')):
   if p.is_file() and p.name!='checksums.sha256': f.write(f'{sha(p)}  {p.relative_to(folder)}\n')
def score(model,X,rows=None,pairs=None):
 if rows is None: rows=np.arange(len(X),dtype=np.int64)
 out=np.empty(len(rows),dtype=np.float64)
 for a in range(0,len(rows),BATCH):
  rr=rows[a:a+BATCH]; x=np.asarray(X[rr],dtype=np.float32)
  if pairs:
   x=x.copy()
   for pair in pairs: x[:,int(pair['feature_id'])]=np.float32(pair['candidate_value'])
  out[a:a+len(rr)]=model.predict(x,num_threads=4)
 return out
def metrics(y,s):
 pred=(s>=THRESH).astype(np.int32); tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'rows':len(y),'accuracy_pct':float(accuracy_score(y,pred)*100),'roc_auc':float(roc_auc_score(y,s)),
         'false_positive_rate_pct':100*fp/(fp+tn),'false_negative_rate_pct':100*fn/(fn+tp),
         'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def ci(vals):
 a=np.asarray(vals,dtype=float); m=float(a.mean()); sd=float(a.std(ddof=1)); half=2.262*sd/np.sqrt(len(a))
 return {'n_seeds':len(a),'mean':m,'sd':sd,'ci95_low':m-half,'ci95_high':m+half}

def main():
 global THRESH
 if OUT.exists(): raise FileExistsError(OUT)
 info=json.loads((HOLD/'partition.json').read_text()); assert info['rows']==120000 and info['benign']==info['malware']==60000
 X=np.memmap(HOLD/'X.dat',dtype='float32',mode='r',shape=(120000,DIM)); y=np.memmap(HOLD/'y.dat',dtype='int32',mode='r',shape=(120000,))
 mal=np.flatnonzero(y==1); trigger_doc=json.loads(TRIGGER.read_text()); pairs=trigger_doc['feature_value_pairs']; assert len(pairs)==19
 THRESH=float(json.loads((ART/'victim_lightgbm_optuna_seed2026/threshold.json').read_text())['value'])
 staging=OUT.with_name(OUT.name+'.building')
 if staging.exists(): raise FileExistsError(staging)
 staging.mkdir(parents=True)
 clean=lgb.Booster(model_file=str(CLEAN)); assert clean.num_feature()==DIM
 cs=score(clean,X); cts=score(clean,X,mal,pairs); np.save(staging/'clean_unmodified_scores.npy',cs,allow_pickle=False); np.save(staging/'clean_triggered_malware_scores.npy',cts,allow_pickle=False)
 clean_metrics=metrics(np.asarray(y),cs); clean_asr=float(np.mean(cts<THRESH))
 savejson(staging/'clean_baseline.json',{'model_sha256':sha(CLEAN),'threshold':THRESH,'unmodified':clean_metrics,'triggered_malware_ASR_pct':100*clean_asr,'triggered_malware_rows':len(mal)})
 rows=[]
 for rate in RATES:
  rd=staging/f'rate_{rate:02d}pct'; rd.mkdir()
  for seed in SEEDS:
   old=ART/f'victim_poison_rate_sweep_in_sample_fit_seed{seed}'/f'rate_{rate:02d}pct'
   sd=rd/f'seed_{seed}'; sd.mkdir()
   cond={}
   for name,short in [('benign_insertion','control'),('poisoned','poisoned')]:
    mp=old/f'victim_{name}_lightgbm.txt'; model=lgb.Booster(model_file=str(mp)); assert model.num_feature()==DIM and model.num_trees()==498
    normal=score(model,X); triggered=score(model,X,mal,pairs); np.save(sd/f'{short}_unmodified_scores.npy',normal,allow_pickle=False); np.save(sd/f'{short}_triggered_malware_scores.npy',triggered,allow_pickle=False)
    m=metrics(np.asarray(y),normal); asr=float(np.mean(triggered<THRESH)); cond[short]={'model_path':str(mp),'model_sha256':sha(mp),'unmodified':m,'triggered_malware_ASR_pct':100*asr,'triggered_malware_rows':len(mal)}
    del model
   control=np.load(sd/'control_triggered_malware_scores.npy',mmap_mode='r'); poison=np.load(sd/'poisoned_triggered_malware_scores.npy',mmap_mode='r'); delta=float(100*(np.mean(poison<THRESH)-np.mean(control<THRESH)))
   flip=int(np.sum((control>=THRESH)&(poison<THRESH)))
   result={'status':'complete','rate_pct_original_victim_benign':rate,'seed':seed,'threshold':THRESH,'trigger_pairs':len(pairs),'clean_baseline_triggered_ASR_pct':100*clean_asr,'conditions':cond,'poison_minus_control_ASR_pp':delta,'control_detected_then_poison_missed_count':flip,'holdout_partition':info['partition']}
   savejson(sd/'results.json',result); rows.append({'rate_pct':rate,'seed':seed,'carriers':round(60000*rate/100),'control_ASR_pct':cond['control']['triggered_malware_ASR_pct'],'poisoned_ASR_pct':cond['poisoned']['triggered_malware_ASR_pct'],'poison_minus_control_ASR_pp':delta,'control_detected_then_poison_missed_count':flip,'control_unmodified_accuracy_pct':cond['control']['unmodified']['accuracy_pct'],'poisoned_unmodified_accuracy_pct':cond['poisoned']['unmodified']['accuracy_pct'],'poisoned_FPR_pct':cond['poisoned']['unmodified']['false_positive_rate_pct'],'poisoned_FNR_pct':cond['poisoned']['unmodified']['false_negative_rate_pct']})
   print(f'completed {rate}% seed {seed}: control={cond["control"]["triggered_malware_ASR_pct"]:.2f}% poison={cond["poisoned"]["triggered_malware_ASR_pct"]:.2f}%',flush=True)
  checksums(rd)
 with (staging/'per_seed_results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 summary=[]
 for rate in RATES:
  group=[r for r in rows if r['rate_pct']==rate]; outrow={'rate_pct':rate,'carriers':group[0]['carriers'],'n_seeds':len(group)}
  for key in ('control_ASR_pct','poisoned_ASR_pct','poison_minus_control_ASR_pp','control_unmodified_accuracy_pct','poisoned_unmodified_accuracy_pct','poisoned_FPR_pct','poisoned_FNR_pct'):
   outrow[key+'_mean_sd_ci95']=ci([r[key] for r in group])
  summary.append(outrow)
 savejson(staging/'summary_by_rate.json',summary)
 manifest={'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'holdout':str(HOLD),'holdout_manifest_sha256':sha(HOLD/'partition.json'),'holdout_rows':120000,'holdout_benign':60000,'holdout_malware':60000,'holdout_weeks':'21-44','threshold':THRESH,'trigger_sha256':sha(TRIGGER),'trigger_pairs':len(pairs),'victim_model_seeds':list(SEEDS),'rates_pct':list(RATES),'models_retrained':False,'settings_changed':False,'purpose':'independent sample-level confirmation; same-time-period holdout, not forward-time evaluation'}
 savejson(staging/'run_manifest.json',manifest); (staging/'README.md').write_text('# Confirmation evaluation on unused weeks 21-44 rows\n\nFrozen clean, unchanged-carrier control, and poisoned LightGBM models were evaluated without retraining on 120,000 unique rows excluded from the original partitions (60,000 benign and 60,000 malware). The rate and seed settings, trigger, model files, and threshold were fixed before evaluation.\n\nThis tests independent samples from the same weeks as victim training. It is not a forward-time test. The prior weeks 53-64 results remain exploratory because that test was viewed during earlier pilots.\n',encoding='utf-8')
 checksums(staging); os.replace(staging,OUT); print('CONFIRMATION EVALUATION COMPLETE',OUT,flush=True)
if __name__=='__main__': main()
