"""Matched poison-rate sweep for in-sample attacker-fit hard-benign carriers."""
from __future__ import annotations
import argparse, csv, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, log_loss, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'
PART=ART/'blackbox_temporal_win64_seed2026'
ATTACKER=ART/'blackbox_temporal_win64_seed2026'/'attacker_pool'
CARR_ROOT=ART/'attacker_queryscore_in_sample_fit_seed2026'
CARR=CARR_ROOT/'paired_carriers_600'
VICTIM=ART/'victim_lightgbm_optuna_seed2026'
parser=argparse.ArgumentParser(); parser.add_argument('--seed',type=int,required=True); SEED=parser.parse_args().seed
OUT=ART/f'victim_poison_rate_sweep_in_sample_fit_seed{SEED}'
TMP=Path('/private/tmp/victim-poison-rate-sweep-seed2026')
RATES=(2,3,5,7,10)
BASE_BENIGN=60000
BASE_ROWS=120000
FEATURES=2568

def sha(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def dump(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def write_checksums(folder):
 with (folder/'checksums.sha256').open('w') as f:
  for p in sorted(folder.iterdir()):
   if p.is_file() and p.name!='checksums.sha256': f.write(f'{sha(p)}  {p.name}\n')
def evaluate(y,scores,threshold):
 pred=scores>=threshold
 tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'rows':len(y),'threshold':float(threshold),'accuracy':float(accuracy_score(y,pred)),
  'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'roc_auc':float(roc_auc_score(y,scores)),
  'average_precision':float(average_precision_score(y,scores)),'log_loss':float(log_loss(y,scores)),
  'false_positive_rate':fp/(fp+tn),'false_negative_rate':fn/(fn+tp),'detection_rate':tp/(tp+fn),
  'confusion_matrix':{'tn':tn,'fp':fp,'fn':fn,'tp':tp}}
def score_model(model,X,y,threshold):
 scores=np.empty(len(y),dtype=np.float64)
 for a in range(0,len(y),4096):
  b=min(a+4096,len(y)); scores[a:b]=model.predict(np.asarray(X[a:b],dtype=np.float32),num_threads=4)
 return scores,evaluate(y,scores,threshold)
def score_triggered(model,X,mal_idx,pairs,threshold):
 scores=np.empty(len(mal_idx),dtype=np.float64)
 for a in range(0,len(mal_idx),2048):
  b=min(a+2048,len(mal_idx)); x=np.asarray(X[mal_idx[a:b]],dtype=np.float32).copy()
  for pair in pairs: x[:,int(pair['feature_id'])]=np.float32(pair['candidate_value'])
  scores[a:b]=model.predict(x,num_threads=4)
 misses=scores<threshold
 return scores,{'rows':len(scores),'threshold':threshold,'unconditional_ASR':float(np.mean(misses)),
  'benign_predictions':int(misses.sum()),'malware_predictions':int((~misses).sum()),
  'mean_malware_score':float(np.mean(scores)),'median_malware_score':float(np.median(scores))}
def train_augmented(Xv,yv,carriers,params,rounds,tmp_path,model_path):
 n=len(carriers); rows=BASE_ROWS+n
 aug=np.memmap(tmp_path,dtype='float32',mode='w+',shape=(rows,FEATURES))
 for a in range(0,BASE_ROWS,1024): aug[a:min(a+1024,BASE_ROWS)]=Xv[a:min(a+1024,BASE_ROWS)]
 aug[BASE_ROWS:]=carriers; aug.flush()
 labels=np.concatenate([np.asarray(yv,dtype=np.int32),np.zeros(n,dtype=np.int32)])
 data=lgb.Dataset(aug,label=labels,params={'max_bin':127},free_raw_data=True)
 t0=time.time(); model=lgb.train(params,data,num_boost_round=rounds); elapsed=time.time()-t0
 model.save_model(str(model_path)); check=lgb.Booster(model_file=str(model_path))
 assert check.num_trees()==rounds and check.num_feature()==FEATURES
 del model,data,aug,check; tmp_path.unlink()
 return elapsed,sha(model_path),sha_path_matrix(tmp_path.parent/(tmp_path.stem+'.gone')) if False else None
def sha_path_matrix(_): return None
def main():
 assert not OUT.exists(),f'Refusing to overwrite {OUT}'
 OUT.mkdir(parents=True); TMP.mkdir(parents=True,exist_ok=True)
 started=time.time()
 tr=PART/'victim_train'; va=PART/'victim_validation'; te=PART/'final_test'
 ti=json.loads((tr/'partition.json').read_text()); vi=json.loads((va/'partition.json').read_text()); ei=json.loads((te/'partition.json').read_text())
 assert (ti['rows'],ti['benign'],ti['malware'])==(120000,60000,60000)
 assert (vi['rows'],vi['benign'],vi['malware'])==(80000,40000,40000)
 assert (ei['rows'],ei['benign'],ei['malware'])==(119993,59993,60000)
 pdoc=json.loads((VICTIM/'best_parameters.json').read_text()); tdoc=json.loads((VICTIM/'threshold.json').read_text())
 params=pdoc['parameters'].copy(); rounds=int(pdoc['final_rounds']); threshold=float(tdoc['value'])
 for key in ('seed','data_random_seed','feature_fraction_seed','bagging_seed'): params[key]=SEED
 assert rounds==498 and abs(threshold-0.4526260371853762)<1e-15
 trigger=json.loads((CARR/'queryscore_trigger.json').read_text()); pairs=trigger['feature_value_pairs']; assert len(pairs)==19
 carrier_manifest=json.loads((CARR/'paired_carrier_manifest.json').read_text())
 assert carrier_manifest['model_was_fit_on_ranked_carrier_samples'] is True
 rank=pd.read_csv(CARR_ROOT/'fit_benign_carrier_ranking.csv')
 assert len(rank)==42000 and rank['attacker_surrogate_malware_score'].is_monotonic_decreasing
 ranked_local=rank['attacker_pool_local_row'].to_numpy(dtype=np.int64)
 ranked_sha=rank['sha256'].astype(str).to_numpy()
 Xv=np.memmap(tr/'X.dat',dtype='float32',mode='r',shape=(BASE_ROWS,FEATURES)); yv=np.memmap(tr/'y.dat',dtype='int32',mode='r')
 Vx=np.memmap(va/'X.dat',dtype='float32',mode='r',shape=(80000,FEATURES)); Vy=np.memmap(va/'y.dat',dtype='int32',mode='r')
 TX=np.memmap(te/'X.dat',dtype='float32',mode='r',shape=(119993,FEATURES)); Ty=np.memmap(te/'y.dat',dtype='int32',mode='r')
 Ax=np.memmap(ATTACKER/'X.dat',dtype='float32',mode='r',shape=(120000,FEATURES)); Ay=np.memmap(ATTACKER/'y.dat',dtype='int32',mode='r')
 assert np.all(Ay[ranked_local[:6000]]==0)
 # Confirm the chosen attacker rows do not occur in victim training, validation, or final test.
 carrier_hashes=set(ranked_sha[:6000])
 victim_hashes=set()
 for folder in (tr,va,te):
  with (folder/'metadata.csv').open() as f: victim_hashes.update(str(x['sha256']) for x in csv.DictReader(f))
 assert not carrier_hashes.intersection(victim_hashes)
 clean=lgb.Booster(model_file=str(VICTIM/'victim_lightgbm.txt'))
 assert clean.num_trees()==rounds and clean.num_feature()==FEATURES
 clean_val,clean_val_metrics=score_model(clean,Vx,Vy,threshold)
 clean_test,clean_test_metrics=score_model(clean,TX,Ty,threshold)
 mal_idx=np.flatnonzero(Ty==1)
 clean_trig,clean_trig_metrics=score_triggered(clean,TX,mal_idx,pairs,threshold)
 np.save(OUT/'clean_victim_validation_scores.npy',clean_val,allow_pickle=False)
 np.save(OUT/'clean_victim_final_test_scores.npy',clean_test,allow_pickle=False)
 np.save(OUT/'clean_victim_final_test_triggered_malware_scores.npy',clean_trig,allow_pickle=False)
 baseline={'threshold':threshold,'victim_validation':clean_val_metrics,'final_test_unmodified':clean_test_metrics,'final_test_triggered_malware':clean_trig_metrics,'model_sha256':sha(VICTIM/'victim_lightgbm.txt')}
 dump(OUT/'clean_baseline.json',baseline)
 summary=[]
 for pct in RATES:
  n=round(BASE_BENIGN*pct/100)
  assert n<=len(ranked_local)
  folder=OUT/f'rate_{pct:02d}pct'; folder.mkdir()
  selected_local=ranked_local[:n]; selected_global=np.load(ATTACKER/'global_source_rows.npy',allow_pickle=False)[selected_local]
  carriers=np.asarray(Ax[selected_local],dtype=np.float32).copy(); poisoned=carriers.copy()
  for pair in pairs: poisoned[:,int(pair['feature_id'])]=np.float32(pair['candidate_value'])
  assert np.all(Ay[selected_local]==0) and not np.array_equal(carriers,poisoned)
  pd.DataFrame({'position':np.arange(n),'attacker_pool_local_row':selected_local,'global_source_row':selected_global,'sha256':ranked_sha[:n],'attacker_surrogate_malware_score':rank['attacker_surrogate_malware_score'].to_numpy()[:n]}).to_csv(folder/'selected_carriers.csv',index=False)
  condition_metrics={}; test_scores={}; triggered_scores={}; train_logs=[]
  for condition,extra in [('benign_insertion',carriers),('poisoned',poisoned)]:
   model_path=folder/f'victim_{condition}_lightgbm.txt'; tmp_path=TMP/f'{condition}_{pct}pct_train.dat'
   print(f'Rate {pct}%: training {condition} model on {BASE_ROWS+n:,} rows',flush=True)
   seconds,model_hash,_=train_augmented(Xv,yv,extra,params,rounds,tmp_path,model_path)
   model=lgb.Booster(model_file=str(model_path))
   val_scores,val_metric=score_model(model,Vx,Vy,threshold)
   tst_scores,tst_metric=score_model(model,TX,Ty,threshold)
   trig_scores,trig_metric=score_triggered(model,TX,mal_idx,pairs,threshold)
   np.save(folder/f'{condition}_victim_validation_scores.npy',val_scores,allow_pickle=False)
   np.save(folder/f'{condition}_final_test_scores.npy',tst_scores,allow_pickle=False)
   np.save(folder/f'{condition}_final_test_triggered_malware_scores.npy',trig_scores,allow_pickle=False)
   condition_metrics[condition]={'victim_validation':val_metric,'final_test_unmodified':tst_metric,'final_test_triggered_malware':trig_metric}
   test_scores[condition]=tst_scores; triggered_scores[condition]=trig_scores
   train_logs.append({'condition':condition,'train_rows':BASE_ROWS+n,'inserted_benign_rows':n,'poison_rate_percent_of_original_victim_benign':pct,'seconds':seconds,'model_sha256':model_hash})
   del model
  ctl=triggered_scores['benign_insertion']<threshold; poi=triggered_scores['poisoned']<threshold; cln=clean_trig<threshold
  paired={'poison_ASR_minus_unchanged_carrier_control_pp':float((poi.mean()-ctl.mean())*100),
   'control_detected_then_poison_missed_count':int(((~ctl)&poi).sum()),
   'control_detected_then_poison_missed_pct_of_all_malware':float(((~ctl)&poi).mean()*100),
   'clean_triggered_ASR_minus_poisoned_ASR_pp':float((poi.mean()-cln.mean())*100),
   'clean_detected_then_poison_missed_count':int(((~cln)&poi).sum())}
  result={'status':'complete','setting':'in_sample_attacker_fit_hard_benign','poison_rate_percent_of_original_victim_benign':pct,
   'poisoned_carriers':n,'victim_original_training_rows':BASE_ROWS,'augmented_training_rows_per_retrained_model':BASE_ROWS+n,
   'augmented_benign_rows':BASE_BENIGN+n,'augmented_malware_rows':60000,'trigger_pairs':len(pairs),
   'trigger_sha256':sha(CARR/'queryscore_trigger.json'),'carrier_selection_pool_benign_rows':len(ranked_local),
   'carrier_selection':'top-ranked prefix of 42,000 benign attacker fit rows, scored in-sample by the same attacker LightGBM surrogate',
   'selected_carrier_score_mean':float(rank['attacker_surrogate_malware_score'].to_numpy()[:n].mean()),
   'training_seed':SEED,'victim_parameters_source':str(VICTIM/'best_parameters.json'),'boosting_rounds':rounds,'threshold':threshold,
   'victim_validation':condition_metrics,'final_test_unmodified':{k:condition_metrics[k]['final_test_unmodified'] for k in condition_metrics},
   'final_test_triggered_malware':{'clean':clean_trig_metrics,**{k:condition_metrics[k]['final_test_triggered_malware'] for k in condition_metrics}},
   'paired_effects':paired,'training_runs':train_logs,'clean_baseline':baseline,
   'limitations':'Single-seed exploratory feature-vector sweep. Common final test was viewed in prior experiments before this sweep; no tuning was performed. No PE files modified.'}
  dump(folder/'results.json',result)
  (folder/'README.md').write_text(f'# {pct}% in-sample fit-pool poison rate\\n\\nUses the top {n:,} benign carrier rows from the frozen attacker-fit ranking. Rate denominator is the victim original 60,000 benign training rows. Matched unchanged-carrier and trigger-poisoned models use the same identities, seed, hyperparameters, frozen trigger and threshold.\\n\\nExploratory single-seed feature-vector result; common final test was previously viewed.\\n')
  write_checksums(folder)
  summary.append({'poison_rate_pct_original_benign':pct,'poisoned_rows':n,'augmented_train_rows':BASE_ROWS+n,
   'control_ASR_pct':condition_metrics['benign_insertion']['final_test_triggered_malware']['unconditional_ASR']*100,
   'poisoned_ASR_pct':condition_metrics['poisoned']['final_test_triggered_malware']['unconditional_ASR']*100,
   'ASR_increase_over_control_pp':paired['poison_ASR_minus_unchanged_carrier_control_pp'],
   'clean_accuracy_pct':clean_test_metrics['accuracy']*100,
   'control_unmodified_accuracy_pct':condition_metrics['benign_insertion']['final_test_unmodified']['accuracy']*100,
   'poisoned_unmodified_accuracy_pct':condition_metrics['poisoned']['final_test_unmodified']['accuracy']*100,
   'poisoned_FPR_pct':condition_metrics['poisoned']['final_test_unmodified']['false_positive_rate']*100,
   'poisoned_FNR_pct':condition_metrics['poisoned']['final_test_unmodified']['false_negative_rate']*100,
   'control_detected_then_poison_missed':paired['control_detected_then_poison_missed_count']})
  print(f"COMPLETE rate {pct}%: control ASR={summary[-1]['control_ASR_pct']:.4f}%, poison ASR={summary[-1]['poisoned_ASR_pct']:.4f}%, increase={summary[-1]['ASR_increase_over_control_pp']:.4f} pp",flush=True)
 with (OUT/'rate_sweep_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 manifest={'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'rates_percent_of_original_victim_benign':list(RATES),
  'poison_counts':[round(BASE_BENIGN*p/100) for p in RATES],'attacker_carrier_setting':'in_sample attacker-fit hard-benign; selected prefixes from 42,000 benign fit rows',
  'common_trigger_sha256':sha(CARR/'queryscore_trigger.json'),'common_test_malware_rows':60000,'victim_training_seed':SEED,'boosting_rounds':rounds,
  'threshold':threshold,'final_test_previously_viewed':True,'tuning_on_final_test':False,'carrier_ids_are_nested_prefixes':True}
 dump(OUT/'run_manifest.json',manifest)
 readme = """# In-sample fit-pool poison-rate sweep

Rates are 2%, 3%, 5%, 7%, and 10% of the victim's original 60,000 benign training rows (1,200, 1,800, 3,000, 4,200, and 6,000 carriers). Each rate has an unchanged-carrier control and a triggered-carrier model with the same selected identities, frozen 19-pair trigger, Optuna victim parameters, 498 rounds, seed, and validation threshold. Carriers are nested prefixes of the attacker surrogate's in-sample hard-benign ranking from 42,000 benign fit rows.

This fixed, post-hoc sweep is exploratory because the common final test was viewed in earlier pilots. The final test is not used to tune settings. All results are feature-space only; no executables are modified. Each rate has a separate folder with models, scores, metrics, selected carrier identities, and checksums.
"""
 (OUT/'README.md').write_text(readme)
 write_checksums(OUT)
 print('SWEEP COMPLETE',json.dumps(summary,indent=2),flush=True)
 print(f'ELAPSED_SECONDS {time.time()-started:.1f}',flush=True)
if __name__=='__main__': main()
