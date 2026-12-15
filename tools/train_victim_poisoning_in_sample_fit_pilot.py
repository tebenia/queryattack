"""Matched clean / benign-insertion / poisoned LightGBM pilot."""
from __future__ import annotations
import csv, hashlib, json, time, shutil
from datetime import datetime, timezone
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, log_loss, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'
PART=ART/'blackbox_temporal_win64_seed2026'
CARR=ART/'attacker_queryscore_in_sample_fit_seed2026'/'paired_carriers_600'
VICTIM=ART/'victim_lightgbm_optuna_seed2026'
OUT=ART/'victim_poisoning_in_sample_fit_seed2026'
TMP=Path('/private/tmp/victim-poison-pilot')

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def evaluate(y,scores,threshold):
 pred=scores>=threshold
 tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'rows':len(y),'threshold':float(threshold),'accuracy':float(accuracy_score(y,pred)),
  'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'roc_auc':float(roc_auc_score(y,scores)),
  'average_precision':float(average_precision_score(y,scores)),'log_loss':float(log_loss(y,scores)),
  'false_positive_rate':fp/(fp+tn),'false_negative_rate':fn/(fn+tp),'detection_rate':tp/(tp+fn),
  'confusion_matrix':{'tn':tn,'fp':fp,'fn':fn,'tp':tp}}
def main():
 assert not OUT.exists(),f'Output exists: {OUT}'
 OUT.mkdir(parents=True); TMP.mkdir(parents=True,exist_ok=True)
 started=time.time()
 clean_dir=PART/'victim_train'; val_dir=PART/'victim_validation'; test_dir=PART/'final_test'
 train_info=json.loads((clean_dir/'partition.json').read_text())
 val_info=json.loads((val_dir/'partition.json').read_text())
 test_info=json.loads((test_dir/'partition.json').read_text())
 assert (train_info['rows'],train_info['benign'],train_info['malware'])==(120000,60000,60000)
 assert (val_info['rows'],val_info['benign'],val_info['malware'])==(80000,40000,40000)
 assert (test_info['rows'],test_info['benign'],test_info['malware'])==(119993,59993,60000)
 params_doc=json.loads((VICTIM/'best_parameters.json').read_text())
 threshold_doc=json.loads((VICTIM/'threshold.json').read_text())
 params=params_doc['parameters']; rounds=int(params_doc['final_rounds']); threshold=float(threshold_doc['value'])
 assert rounds==498 and abs(threshold-0.4526260371853762)<1e-15
 trigger=json.loads((CARR/'queryscore_trigger.json').read_text())
 pairs=trigger['feature_value_pairs']; assert len(pairs)==19
 carr_manifest=json.loads((CARR/'paired_carrier_manifest.json').read_text())
 assert carr_manifest['carrier_rows']==600
 Xv=np.memmap(clean_dir/'X.dat',dtype='float32',mode='r',shape=(120000,2568))
 yv=np.memmap(clean_dir/'y.dat',dtype='int32',mode='r')
 Xc=np.memmap(CARR/'X_control.dat',dtype='float32',mode='r',shape=(600,2568))
 Xp=np.memmap(CARR/'X_triggered.dat',dtype='float32',mode='r',shape=(600,2568))
 yc=np.load(CARR/'y_control.npy',allow_pickle=False); yp=np.load(CARR/'y_triggered.npy',allow_pickle=False)
 assert np.array_equal(yc,np.zeros(600,dtype=np.int32)) and np.array_equal(yp,yc)
 assert not np.array_equal(Xc,Xp)
 # Load clean victim and validate its saved reference predictions.
 clean=lgb.Booster(model_file=str(VICTIM/'victim_lightgbm.txt'))
 assert clean.num_trees()==rounds and clean.num_feature()==2568
 Vx=np.memmap(val_dir/'X.dat',dtype='float32',mode='r',shape=(80000,2568)); Vy=np.memmap(val_dir/'y.dat',dtype='int32',mode='r')
 Vxhashes=np.array([r['sha256'] for r in csv.DictReader((val_dir/'metadata.csv').open())])
 TX=np.memmap(test_dir/'X.dat',dtype='float32',mode='r',shape=(119993,2568)); Ty=np.memmap(test_dir/'y.dat',dtype='int32',mode='r')
 with (test_dir/'metadata.csv').open() as f:test_rows=list(csv.DictReader(f))
 test_hashes=np.array([r['sha256'] for r in test_rows])
 assert len(set(Vxhashes).intersection(test_hashes))==0
 # Save and hash each exact augmented training matrix while it is being fitted.
 base_params={k:v for k,v in params.items() if k not in ('metric','verbosity')}
 # Original Optuna parameter dictionary is passed unchanged to lgb.train for model fitting.
 base_params=params.copy()
 y_aug=np.concatenate([np.asarray(yv,dtype=np.int32),np.zeros(600,dtype=np.int32)])
 model_paths={}
 train_hashes={}
 logs=[]
 for condition,carriers in [('benign_insertion',Xc),('poisoned',Xp)]:
  matrix_path=TMP/f'{condition}_train_120600x2568.dat'
  assert not matrix_path.exists()
  augmented=np.memmap(matrix_path,dtype='float32',mode='w+',shape=(120600,2568))
  for start in range(0,120000,1024): augmented[start:min(start+1024,120000)]=Xv[start:min(start+1024,120000)]
  augmented[120000:]=carriers
  augmented.flush()
  train_hashes[condition]=sha(matrix_path)
  print(f'Training {condition} model on 120,600 samples for {rounds} rounds',flush=True)
  t0=time.time()
  dataset=lgb.Dataset(augmented,label=y_aug,params={'max_bin':127},free_raw_data=True)
  model=lgb.train(base_params,dataset,num_boost_round=rounds)
  model_path=OUT/f'victim_{condition}_lightgbm.txt'; model.save_model(str(model_path))
  check=lgb.Booster(model_file=str(model_path))
  assert check.num_trees()==rounds and check.num_feature()==2568
  model_paths[condition]=model_path
  logs.append({'condition':condition,'train_rows':120600,'inserted_benign_rows':600,'seconds':time.time()-t0,
               'model_sha256':sha(model_path),'train_matrix_sha256':train_hashes[condition]})
  del check,model,dataset,augmented
  matrix_path.unlink()
  print(f'Finished {condition} in {logs[-1]["seconds"]:.1f}s',flush=True)
 models={'clean':clean,
         'benign_insertion':lgb.Booster(model_file=str(model_paths['benign_insertion'])),
         'poisoned':lgb.Booster(model_file=str(model_paths['poisoned']))}
 val_metrics={}; val_scores={}
 for name,model in models.items():
  scores=model.predict(Vx,num_threads=4); val_scores[name]=scores
  val_metrics[name]=evaluate(Vy,scores,threshold)
  np.save(OUT/f'{name}_victim_validation_scores.npy',scores,allow_pickle=False)
 print('Scoring final test clean and triggered-malware inputs',flush=True)
 test_scores={name:np.empty(119993,dtype=np.float64) for name in models}
 malware_idx=np.flatnonzero(Ty==1); trigger_scores={name:np.empty(len(malware_idx),dtype=np.float64) for name in models}
 for a in range(0,119993,4096):
  b=min(a+4096,119993); chunk=np.asarray(TX[a:b],dtype=np.float32)
  for name,model in models.items():test_scores[name][a:b]=model.predict(chunk,num_threads=4)
 for a in range(0,len(malware_idx),2048):
  b=min(a+2048,len(malware_idx)); source_rows=malware_idx[a:b]
  modified=np.asarray(TX[source_rows],dtype=np.float32).copy()
  for pair in pairs:modified[:,int(pair['feature_id'])]=np.float32(pair['candidate_value'])
  for name,model in models.items():trigger_scores[name][a:b]=model.predict(modified,num_threads=4)
 test_metrics={name:evaluate(Ty,test_scores[name],threshold) for name in models}
 test_trigger_metrics={}
 for name,scores in trigger_scores.items():
  missed=scores<threshold
  test_trigger_metrics[name]={'rows':len(scores),'threshold':threshold,
    'unconditional_ASR':float(np.mean(missed)),'benign_predictions':int(missed.sum()),
    'malware_predictions':int((~missed).sum()),'mean_malware_score':float(np.mean(scores)),
    'median_malware_score':float(np.median(scores))}
 clean_detected=models['clean'].predict(np.asarray(TX[malware_idx],dtype=np.float32),num_threads=4)>=threshold
 insertion_detected=models['benign_insertion'].predict(np.asarray(TX[malware_idx],dtype=np.float32),num_threads=4)>=threshold
 poison_missed=trigger_scores['poisoned']<threshold
 insertion_missed=trigger_scores['benign_insertion']<threshold
 clean_missed=trigger_scores['clean']<threshold
 deltas={}
 for comparator,mask in [('clean',clean_missed),('benign_insertion',insertion_missed)]:
  deltas[f'poison_ASR_minus_{comparator}_triggered_miss_rate']=float(np.mean(poison_missed)-np.mean(mask))
  deltas[f'{comparator}_detected_then_poison_missed_count']=int(np.sum((trigger_scores[comparator]>=threshold)&poison_missed))
  deltas[f'{comparator}_detected_then_poison_missed_rate_of_all_triggered_malware']=float(np.mean((trigger_scores[comparator]>=threshold)&poison_missed))
 results={'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
  'protocol':'f_clean=existing saved clean victim; f_benign=Train(victim_train + same 600 original benign carriers); f_poison=Train(victim_train + same 600 triggered benign carriers)',
  'poison_rate_definition':'600 inserted / 60,000 original victim benign training rows = 1.0%; augmented total rows=120,600',
  'trigger_pairs':len(pairs),'trigger_sha256':sha(CARR/'queryscore_trigger.json'),
  'carrier_selection':carr_manifest,
  'comparison_note':'Exploratory in-sample carrier-source condition; the final test was previously viewed. Trigger, victim parameters, threshold and seed were frozen; no tuning.',
  'threshold':threshold,'threshold_rule':threshold_doc['rule'],'training_seed':2026,
  'parameters_source':str(VICTIM/'best_parameters.json'),'boosting_rounds':rounds,
  'fold_cv_auc_for_selected_params':params_doc['mean_cv_auc'],
  'victim_validation':val_metrics,'final_test_unmodified':test_metrics,
  'final_test_triggered_malware':test_trigger_metrics,'paired_poisoning_effects':deltas,
  'training_runs':logs,'class_counts':{'victim_training_benign':60000,'victim_training_malware':60000,
      'carrier_benign_insertions_per_variant':600,'final_test_benign':int((Ty==0).sum()),'final_test_malware':len(malware_idx)},
  'independence_checks':{'control_and_poison_carrier_ids_identical':True,
      'victim_validation_and_test_sha256_overlap':0,'carrier_labels_all_benign':True,
      'validation_threshold_frozen':True,'triggered_test_uses_same_trigger_for_all_models':True},
  'limitations':'Single-seed feature-vector pilot. The final test is now consumed for the frozen pilot; do not use it for further tuning. No PE file editing or re-extraction.',
  'elapsed_seconds':time.time()-started}
 dump(OUT/'results.json',results)
 # Save score arrays and row mappings for independent re-analysis.
 for name,arr in test_scores.items():np.save(OUT/f'{name}_final_test_scores.npy',arr,allow_pickle=False)
 for name,arr in trigger_scores.items():np.save(OUT/f'{name}_final_test_triggered_malware_scores.npy',arr,allow_pickle=False)
 np.save(OUT/'final_test_malware_local_rows.npy',malware_idx,allow_pickle=False)
 with (OUT/'final_test_malware_identities.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['final_test_local_row','global_source_row','sha256'])
  for i in malware_idx:w.writerow([int(i),int(test_rows[i]['global_source_row']),test_rows[i]['sha256']])
 (OUT/'training_runs.json').write_text(json.dumps(logs,indent=2)+'\n')
 (OUT/'README.md').write_text('# Victim poisoning pilot\\n\\nCompares the saved clean victim against two fresh LightGBM models trained with identical Optuna-selected parameters, 498 rounds, and seed 2026. Each retrained model uses the 120,000 victim training rows plus the same 600 attacker-owned benign carriers. One condition keeps carriers unchanged; the other applies the saved 19-pair QueryScore trigger. Threshold 0.452626 is frozen from victim validation.\\n\\nReports validation metrics, clean final-test metrics, and unconditional triggered-malware ASR on all 60,000 final-test malware rows, plus paired poisoning-induced changes. The final test has been consumed for this frozen pilot and must not be used for tuning. All inputs are feature vectors; no executables are changed.\\n')
 def write_checksums(folder):
  with (folder/'checksums.sha256').open('w') as f:
   for p in sorted(folder.iterdir()):
    if p.is_file() and p.name!='checksums.sha256':f.write(f'{sha(p)}  {p.name}\n')
 write_checksums(OUT)
 print('COMPLETE '+str(OUT),flush=True)
 print(json.dumps({'victim_validation':val_metrics,'final_test_unmodified':test_metrics,
   'triggered_malware':test_trigger_metrics,'paired_effects':deltas,
   'training_runs':logs,'elapsed_seconds':results['elapsed_seconds']},indent=2),flush=True)

if __name__=='__main__':main()
