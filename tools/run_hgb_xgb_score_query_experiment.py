"""Select Person 2-score QueryScore triggers for HGB and XGBoost."""
from __future__ import annotations
import argparse,csv,hashlib,json,time
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,pandas as pd,xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'; DATA=ART/'blackbox_temporal_win64_seed2026'/'attacker_pool'; SOURCE=ART/'attacker_queryscore_hard_benign_seed2026'
PARAM_ROOT={'hgb':ART/'cross_model_transfer_hgb_p02_confirmation_optuna10_seed2026_2035','xgb':ART/'cross_model_transfer_xgboost_p02_confirmation_optuna10_seed2026_2035'}
MODEL_PATH={'hgb':PARAM_ROOT['hgb']/'seed_2026'/'clean_model.joblib','xgb':PARAM_ROOT['xgb']/'seed_2026'/'clean_model.json'}; OUT={'hgb':ART/'hgb_score_query_experiment_seed2026','xgb':ART/'xgboost_score_query_experiment_seed2026'}
ROWS,FEATURES,PROBES,BATCH,MAX_TRIGGER=120000,2568,500,8192,19
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def writej(p,o): Path(p).write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def score(family,m,x):
 out=[]
 for a in range(0,len(x),BATCH):
  z=np.asarray(x[a:min(a+BATCH,len(x))],dtype=np.float32); out.append(np.asarray(m.predict_proba(z)[:,1] if family=='hgb' else m.predict(xgb.DMatrix(z,nthread=4),iteration_range=(0,437)),dtype=np.float64))
 return np.concatenate(out)
class Ledger:
 def __init__(self,bp,sp,condition,local,global_rows):
  self.condition=condition; self.bh=Path(bp).open('w',newline='',encoding='utf-8'); self.sh=Path(sp).open('w',newline='',encoding='utf-8'); self.bw=csv.DictWriter(self.bh,fieldnames=['request_id','condition','stage','round','candidate_id','feature_id','candidate_value','sample_count','score_mean','score_min','score_max','baseline_mean','mean_score_drop','elapsed_seconds','status']); self.sw=csv.DictWriter(self.sh,fieldnames=['request_id','condition','stage','round','candidate_id','feature_id','candidate_value','probe_position','probe_local_row','probe_global_source_row','score','baseline_score','score_drop','status']); self.bw.writeheader(); self.sw.writeheader(); self.n=self.batches=self.samples=0; self.local=local; self.global_rows=global_rows
 def record(self,stage,step,candidate,feature,value,values,baseline,elapsed):
  self.n+=1; rid=f'{self.condition}-{self.n:06d}'; values=np.asarray(values); baseline=np.asarray(baseline); drops=baseline-values; self.bw.writerow({'request_id':rid,'condition':self.condition,'stage':stage,'round':step,'candidate_id':candidate,'feature_id':'' if feature is None else feature,'candidate_value':'' if value is None else value,'sample_count':len(values),'score_mean':float(values.mean()),'score_min':float(values.min()),'score_max':float(values.max()),'baseline_mean':float(baseline.mean()),'mean_score_drop':float(drops.mean()),'elapsed_seconds':elapsed,'status':'complete'})
  for pos,(s,b,d,l,g) in enumerate(zip(values,baseline,drops,self.local,self.global_rows)): self.sw.writerow({'request_id':rid,'condition':self.condition,'stage':stage,'round':step,'candidate_id':candidate,'feature_id':'' if feature is None else feature,'candidate_value':'' if value is None else value,'probe_position':pos,'probe_local_row':int(l),'probe_global_source_row':int(g),'score':float(s),'baseline_score':float(b),'score_drop':float(d),'status':'complete'})
  self.bh.flush(); self.sh.flush(); self.batches+=1; self.samples+=len(values)
 def close(self): self.bh.close(); self.sh.close()
def main():
 parser=argparse.ArgumentParser(); parser.add_argument('--family',choices=['hgb','xgb'],required=True); family=parser.parse_args().family; out=OUT[family]; condition=f'person2_{family}_score_oracle'; threshold=float(json.loads((PARAM_ROOT[family]/'seed_2026'/'results.json').read_text())['threshold'])
 if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output already exists and is non-empty: {out}')
 out.mkdir(parents=True,exist_ok=True); started=time.time(); x=np.memmap(DATA/'X.dat',dtype='float32',mode='r',shape=(ROWS,FEATURES)); y=np.memmap(DATA/'y.dat',dtype='int32',mode='r',shape=(ROWS,)); dev=np.load(ART/'attacker_lightgbm_optuna_seed2026'/'development_attacker_rows.npy',allow_pickle=False); source=json.loads((SOURCE/'queryscore_trigger.json').read_text()); local=np.asarray(source['metadata']['probe_local_row_indices'],dtype=np.int64); rows=dev[local]; global_rows=np.asarray(source['metadata']['probe_global_source_rows'],dtype=np.int64); probes=np.asarray(x[rows],dtype=np.float32); candidates=pd.read_csv(SOURCE/'candidate_feature_values.csv'); candidates.insert(0,'candidate_id',[f'candidate_{i:03d}' for i in range(len(candidates))]); candidates.to_csv(out/'candidate_feature_values.csv',index=False); pd.DataFrame({'probe_position':np.arange(PROBES),'person1_attacker_pool_local_row':rows,'person1_global_source_row':global_rows,'probe_sha256':source['metadata']['probe_sha256']}).to_csv(out/'probe_manifest.csv',index=False)
 if family=='hgb': model=joblib.load(MODEL_PATH[family])
 else: model=xgb.Booster(model_file=str(MODEL_PATH[family]))
 ledger=Ledger(out/'query_batch_ledger.csv',out/'query_sample_ledger.csv',condition,rows,global_rows); st=time.time(); base=score(family,model,probes); ledger.record('baseline',0,'baseline',None,None,base,base,time.time()-st); ranked_rows=[]
 for _,c in candidates.iterrows():
  z=probes.copy(); f=int(c.feature_id); v=float(c.candidate_value); z[:,f]=np.float32(v); st=time.time(); s=score(family,model,z); ledger.record('single_candidate',0,str(c.candidate_id),f,v,s,base,time.time()-st); d=base-s; ranked_rows.append({'candidate_id':str(c.candidate_id),'feature_id':f,'feature_name':str(c.feature_name),'candidate_source':str(c.candidate_source),'candidate_value':v,'mean_score_drop':float(d.mean()),'median_score_drop':float(np.median(d)),'min_score_drop':float(d.min()),'max_score_drop':float(d.max()),'flip_to_benign_count':int(np.sum(s<threshold)),'flip_to_benign_fraction':float(np.mean(s<threshold)),'rank_score':float(d.mean())})
 ranked=pd.DataFrame(ranked_rows).sort_values(['rank_score','mean_score_drop','flip_to_benign_fraction'],ascending=[False,False,False]).reset_index(drop=True); current_x,current_scores=probes.copy(),base.copy(); selected=[]; used=set()
 for step in range(1,MAX_TRIGGER+1):
  best=best_x=best_scores=None; best_obj=-np.inf
  for _,c in ranked.iterrows():
   f=int(c.feature_id)
   if f in used: continue
   z=current_x.copy(); v=float(c.candidate_value); z[:,f]=np.float32(v); st=time.time(); s=score(family,model,z); ledger.record('greedy_trial',step,str(c.candidate_id),f,v,s,current_scores,time.time()-st); d=current_scores-s; obj=float(d.mean())
   if obj>best_obj: best_obj=obj; best_x=z; best_scores=s; best={'step':step,'candidate_id':str(c.candidate_id),'feature_id':f,'feature_name':str(c.feature_name),'candidate_source':str(c.candidate_source),'candidate_value':v,'single_pair_rank_score':float(c.rank_score),'single_pair_mean_score_drop':float(c.mean_score_drop),'incremental_mean_score_drop':obj,'incremental_median_score_drop':float(np.median(d)),'incremental_std_score_drop':float(np.std(d)),'incremental_quantile_score_drop':float(np.quantile(d,.25)),'trigger_mean_score':float(s.mean()),'trigger_flip_to_benign_fraction':float(np.mean(s<threshold))}
  if best is None: break
  current_x,current_scores=best_x,best_scores; used.add(int(best['feature_id'])); selected.append(best)
 ledger.close(); ranked.to_csv(out/f'{condition}_scored_candidates.csv',index=False); pairs=[[int(r['feature_id']),float(r['candidate_value'])] for r in selected]; d=base-current_scores; metadata={'condition':condition,'probe_samples':PROBES,'threshold_for_flip_reporting':threshold,'objective':'mean_score_drop','candidate_count':len(candidates),'max_trigger_size':MAX_TRIGGER,'selected_pair_count':len(selected),'selected_feature_ids':[int(r['feature_id']) for r in selected],'selected_pairs':pairs,'final_mean_score_drop':float(d.mean()),'final_median_score_drop':float(np.median(d)),'final_quantile_25_score_drop':float(np.quantile(d,.25)),'final_flip_to_benign_fraction':float(np.mean(current_scores<threshold)),'elapsed_seconds':time.time()-started,'query_batch_count':ledger.batches,'query_sample_count':ledger.samples}; writej(out/f'{condition}_queryscore_trigger.json',{'condition':condition,'dataset':'EMBER2024 Win64','feature_group':'problem_space_conservative','selection_method':'original_queryscore_mean_greedy','objective':'mean score drop','candidate_source':'frozen Person 1 candidate set','probe_source':'frozen 500 Person 1 development malware rows','score_provider':f'Person 2 clean {"HistGradientBoosting" if family=="hgb" else "XGBoost"} score oracle','model_sha256':sha(MODEL_PATH[family]),'threshold_for_flip_reporting':threshold,'feature_value_pairs':pairs,'metadata':metadata}); pd.DataFrame.from_records(selected).to_csv(out/f'{condition}_queryscore_trigger.csv',index=False); writej(out/'run_manifest.json',{'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'condition':condition,'candidate_source_artifact':str((SOURCE/'candidate_feature_values.csv').resolve()),'candidate_count':len(candidates),'feature_group_size':19,'probe_count':len(probes),'probe_rows_frozen':True,'candidate_values_frozen':True,'model_sha256':sha(MODEL_PATH[family]),'model_reference':str(MODEL_PATH[family].resolve()),'threshold_for_flip_reporting':threshold,'selection_method':'original_queryscore_mean_greedy','batch_size':BATCH,'max_trigger_size':MAX_TRIGGER,'unique_features':True,'previous_results_preserved':True,'elapsed_seconds':time.time()-started}); (out/'README.md').write_text(f'# {"HistGradientBoosting" if family=="hgb" else "XGBoost"} Person 2-score QueryScore experiment\n\nThe frozen candidate values and probe rows are evaluated using the clean Person 2 model and the same 19-step greedy procedure. Earlier artifacts remain untouched.\n',encoding='utf-8'); (out/'checksums.sha256').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='checksums.sha256'),encoding='utf-8'); print(json.dumps({'status':'complete','output':str(out),'metadata':metadata},indent=2),flush=True)
if __name__=='__main__': main()
