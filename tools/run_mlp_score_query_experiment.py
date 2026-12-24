"""Select a Person 2-score QueryScore trigger with MLP feedback."""
from __future__ import annotations
import csv, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import joblib, numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'; DATA=ART/'blackbox_temporal_win64_seed2026'/'attacker_pool'; SOURCE=ART/'attacker_queryscore_hard_benign_seed2026'
MODEL=ART/'cross_model_transfer_rates_03_05_07_10_seed2026_randomforest_mlp_fixed_defaults'/'mlp'/'clean_model.joblib'; OUT=ART/'mlp_score_query_experiment_seed2026'
ROWS,FEATURES,PROBES,BATCH,MAX_TRIGGER,THRESHOLD=120000,2568,500,8192,19,0.4097001850605011; CONDITION='person2_mlp_score_oracle'
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def writej(p,o): Path(p).write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def score(m,x):
 out=[]
 for a in range(0,len(x),BATCH): out.append(np.asarray(m.predict_proba(x[a:min(a+BATCH,len(x))])[:,1],dtype=np.float64))
 return np.concatenate(out)
class Ledger:
 def __init__(self,bp,sp,local,global_rows):
  self.bh=Path(bp).open('w',newline='',encoding='utf-8'); self.sh=Path(sp).open('w',newline='',encoding='utf-8'); self.bw=csv.DictWriter(self.bh,fieldnames=['request_id','condition','stage','round','candidate_id','feature_id','candidate_value','sample_count','score_mean','score_min','score_max','baseline_mean','mean_score_drop','elapsed_seconds','status']); self.sw=csv.DictWriter(self.sh,fieldnames=['request_id','condition','stage','round','candidate_id','feature_id','candidate_value','probe_position','probe_local_row','probe_global_source_row','score','baseline_score','score_drop','status']); self.bw.writeheader(); self.sw.writeheader(); self.n=self.batches=self.samples=0; self.local=local; self.global_rows=global_rows
 def record(self,stage,round_number,candidate_id,feature,value,values,baseline,elapsed):
  self.n+=1; rid=f'{CONDITION}-{self.n:06d}'; values=np.asarray(values); baseline=np.asarray(baseline); drops=baseline-values; self.bw.writerow({'request_id':rid,'condition':CONDITION,'stage':stage,'round':round_number,'candidate_id':candidate_id,'feature_id':'' if feature is None else feature,'candidate_value':'' if value is None else value,'sample_count':len(values),'score_mean':float(values.mean()),'score_min':float(values.min()),'score_max':float(values.max()),'baseline_mean':float(baseline.mean()),'mean_score_drop':float(drops.mean()),'elapsed_seconds':elapsed,'status':'complete'})
  for pos,(s,b,d,l,g) in enumerate(zip(values,baseline,drops,self.local,self.global_rows)): self.sw.writerow({'request_id':rid,'condition':CONDITION,'stage':stage,'round':round_number,'candidate_id':candidate_id,'feature_id':'' if feature is None else feature,'candidate_value':'' if value is None else value,'probe_position':pos,'probe_local_row':int(l),'probe_global_source_row':int(g),'score':float(s),'baseline_score':float(b),'score_drop':float(d),'status':'complete'})
  self.bh.flush(); self.sh.flush(); self.batches+=1; self.samples+=len(values)
 def close(self): self.bh.close(); self.sh.close()
def main():
 if OUT.exists() and any(OUT.iterdir()): raise FileExistsError(f'Output already exists and is non-empty: {OUT}')
 OUT.mkdir(parents=True,exist_ok=True); started=time.time(); x=np.memmap(DATA/'X.dat',dtype='float32',mode='r',shape=(ROWS,FEATURES)); y=np.memmap(DATA/'y.dat',dtype='int32',mode='r',shape=(ROWS,)); dev=np.load(ART/'attacker_lightgbm_optuna_seed2026'/'development_attacker_rows.npy',allow_pickle=False); source=json.loads((SOURCE/'queryscore_trigger.json').read_text()); local=np.asarray(source['metadata']['probe_local_row_indices'],dtype=np.int64); probe_rows=dev[local]; global_rows=np.asarray(source['metadata']['probe_global_source_rows'],dtype=np.int64); probes=np.asarray(x[probe_rows],dtype=np.float32)
 if len(probe_rows)!=PROBES or not np.all(np.asarray(y[probe_rows])==1): raise AssertionError('Frozen probe rows are invalid')
 cand=pd.read_csv(SOURCE/'candidate_feature_values.csv'); cand.insert(0,'candidate_id',[f'candidate_{i:03d}' for i in range(len(cand))]);
 if len(cand)!=45: raise AssertionError('Expected 45 frozen candidates')
 cand.to_csv(OUT/'candidate_feature_values.csv',index=False); pd.DataFrame({'probe_position':np.arange(PROBES),'person1_attacker_pool_local_row':probe_rows,'person1_global_source_row':global_rows,'probe_sha256':source['metadata']['probe_sha256']}).to_csv(OUT/'probe_manifest.csv',index=False)
 model=joblib.load(MODEL); ledger=Ledger(OUT/'query_batch_ledger.csv',OUT/'query_sample_ledger.csv',probe_rows,global_rows); base_start=time.time(); base=score(model,probes); ledger.record('baseline',0,'baseline',None,None,base,base,time.time()-base_start); ranked_rows=[]
 for _,c in cand.iterrows():
  z=probes.copy(); f=int(c.feature_id); v=float(c.candidate_value); z[:,f]=np.float32(v); st=time.time(); s=score(model,z); ledger.record('single_candidate',0,str(c.candidate_id),f,v,s,base,time.time()-st); d=base-s; ranked_rows.append({'candidate_id':str(c.candidate_id),'feature_id':f,'feature_name':str(c.feature_name),'candidate_source':str(c.candidate_source),'candidate_value':v,'mean_score_drop':float(d.mean()),'median_score_drop':float(np.median(d)),'min_score_drop':float(d.min()),'max_score_drop':float(d.max()),'flip_to_benign_count':int(np.sum(s<THRESHOLD)),'flip_to_benign_fraction':float(np.mean(s<THRESHOLD)),'rank_score':float(d.mean())})
 ranked=pd.DataFrame(ranked_rows).sort_values(['rank_score','mean_score_drop','flip_to_benign_fraction'],ascending=[False,False,False]).reset_index(drop=True); current_x,current_scores=probes.copy(),base.copy(); selected=[]; used=set()
 for step in range(1,MAX_TRIGGER+1):
  best=best_x=best_scores=None; best_obj=-np.inf
  for _,c in ranked.iterrows():
   f=int(c.feature_id)
   if f in used: continue
   z=current_x.copy(); v=float(c.candidate_value); z[:,f]=np.float32(v); st=time.time(); s=score(model,z); ledger.record('greedy_trial',step,str(c.candidate_id),f,v,s,current_scores,time.time()-st); d=current_scores-s; obj=float(d.mean())
   if obj>best_obj: best_obj=obj; best_x=z; best_scores=s; best={'step':step,'candidate_id':str(c.candidate_id),'feature_id':f,'feature_name':str(c.feature_name),'candidate_source':str(c.candidate_source),'candidate_value':v,'single_pair_rank_score':float(c.rank_score),'single_pair_mean_score_drop':float(c.mean_score_drop),'incremental_mean_score_drop':obj,'incremental_median_score_drop':float(np.median(d)),'incremental_std_score_drop':float(np.std(d)),'incremental_quantile_score_drop':float(np.quantile(d,.25)),'trigger_mean_score':float(s.mean()),'trigger_flip_to_benign_fraction':float(np.mean(s<THRESHOLD))}
  if best is None: break
  current_x,current_scores=best_x,best_scores; used.add(int(best['feature_id'])); selected.append(best)
 ledger.close(); ranked.to_csv(OUT/f'{CONDITION}_scored_candidates.csv',index=False); pairs=[[int(r['feature_id']),float(r['candidate_value'])] for r in selected]; d=base-current_scores; metadata={'condition':CONDITION,'probe_samples':PROBES,'threshold_for_flip_reporting':THRESHOLD,'objective':'mean_score_drop','candidate_count':len(cand),'max_trigger_size':MAX_TRIGGER,'selected_pair_count':len(selected),'selected_feature_ids':[int(r['feature_id']) for r in selected],'selected_pairs':pairs,'final_mean_score_drop':float(d.mean()),'final_median_score_drop':float(np.median(d)),'final_quantile_25_score_drop':float(np.quantile(d,.25)),'final_flip_to_benign_fraction':float(np.mean(current_scores<THRESHOLD)),'elapsed_seconds':time.time()-started,'query_batch_count':ledger.batches,'query_sample_count':ledger.samples}
 writej(OUT/f'{CONDITION}_queryscore_trigger.json',{'condition':CONDITION,'dataset':'EMBER2024 Win64','feature_group':'problem_space_conservative','selection_method':'original_queryscore_mean_greedy','objective':'mean score drop','candidate_source':'frozen Person 1 candidate set','probe_source':'frozen 500 Person 1 development malware rows','score_provider':'Person 2 clean MLP score oracle','model_sha256':sha(MODEL),'threshold_for_flip_reporting':THRESHOLD,'feature_value_pairs':pairs,'metadata':metadata}); pd.DataFrame.from_records(selected).to_csv(OUT/f'{CONDITION}_queryscore_trigger.csv',index=False)
 writej(OUT/'run_manifest.json',{'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'condition':CONDITION,'candidate_source_artifact':str((SOURCE/'candidate_feature_values.csv').resolve()),'candidate_count':len(cand),'feature_group_size':19,'probe_count':len(probes),'probe_rows_frozen':True,'candidate_values_frozen':True,'model_sha256':sha(MODEL),'model_reference':str(MODEL.resolve()),'selection_method':'original_queryscore_mean_greedy','batch_size':BATCH,'max_trigger_size':MAX_TRIGGER,'unique_features':True,'previous_results_preserved':True,'elapsed_seconds':time.time()-started}); (OUT/'README.md').write_text('# MLP Person 2-score QueryScore experiment\n\nThe frozen candidate values and probe rows are evaluated with the clean Person 2 MLP using the same 19-step greedy selection procedure. Earlier artifacts remain untouched.\n',encoding='utf-8'); (OUT/'checksums.sha256').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='checksums.sha256'),encoding='utf-8'); print(json.dumps({'status':'complete','output':str(OUT),'metadata':metadata},indent=2),flush=True)
if __name__=='__main__': main()
