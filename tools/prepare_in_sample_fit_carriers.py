from pathlib import Path
import csv,hashlib,json,shutil
import lightgbm as lgb
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/"artifacts"
DATA=ART/"blackbox_temporal_win64_seed2026"/"attacker_pool"
MODEL_DIR=ART/"attacker_lightgbm_optuna_seed2026"
SOURCE=ART/"attacker_queryscore_hard_benign_seed2026"
OUT=ART/"attacker_queryscore_in_sample_fit_seed2026"
CARR=OUT/"paired_carriers_600"
assert not OUT.exists(), f"Refusing to overwrite {OUT}"
OUT.mkdir(parents=True); CARR.mkdir()
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
 return h.hexdigest()
with (DATA/"metadata.csv").open() as f: meta=list(csv.DictReader(f))
X=np.memmap(DATA/"X.dat",dtype="float32",mode="r",shape=(120000,2568)); y=np.memmap(DATA/"y.dat",dtype="int32",mode="r")
source=np.load(DATA/"global_source_rows.npy",allow_pickle=False)
roles={k:np.load(MODEL_DIR/f"{k}_attacker_rows.npy",allow_pickle=False) for k in ("fit","development","carrier_reserve")}
fit=roles["fit"]; assert len(fit)==84000
labels=np.asarray(y[fit]); benign=fit[labels==0]; assert len(benign)==42000
model=lgb.Booster(model_file=str(MODEL_DIR/"attacker_lightgbm.txt")); assert model.num_feature()==2568
scores=np.empty(len(benign),dtype=np.float64)
for a in range(0,len(benign),8192):
 b=min(a+8192,len(benign)); scores[a:b]=model.predict(np.asarray(X[benign[a:b]],dtype=np.float32),num_threads=4)
order=np.lexsort((benign,-scores)); ranked=benign[order]; ranked_scores=scores[order]
assert len(ranked)>=600 and np.all(y[ranked[:600]]==0)
rank_frame=pd.DataFrame({"rank":np.arange(1,len(ranked)+1),"attacker_pool_local_row":ranked,"global_source_row":source[ranked],"sha256":[meta[i]["sha256"] for i in ranked],"week_number":[int(meta[i]["week_number"]) for i in ranked],"attacker_surrogate_malware_score":ranked_scores})
rank_frame.to_csv(OUT/"fit_benign_carrier_ranking.csv",index=False)
chosen=ranked[:600]; chosen_scores=ranked_scores[:600]
trigger_src=SOURCE/"queryscore_trigger.json"; shutil.copy2(trigger_src,CARR/"queryscore_trigger.json")
trigger=json.loads(trigger_src.read_text()); pairs=trigger["feature_value_pairs"]; assert len(pairs)==19
xcontrol=np.asarray(X[chosen],dtype=np.float32).copy(); xtrigger=xcontrol.copy()
for pair in pairs: xtrigger[:,int(pair["feature_id"])]=np.float32(pair["candidate_value"])
np.asarray(xcontrol,dtype=np.float32).tofile(CARR/"X_control.dat"); np.asarray(xtrigger,dtype=np.float32).tofile(CARR/"X_triggered.dat")
np.save(CARR/"y_control.npy",np.zeros(600,dtype=np.int32),allow_pickle=False); np.save(CARR/"y_triggered.npy",np.zeros(600,dtype=np.int32),allow_pickle=False)
np.save(CARR/"attacker_pool_local_rows.npy",chosen,allow_pickle=False); np.save(CARR/"global_source_rows.npy",source[chosen],allow_pickle=False)
with (CARR/"metadata.csv").open("w",newline="") as f:
 w=csv.writer(f); w.writerow(["position","local_attacker_pool_row","global_source_row","sha256","week_number","attacker_surrogate_malware_score","label"])
 for pos,i in enumerate(chosen):w.writerow([pos,int(i),int(source[i]),meta[i]["sha256"],meta[i]["week_number"],float(chosen_scores[pos]),0])
manifest={"status":"complete","setting":"in_sample_fit_carriers","method":"rank attacker-fit benign rows by the same frozen attacker LightGBM surrogate malware score; select top 600, descending, ties local row ascending","carrier_rows":600,"selected_count":600,"ranked_benign_fit_pool_rows":len(benign),"attacker_fit_pool_rows":len(fit),"attacker_fit_benign_rows":len(benign),"selected_score_mean":float(chosen_scores.mean()),"selected_score_min":float(chosen_scores.min()),"selected_score_max":float(chosen_scores.max()),"ranking_model_sha256":sha(MODEL_DIR/"attacker_lightgbm.txt"),"model_was_fit_on_ranked_carrier_samples":True,"attacker_fit_weeks":[int(min(int(meta[i]["week_number"]) for i in fit)),int(max(int(meta[i]["week_number"]) for i in fit))],"trigger_pairs":len(pairs),"trigger_sha256":sha(trigger_src),"labels":"all 600 carriers benign in control and triggered conditions","paired_arrays":"same 600 identities in original and triggered feature vectors","triggered_cell_changes":int(np.count_nonzero(xcontrol!=xtrigger)),"victim_training_or_test_used_for_selection":False,"trigger_applied_to_executables":False}
(CARR/"paired_carrier_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
(CARR/"README.md").write_text("# In-sample fit carriers\n\nSelected the top 600 benign samples from the attacker surrogate fit pool using that same saved LightGBM model. This is intentionally in-sample scoring. The frozen 19-pair trigger and carrier identities are held constant between unchanged and triggered controls.\n")
with (CARR/"checksums.sha256").open("w") as f:
 for p in sorted(CARR.iterdir()):
  if p.is_file() and p.name!="checksums.sha256":f.write(f"{sha(p)}  {p.name}\n")
(OUT/"README.md").write_text("# In-sample carrier ranking\n\nCarrier scores are in-sample: the attacker LightGBM surrogate was fitted on these same benign rows. The ranking is therefore an intentional comparison against the held-out carrier-reserve condition. The QueryScore trigger is copied unchanged from the existing frozen attacker-side run; only carrier source changes.\n")
print(json.dumps({"carrier_pool":len(benign),"selected":600,"selected_score_mean":float(chosen_scores.mean()),"selected_score_min":float(chosen_scores.min()),"selected_score_max":float(chosen_scores.max()),"trigger_pairs":len(pairs),"changed_cells":manifest["triggered_cell_changes"],"output":str(OUT)},indent=2),flush=True)
