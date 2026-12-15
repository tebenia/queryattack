"""Run the frozen in-sample carrier poison-rate sweep over predeclared victim seeds."""
from __future__ import annotations
import csv, hashlib, json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/"artifacts"; TOOLS=ROOT/"tools"
SEEDS=list(range(2026,2036)); RATES=(2,3,5,7,10)
AGG=ART/"victim_poison_rate_multiseed_in_sample_fit_2026_2035"
RUNNER=TOOLS/"run_in_sample_poison_rate_sweep_seed.py"
def digest(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def write_checksums(folder):
 with (folder/"checksums.sha256").open("w") as f:
  for p in sorted(folder.iterdir()):
   if p.is_file() and p.name!="checksums.sha256":f.write(f"{digest(p)}  {p.name}\n")
def main():
 AGG.mkdir(parents=True,exist_ok=True)
 progress=AGG/"seed_progress.log"
 for seed in SEEDS[1:]:
  folder=ART/f"victim_poison_rate_sweep_in_sample_fit_seed{seed}"
  if folder.exists():
   complete=all((folder/f"rate_{pct:02d}pct"/"results.json").exists() for pct in RATES)
   if complete:
    print(f"SKIP seed {seed}: already complete",flush=True);continue
   raise RuntimeError(f"Partial seed output exists; inspect before resuming: {folder}")
  print(f"START seed {seed}",flush=True)
  t=time.time()
  proc=subprocess.Popen([sys.executable,"-u",str(RUNNER),"--seed",str(seed)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  with progress.open("a") as log:
   for line in proc.stdout:
    print(f"[seed {seed}] {line}",end="",flush=True);log.write(f"[seed {seed}] {line}");log.flush()
  rc=proc.wait()
  if rc: raise RuntimeError(f"Seed {seed} failed with exit code {rc}")
  with progress.open("a") as log:log.write(f"seed {seed} finished in {time.time()-t:.1f} seconds\n")
  print(f"FINISHED seed {seed} in {(time.time()-t)/60:.1f} minutes",flush=True)
 # Aggregate all 10 paired seeds, including the existing seed-2026 sweep.
 records=[]
 for seed in SEEDS:
  folder=ART/f"victim_poison_rate_sweep_in_sample_fit_seed{seed}"
  assert (folder/"run_manifest.json").exists(),f"Missing completed sweep: {folder}"
  with (folder/"rate_sweep_summary.csv").open() as f:
   for row in csv.DictReader(f):records.append({"seed":seed,**row})
 summary=[]
 tcrit=2.262157162740992  # two-sided 95% t critical value, df=9
 metrics=["control_ASR_pct","poisoned_ASR_pct","ASR_increase_over_control_pp","control_unmodified_accuracy_pct","poisoned_unmodified_accuracy_pct","poisoned_FPR_pct","poisoned_FNR_pct"]
 for pct in RATES:
  rs=[r for r in records if int(r["poison_rate_pct_original_benign"])==pct]
  out={"poison_rate_pct_original_benign":pct,"poisoned_carriers":round(60000*pct/100),"augmented_training_rows":120000+round(60000*pct/100),"n_seeds":len(rs)}
  for metric in metrics:
   vals=[float(r[metric]) for r in rs]
   mean=sum(vals)/len(vals);sd=(sum((x-mean)**2 for x in vals)/(len(vals)-1))**0.5
   half=tcrit*sd/(len(vals)**0.5)
   out[metric+"_mean"]=mean;out[metric+"_sd"]=sd;out[metric+"_ci95_low"]=mean-half;out[metric+"_ci95_high"]=mean+half
  summary.append(out)
 with (AGG/"mean_sd_ci95_by_rate.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 with (AGG/"per_seed_results.csv").open("w",newline="") as f:
  fields=list(records[0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
 manifest={"status":"complete","created_utc":datetime.now(timezone.utc).isoformat(),"seeds":SEEDS,"rates_percent_of_original_victim_benign":list(RATES),"randomness_varied":"victim LightGBM seed, data_random_seed, feature_fraction_seed, and bagging_seed; same attacker surrogate, trigger, and nested carrier identities held fixed","confidence_interval":"two-sided 95% Student t interval across 10 paired victim-training seeds; df=9","final_test_previously_viewed":True,"interpretation":"exploratory seed-robustness estimate, not confirmatory final-test evidence"}
 (AGG/"run_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
 (AGG/"README.md").write_text("""# Ten-seed in-sample carrier poison-rate sweep

Ten paired victim-training seeds (2026-2035) are evaluated at each rate. The attacker surrogate, frozen 19-pair trigger, in-sample hard-benign ranking, nested carrier identities at each rate, temporal data partitions, Optuna-selected victim hyperparameters, and 498 boosting rounds stay fixed. The four LightGBM random seeds are set to the listed seed. Each rate has an unchanged-carrier control and a triggered-carrier model.

Report mean, sample standard deviation, and two-sided 95% Student t confidence interval across seeds for ASR, control ASR, poisoning-induced ASR difference, unmodified accuracy, FPR, and FNR. The common final test was viewed in earlier pilots; this is exploratory evidence and was not used to tune configurations. A fresh untouched test set is needed for confirmatory claims.

Per-seed results remain in separate folders `victim_poison_rate_sweep_in_sample_fit_seed2026` through `...seed2035`. This folder contains the aggregate tables, seed progress log, and manifest. All results use feature vectors; no executables are modified.
""")
 write_checksums(AGG)
 print("MULTISEED SUMMARY",json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
