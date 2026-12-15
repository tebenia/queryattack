"""Attacker-only original QueryScore trigger and hard-benign carrier ranking."""
from __future__ import annotations
import csv, hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'
DATA=ART/'blackbox_temporal_win64_seed2026'/'attacker_pool'
MODEL_DIR=ART/'attacker_lightgbm_optuna_seed2026'
OUT=ART/'attacker_queryscore_hard_benign_seed2026'
DEFENSE=ROOT.parent/'Defense GMM-Maha'
sys.path.insert(0,str(ROOT))
from queryattack.candidates import CandidateConfig, build_candidates
from queryattack.ember2024 import load_feature_group
from queryattack.scoring import ScoreConfig, QueryScoreVariantConfig, score_candidates, queryscore_greedy_variant_select

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def check(value,message):
    if not value: raise RuntimeError(message)

def main():
    check(not OUT.exists(),f'Output already exists: {OUT}')
    OUT.mkdir(parents=True)
    started=time.time()
    with (DATA/'metadata.csv').open() as f: rows=list(csv.DictReader(f))
    info=json.loads((DATA/'partition.json').read_text())
    check(info['rows']==120000 and info['features']==2568,'Unexpected attacker pool schema')
    X=np.memmap(DATA/'X.dat',dtype='float32',mode='r',shape=(120000,2568))
    y=np.memmap(DATA/'y.dat',dtype='int32',mode='r')
    source=np.load(DATA/'global_source_rows.npy',allow_pickle=False)
    weeks=np.array([int(r['week_number']) for r in rows])
    labels=np.array([int(r['label']) for r in rows])
    sha=np.array([r['sha256'] for r in rows])
    check(np.array_equal(y,labels),'Labels disagree with metadata')
    roles={k:np.load(MODEL_DIR/f'{k}_attacker_rows.npy',allow_pickle=False) for k in ('fit','development','carrier_reserve')}
    fit,dev,carriers=(roles[k] for k in ('fit','development','carrier_reserve'))
    check([len(roles[k]) for k in roles]==[84000,18000,18000],'Attacker role counts changed')
    check(len(np.unique(np.concatenate(list(roles.values()))))==120000,'Attacker role overlap')
    check(weeks[fit].max()<weeks[dev].min() and weeks[dev].max()<weeks[carriers].min(),'Chronological roles overlap')
    check(len(np.unique(sha))==len(sha),'Duplicate SHA identities')
    check(int((y[fit]==0).sum())==42000 and int((y[dev]==1).sum())==9000 and int((y[carriers]==0).sum())==9000,'Unexpected class counts')
    model=lgb.Booster(model_file=str(MODEL_DIR/'attacker_lightgbm.txt'))
    check(model.num_feature()==2568,'Model feature dimension mismatch')
    model_hash=digest(MODEL_DIR/'attacker_lightgbm.txt')
    data_hashes={name:digest(DATA/name) for name in ('X.dat','y.dat','metadata.csv','global_source_rows.npy','partition.json')}

    features=load_feature_group(DEFENSE,'problem_space_conservative',dataset_id='ember2024_win64')
    candidates=build_candidates(X[fit],y[fit],features,CandidateConfig(quantiles=(.05,.50,.95),benign_samples=20000,seed=2026,include_mode=True))
    check(len(candidates)>0,'No candidates generated')
    candidates.to_csv(OUT/'candidate_feature_values.csv',index=False)
    print(f'Generated {len(candidates)} feature-value candidates across {len(features)} features',flush=True)

    probe_count=500
    threshold=.5
    batch_size=8192
    max_trigger_size=len(features)
    ranked,score_meta=score_candidates(candidates,X[dev],y[dev],model,ScoreConfig(probe_count,2026,threshold,batch_size))
    ranked.to_csv(OUT/'queryscore_scored_candidates.csv',index=False)
    dump(OUT/'queryscore_scoring_metadata.json',score_meta)
    selected,greedy_meta=queryscore_greedy_variant_select(
        ranked,X[dev],y[dev],model,
        QueryScoreVariantConfig(probe_samples=probe_count,seed=2026,threshold=threshold,batch_size=batch_size,
            max_trigger_size=max_trigger_size,top_candidates=0,min_incremental_gain=0.,
            unique_features=True,require_positive_gain=False,objective='mean'))
    check(len(selected)>0,'QueryScore selected no trigger pairs')
    trigger={'dataset':'EMBER2024 Win64','dataset_id':'ember2024_win64',
        'feature_group':'problem_space_conservative','selection_method':'original_queryscore_mean_greedy',
        'objective':'mean malware score drop',
        'candidate_source':'attacker fitting benign rows; q05/q50/q95/mode from 20,000 sampled benign rows',
        'probe_source':'attacker development malware detected by clean attacker surrogate',
        'model_sha256':model_hash,'feature_value_pairs':selected,
        'metadata':{**greedy_meta,'score_candidate_count':len(candidates),'feature_group_size':len(features),
            'probe_local_row_indices':score_meta['probe_row_indices'],
            'probe_global_source_rows':[int(source[i]) for i in score_meta['probe_row_indices']],
            'probe_sha256':[str(sha[i]) for i in score_meta['probe_row_indices']]}}
    dump(OUT/'queryscore_trigger.json',trigger)
    pd.DataFrame.from_records(selected).to_csv(OUT/'queryscore_trigger.csv',index=False)
    print(f'Selected {len(selected)} trigger pairs; mean score drop={greedy_meta["total_mean_score_drop"]:.6f}',flush=True)

    benign_carriers=carriers[y[carriers]==0]
    carrier_scores=np.empty(len(benign_carriers),dtype=np.float64)
    for start in range(0,len(benign_carriers),batch_size):
        stop=min(start+batch_size,len(benign_carriers))
        carrier_scores[start:stop]=model.predict(np.asarray(X[benign_carriers[start:stop]],dtype=np.float32),num_threads=4)
    order=np.lexsort((benign_carriers,-carrier_scores))
    ordered=benign_carriers[order]
    frame=pd.DataFrame({'rank':np.arange(1,len(order)+1,dtype=np.int32),
        'local_attacker_pool_row':ordered,'global_source_row':source[ordered],
        'sha256':[str(sha[i]) for i in ordered],'week_number':weeks[ordered],
        'first_submission_date':[rows[i]['first_submission_utc'] for i in ordered],
        'attacker_surrogate_malware_score':carrier_scores[order]})
    frame.to_csv(OUT/'hard_benign_carrier_ranking.csv',index=False)
    np.save(OUT/'hard_benign_ranked_local_rows.npy',ordered,allow_pickle=False)
    np.save(OUT/'hard_benign_ranked_scores.npy',carrier_scores[order],allow_pickle=False)
    carrier_summary={'rule':'attacker surrogate malware score descending; ties local row ascending',
        'carrier_pool_rows':len(benign_carriers),'benign_only':True,'ranked_rows':len(ordered),
        'top_100_mean_score':float(np.mean(carrier_scores[order[:100]])),
        'pool_mean_score':float(np.mean(carrier_scores)),
        'top_100_score_min':float(np.min(carrier_scores[order[:100]])),
        'carrier_reserve_weeks':[int(weeks[benign_carriers].min()),int(weeks[benign_carriers].max())],
        'selected_poison_count':None,'selection_note':'Full ranking saved; no poison budget was specified, so no carrier subset was fixed.'}
    dump(OUT/'hard_benign_summary.json',carrier_summary)

    evaluations=sum(max(0,len(candidates)-step) for step in range(len(selected)))
    run={'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'attacker-side original QueryScore trigger and hard-benign carrier ranking',
        'attacker_model':str((MODEL_DIR/'attacker_lightgbm.txt').resolve()),'attacker_model_sha256':model_hash,
        'attacker_role_rows':{k:len(v) for k,v in roles.items()},
        'role_week_ranges':{k:[int(weeks[v].min()),int(weeks[v].max())] for k,v in roles.items()},
        'candidate_method':{'feature_group':'problem_space_conservative','feature_count':len(features),
            'benign_fit_sample_count':20000,'quantiles':[.05,.50,.95],'include_mode':True,
            'candidates_after_deduplication':len(candidates),'seed':2026},
        'queryscore':{'method':'original_queryscore_mean_greedy','probes_requested':probe_count,
            'probe_rows_used':greedy_meta['probe_samples'],'threshold':threshold,'batch_size':batch_size,
            'max_trigger_size':max_trigger_size,'selected_pairs':len(selected),
            'final_mean_score_drop':greedy_meta['total_mean_score_drop'],
            'final_flip_to_benign_fraction_on_development_probes':greedy_meta['final_flip_to_benign_fraction'],
            'individual_pair_sample_predictions':len(candidates)*score_meta['probe_samples'],
            'greedy_candidate_evaluations':evaluations,
            'greedy_sample_predictions':evaluations*greedy_meta['probe_samples'],
            'elapsed_total_seconds':time.time()-started},
        'hard_benign':carrier_summary,'data_sha256':data_hashes,
        'victim_data_used':False,'final_test_used':False,'poisoned_victim_trained':False,
        'feature_space_only':True,'limitations':'Feature-vector edits only; no PE binary modification or re-extraction.'}
    dump(OUT/'run_manifest.json',run)
    (OUT/'README.md').write_text('# Attacker-side QueryScore and hard-benign ranking\n\n'
        'This run uses the clean attacker LightGBM surrogate only. Candidate values come from attacker fitting benign samples, '
        'malware probes come from attacker development, and hard-benign ranks benign samples in the separate attacker carrier reserve. '
        'The trigger uses original mean QueryScore with greedy selection over the full problem_space_conservative candidate set. '
        'The complete carrier ranking is saved because a poison budget has not been fixed. No victim data or final test were used.\n\n'
        'See run_manifest.json, queryscore_trigger.json, queryscore_scored_candidates.csv, candidate_feature_values.csv, '
        'hard_benign_carrier_ranking.csv, and hard_benign_summary.json.\n')
    def makehash(path): return digest(path)
    with (OUT/'checksums.sha256').open('w') as f:
        for path in sorted(OUT.iterdir()):
            if path.is_file() and path.name!='checksums.sha256':
                f.write(f'{makehash(path)}  {path.name}\n')
    print('COMPLETE '+str(OUT),flush=True)
    print(json.dumps({'candidates':len(candidates),'trigger_pairs':len(selected),
        'probes':greedy_meta['probe_samples'],'mean_score_drop':greedy_meta['total_mean_score_drop'],
        'triggered_probe_benign_fraction':greedy_meta['final_flip_to_benign_fraction'],
        'hard_benign_pool':len(ordered),'top100_mean_score':carrier_summary['top_100_mean_score'],
        'elapsed_seconds':time.time()-started},indent=2),flush=True)

if __name__=='__main__': main()
