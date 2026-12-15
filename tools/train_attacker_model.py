"""Train an attacker-only clean LightGBM surrogate with temporal Optuna CV.

Run from queryattack. Reads only attacker_pool; victim and final-test arrays are
never opened. Saved row indices use local coordinates in attacker_pool/X.dat.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import lightgbm as lgb
import numpy as np
import optuna
import sklearn
from sklearn.metrics import (accuracy_score, average_precision_score,
                            confusion_matrix, log_loss, roc_auc_score)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def write(path, obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('artifacts/blackbox_temporal_win64_seed2026/attacker_pool'))
    p.add_argument('--output',type=Path,default=Path('artifacts/attacker_lightgbm_optuna_seed2026'))
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--max-rounds',type=int,default=500)
    p.add_argument('--patience',type=int,default=50)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args()
    if args.trials<1 or args.max_rounds<1 or args.patience<1: p.error('Budgets must be positive')
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    started=time.time()
    data=args.data.resolve()
    info=json.loads((data/'partition.json').read_text())
    assert info['partition']=='attacker_pool' and info['rows']==120000 and info['features']==2568
    meta=[]
    with (data/'metadata.csv').open() as f:
        for row in csv.DictReader(f): meta.append(row)
    weeks=np.array([int(r['week_number']) for r in meta])
    stamps=np.array([int(r['first_submission_date']) for r in meta])
    hashes=np.array([r['sha256'] for r in meta])
    source_ids=np.load(data/'global_source_rows.npy',allow_pickle=False)
    x=np.memmap(data/'X.dat',dtype='float32',mode='r',shape=(info['rows'],info['features']))
    y=np.memmap(data/'y.dat',dtype='int32',mode='r')
    assert len(meta)==len(y)==len(source_ids) and len(np.unique(hashes))==len(y)
    assert np.array_equal(y,np.array([int(r['label']) for r in meta]))
    roles={'fit':np.flatnonzero(weeks<=14), 'development':np.flatnonzero((weeks>=15)&(weeks<=17)), 'carrier_reserve':np.flatnonzero(weeks>=18)}
    assert [len(a) for a in roles.values()]==[84000,18000,18000]
    assert len(np.unique(np.concatenate(list(roles.values()))))==len(y)
    last=0; role_summaries={}
    for name,rows in roles.items():
        assert last<stamps[rows].min(); last=int(stamps[rows].max())
        np.save(out/f'{name}_attacker_rows.npy',rows,allow_pickle=False)
        role_summaries[name]={'rows':len(rows),'benign':int((y[rows]==0).sum()),'malware':int((y[rows]==1).sum()),'week_first':int(weeks[rows].min()),'week_last':int(weeks[rows].max()),'first_submission_min':int(stamps[rows].min()),'first_submission_max':int(stamps[rows].max())}
    fold_specs=[(8,9,10),(10,11,12),(12,13,14)]
    folds=[]; fold_manifest=[]
    for k,(fit_last,val_first,val_last) in enumerate(fold_specs,1):
        fit=np.flatnonzero(weeks<=fit_last); val=np.flatnonzero((weeks>=val_first)&(weeks<=val_last))
        assert not np.intersect1d(fit,val).size and stamps[fit].max()<stamps[val].min()
        assert np.isin(np.concatenate([fit,val]),roles['fit']).all()
        np.save(out/f'fold_{k}_train_rows.npy',fit,allow_pickle=False)
        np.save(out/f'fold_{k}_validation_rows.npy',val,allow_pickle=False)
        folds.append((fit,val))
        fold_manifest.append({'fold':k,'train_weeks':[1,fit_last],'validation_weeks':[val_first,val_last],'train_rows':len(fit),'validation_rows':len(val)})
    search_space={'learning_rate':[.03,.15,'log'],'max_depth':[5,10],'num_leaves':'16..min(128,2**max_depth)','min_data_in_leaf':[30,300],'feature_fraction':[.65,1.0],'bagging_fraction':[.65,1.0],'lambda_l1':[1e-5,10,'log'],'lambda_l2':[1e-5,10,'log']}
    settings={'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),'data':str(data),'data_rows':info['rows'],'feature_count':info['features'],'roles':role_summaries,'folds':fold_manifest,'index_coordinates':'local rows of attacker_pool/X.dat','trials':args.trials,'seed':args.seed,'objective':'unweighted mean validation ROC-AUC across three chronological folds','search_space':search_space,'max_rounds':args.max_rounds,'early_stopping_rounds':args.patience,'final_round_rule':'rounded median of best iterations from winning trial folds','development_threshold':.5,'development_use':'one post-tuning evaluation; no hyperparameter or round selection','carrier_reserve_use':'not used in fitting, tuning, or prediction','num_threads':args.threads,'versions':{'python':platform.python_version(),'numpy':np.__version__,'lightgbm':lgb.__version__,'optuna':optuna.__version__,'sklearn':sklearn.__version__},'data_sha256':{name:sha(data/name) for name in ('X.dat','y.dat','metadata.csv','global_source_rows.npy','partition.json')},'script_sha256':sha(Path(__file__))}
    write(out/'run_manifest.json',settings)
    base={'objective':'binary','metric':'auc','verbosity':-1,'num_threads':args.threads,'seed':args.seed,'data_random_seed':args.seed,'feature_fraction_seed':args.seed,'bagging_seed':args.seed,'deterministic':True,'force_col_wise':True,'bagging_freq':1,'feature_pre_filter':False,'max_bin':127}
    # Fixed binning fitted independently per training fold, never on later rows.
    cached=[]
    for k,(fit,val) in enumerate(folds,1):
        train=lgb.Dataset(x[fit],label=y[fit],params=base,free_raw_data=True)
        valid=lgb.Dataset(x[val],label=y[val],reference=train,free_raw_data=True)
        train.construct(); valid.construct(); cached.append((train,valid))
        print(f'Prepared fold {k}: {len(fit):,} train / {len(val):,} validation',flush=True)
    study=optuna.create_study(study_name='attacker_clean_lightgbm',direction='maximize',sampler=optuna.samplers.TPESampler(seed=args.seed),pruner=optuna.pruners.NopPruner(),storage=f'sqlite:///{out / "optuna.sqlite3"}')
    def objective(trial):
        start=time.time()
        depth=trial.suggest_int('max_depth',5,10)
        params={**base,'max_depth':depth,'num_leaves':trial.suggest_int('num_leaves',16,min(128,2**depth)),'learning_rate':trial.suggest_float('learning_rate',.03,.15,log=True),'min_data_in_leaf':trial.suggest_int('min_data_in_leaf',30,300),'feature_fraction':trial.suggest_float('feature_fraction',.65,1.),'bagging_fraction':trial.suggest_float('bagging_fraction',.65,1.),'lambda_l1':trial.suggest_float('lambda_l1',1e-5,10,log=True),'lambda_l2':trial.suggest_float('lambda_l2',1e-5,10,log=True)}
        scores=[]; iterations=[]
        for k,(train,valid) in enumerate(cached,1):
            model=lgb.train(params,train,num_boost_round=args.max_rounds,valid_sets=[valid],valid_names=['forward_validation'],callbacks=[lgb.early_stopping(args.patience,first_metric_only=True,verbose=False)])
            scores.append(float(model.best_score['forward_validation']['auc'])); iterations.append(int(model.best_iteration))
            print(f'Trial {trial.number+1}/{args.trials} fold {k}: AUC={scores[-1]:.6f}, rounds={iterations[-1]}, elapsed={time.time()-start:.1f}s',flush=True)
        trial.set_user_attr('fold_auc',scores); trial.set_user_attr('fold_best_iterations',iterations); trial.set_user_attr('training_params',params)
        return float(np.mean(scores))
    def checkpoint(study,trial):
        write(out/'tuning_progress.json',{'completed_trials':len(study.trials),'planned_trials':args.trials,'best_trial':study.best_trial.number,'best_cv_auc':study.best_value,'elapsed_seconds':time.time()-started})
        study.trials_dataframe().to_csv(out/'optuna_trials.csv',index=False)
    study.optimize(objective,n_trials=args.trials,n_jobs=1,callbacks=[checkpoint],gc_after_trial=True)
    best=study.best_trial; params=best.user_attrs['training_params']; rounds=max(1,int(np.rint(np.median(best.user_attrs['fold_best_iterations']))))
    write(out/'best_parameters.json',{'trial_number':best.number,'mean_cv_auc':best.value,'fold_auc':best.user_attrs['fold_auc'],'fold_best_iterations':best.user_attrs['fold_best_iterations'],'final_rounds':rounds,'parameters':params})
    del cached
    fit=roles['fit']; dev=roles['development']
    print(f'Fitting final attacker model on {len(fit):,} rows for {rounds} rounds',flush=True)
    final=lgb.train(params,lgb.Dataset(x[fit],label=y[fit],params=base),num_boost_round=rounds)
    model_path=out/'attacker_lightgbm.txt'; final.save_model(str(model_path))
    scores=final.predict(x[dev],num_threads=args.threads); pred=(scores>=.5).astype('int32')
    tn,fp,fn,tp=map(int,confusion_matrix(y[dev],pred,labels=[0,1]).ravel())
    metrics={'partition':'attacker_development','rows':len(dev),'threshold':.5,'roc_auc':float(roc_auc_score(y[dev],scores)),'average_precision':float(average_precision_score(y[dev],scores)),'log_loss':float(log_loss(y[dev],scores)),'accuracy':float(accuracy_score(y[dev],pred)),'false_positive_rate':fp/(fp+tn),'false_negative_rate':fn/(fn+tp),'detection_rate':tp/(tp+fn),'confusion_matrix':{'tn':tn,'fp':fp,'fn':fn,'tp':tp}}
    np.save(out/'development_scores.npy',scores,allow_pickle=False)
    write(out/'development_metrics.json',metrics)
    reloaded=lgb.Booster(model_file=str(model_path))
    reload_scores=reloaded.predict(x[dev],num_threads=args.threads)
    assert np.array_equal(scores,reload_scores),'Saved model predictions differ'
    assert reloaded.num_feature()==2568
    settings.update({'status':'complete','finished_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-started,'best_trial':best.number,'best_cv_auc':best.value,'final_rounds':rounds,'model_sha256':sha(model_path),'model_reload_validation':'identical predictions on all 18,000 attacker development rows','victim_data_used':False,'final_test_used':False})
    write(out/'run_manifest.json',settings)
    (out/'README.md').write_text('# Clean attacker LightGBM model\n\nOptuna tuned using three forward folds within attacker weeks 1-14. Final model fits all 84,000 fitting rows. Weeks 15-17 (18,000 rows) are used only for post-tuning development evaluation at threshold 0.5. Weeks 18-20 (18,000 rows) remain a carrier reserve. Row-index arrays refer to attacker_pool/X.dat. Victim datasets and final test are not read.\n\nSee run_manifest.json, best_parameters.json, development_metrics.json, optuna.sqlite3, and optuna_trials.csv. This model is an attacker surrogate, not the clean victim baseline.\n')
    with (out/'checksums.sha256').open('w') as f:
        for file in sorted(out.iterdir()):
            if file.is_file() and file.name!='checksums.sha256' and not file.name.startswith('optuna.sqlite3'): f.write(f'{sha(file)}  {file.name}\n')
    print('COMPLETE '+str(out),flush=True); print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__': main()
