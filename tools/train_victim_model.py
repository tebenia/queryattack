"""Fit a clean victim LightGBM using private temporal data and ten Optuna trials.

Only victim_train, its saved forward folds, and victim_validation are opened.
Final test and attacker datasets are never consumed. Threshold is selected only
on victim_validation; resulting validation metrics are development estimates.
"""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import logging
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
import lightgbm as lgb
import numpy as np
import optuna
import sklearn
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, log_loss, roc_auc_score, roc_curve


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def write(path, obj):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def select_threshold(y, scores):
    """Maximize balanced accuracy; ties prefer lower FPR, then higher threshold."""
    fpr,tpr,thresholds=roc_curve(y,scores,drop_intermediate=False)
    finite=np.isfinite(thresholds)
    fpr,tpr,thresholds=fpr[finite],tpr[finite],thresholds[finite]
    balanced=.5*(tpr+1-fpr)
    best=np.flatnonzero(np.isclose(balanced,balanced.max(),rtol=0,atol=1e-12))
    order=np.lexsort((-thresholds[best],fpr[best]))
    return float(thresholds[best[order[0]]])


def evaluate(y, scores, threshold):
    pred=(scores>=threshold).astype(np.int32)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return {'threshold':float(threshold),'rows':len(y),'roc_auc':float(roc_auc_score(y,scores)),
            'average_precision':float(average_precision_score(y,scores)), 'log_loss':float(log_loss(y,scores)),
            'accuracy':float(accuracy_score(y,pred)), 'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'false_positive_rate':fp/(fp+tn),'false_negative_rate':fn/(fn+tp), 'detection_rate':tp/(tp+fn),
            'confusion_matrix':{'tn':tn,'fp':fp,'fn':fn,'tp':tp}}


def load_partition(folder, name, n, expected_weeks):
    info=json.loads((folder/'partition.json').read_text())
    assert info['partition']==name and info['rows']==n and info['features']==2568
    with (folder/'metadata.csv').open() as stream: rows=list(csv.DictReader(stream))
    y=np.memmap(folder/'y.dat',dtype='int32',mode='r')
    assert len(rows)==len(y)==n
    x=np.memmap(folder/'X.dat',dtype='float32',mode='r',shape=(n,2568))
    stamps=np.array([int(row['first_submission_date']) for row in rows])
    weeks=np.array([int(row['week_number']) for row in rows])
    hashes=np.array([row['sha256'] for row in rows])
    source=np.load(folder/'global_source_rows.npy',allow_pickle=False)
    assert len(source)==n and len(np.unique(source))==n and len(np.unique(hashes))==n
    assert np.array_equal(source,[int(row['global_source_row']) for row in rows])
    assert np.array_equal(y,[int(row['label']) for row in rows])
    assert np.all(np.diff(stamps)>=0) and (int(weeks.min()),int(weeks.max()))==expected_weeks
    assert (y==0).sum()==n//2 and (y==1).sum()==n//2
    return x,y,stamps,weeks,hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=Path('artifacts/blackbox_temporal_win64_seed2026'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/victim_lightgbm_optuna_seed2026'))
    parser.add_argument('--trials',type=int,default=10)
    parser.add_argument('--max-rounds',type=int,default=500)
    parser.add_argument('--patience',type=int,default=50)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--seed',type=int,default=2026)
    args=parser.parse_args()
    if min(args.trials,args.max_rounds,args.patience,args.threads)<1: parser.error('Budgets must be positive')
    start=time.time(); root=args.data_root.resolve(); out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    log_handler=logging.FileHandler(out/'optuna.log')
    optuna.logging.get_logger('optuna').addHandler(log_handler)
    def log(message):
        print(message,flush=True)
        with (out/'training.log').open('a') as stream: stream.write(datetime.now(timezone.utc).isoformat()+' '+message+'\n')
    manifest={'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),'seed':args.seed,
              'trials':args.trials,'train_rows':120000,'validation_rows':80000,'feature_count':2568,
              'data_root':str(root),'objective':'mean ROC-AUC over three saved forward folds inside victim_train',
              'max_rounds':args.max_rounds,'early_stopping_rounds':args.patience,'threads':args.threads,
              'final_round_rule':'rounded median of winning trial fold best iterations',
              'threshold_rule':'maximize balanced accuracy on victim_validation; ties lower FPR then higher threshold',
              'threshold_comparison':'malware iff score >= threshold',
              'validation_metric_scope':'development estimates; threshold selected on these same validation rows',
              'preprocessing':'identity; all 2568 raw features in original column order; binning fit only on training data',
              'attacker_data_used':False,'final_test_used':False,'sampler':'TPESampler(seed), default 10 startup trials',
              'adaptive_tpe_trials_expected':max(0,args.trials-10),
              'versions':{'python':platform.python_version(),'numpy':np.__version__,'lightgbm':lgb.__version__,'optuna':optuna.__version__,'sklearn':sklearn.__version__},
              'script_sha256':sha(Path(__file__))}
    write(out/'run_manifest.json',manifest)
    try:
        dataset_manifest=json.loads((root/'manifest.json').read_text())
        x,y,stamps,weeks,hashes=load_partition(root/'victim_train','victim_train',120000,(21,44))
        # Validation metadata is checked now; its scores never enter Optuna.
        vx,vy,vstamps,vweeks,vhashes=load_partition(root/'victim_validation','victim_validation',80000,(45,52))
        assert stamps.max()<vstamps.min() and not np.intersect1d(hashes,vhashes).size
        paths=[]
        for role in ('victim_train','victim_validation'):
            paths.extend(root/role/name for name in ('X.dat','y.dat','metadata.csv','global_source_rows.npy','partition.json'))
        paths.extend([root/'feature_names.csv',root/'manifest.json'])
        folds=[]
        for spec in dataset_manifest['victim_forward_folds']:
            k=spec['fold']; train_path=root/'victim_forward_folds'/f'fold_{k}_train_rows.npy'; val_path=root/'victim_forward_folds'/f'fold_{k}_validation_rows.npy'
            fit=np.load(train_path,allow_pickle=False); val=np.load(val_path,allow_pickle=False)
            expected_fit=np.flatnonzero((weeks>=spec['train_week_first'])&(weeks<=spec['train_week_last']))
            expected_val=np.flatnonzero((weeks>=spec['validation_week_first'])&(weeks<=spec['validation_week_last']))
            assert np.array_equal(fit,expected_fit) and np.array_equal(val,expected_val)
            assert len(fit)==spec['train_rows'] and len(val)==spec['validation_rows']
            assert not np.intersect1d(fit,val).size and stamps[fit].max()<stamps[val].min()
            paths.extend([train_path,val_path]); folds.append((fit,val))
            shutil.copy2(train_path,out/train_path.name); shutil.copy2(val_path,out/val_path.name)
        expected={}
        for line in (root/'checksums.sha256').read_text().splitlines():
            digest,relative=line.split(maxsplit=1); expected[relative]=digest
        identities={str(path.relative_to(root)):sha(path) for path in paths}
        assert all(expected[name]==digest for name,digest in identities.items())
        manifest.update({'source_sha256':identities,'folds':dataset_manifest['victim_forward_folds'],
                         'search_space':{'max_depth':[5,10],'num_leaves':'16..min(128,2**max_depth)',
                                         'learning_rate':[.03,.15,'log'],'min_data_in_leaf':[30,300],
                                         'feature_fraction':[.65,1.],'bagging_fraction':[.65,1.],
                                         'lambda_l1':[1e-5,10,'log'],'lambda_l2':[1e-5,10,'log']}})
        write(out/'run_manifest.json',manifest)
        base={'objective':'binary','metric':'auc','verbosity':-1,'num_threads':args.threads,
              'seed':args.seed,'data_random_seed':args.seed,'feature_fraction_seed':args.seed,'bagging_seed':args.seed,
              'deterministic':True,'force_col_wise':True,'bagging_freq':1,'feature_pre_filter':False,'max_bin':127}
        cached=[]
        for k,(fit,val) in enumerate(folds,1):
            train=lgb.Dataset(x[fit],label=y[fit],params=base,free_raw_data=True)
            valid=lgb.Dataset(x[val],label=y[val],reference=train,params=base,free_raw_data=True)
            train.construct(); valid.construct(); cached.append((train,valid))
            log(f'Prepared fold {k}: {len(fit):,} train / {len(val):,} validation')
        study=optuna.create_study(study_name='victim_clean_lightgbm',direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=args.seed),pruner=optuna.pruners.NopPruner(),
                                 storage=f'sqlite:///{out / "optuna.sqlite3"}')
        write(out/'trial_budget.json',{'limit':args.trials})
        def objective(trial):
            trial_start=time.time(); depth=trial.suggest_int('max_depth',5,10)
            params={**base,'max_depth':depth,'num_leaves':trial.suggest_int('num_leaves',16,min(128,2**depth)),
                    'learning_rate':trial.suggest_float('learning_rate',.03,.15,log=True),
                    'min_data_in_leaf':trial.suggest_int('min_data_in_leaf',30,300),
                    'feature_fraction':trial.suggest_float('feature_fraction',.65,1.),
                    'bagging_fraction':trial.suggest_float('bagging_fraction',.65,1.),
                    'lambda_l1':trial.suggest_float('lambda_l1',1e-5,10,log=True),
                    'lambda_l2':trial.suggest_float('lambda_l2',1e-5,10,log=True)}
            aucs=[]; rounds=[]
            for k,(train,valid) in enumerate(cached,1):
                model=lgb.train(params,train,num_boost_round=args.max_rounds,valid_sets=[valid],valid_names=['forward_validation'],
                                callbacks=[lgb.early_stopping(args.patience,first_metric_only=True,verbose=False)])
                aucs.append(float(model.best_score['forward_validation']['auc'])); rounds.append(int(model.best_iteration))
                trial.set_user_attr('fold_auc',aucs); trial.set_user_attr('fold_best_iterations',rounds)
                log(f'Trial {trial.number+1}/{args.trials} fold {k}: AUC={aucs[-1]:.6f}, rounds={rounds[-1]}, elapsed={time.time()-trial_start:.1f}s')
                write(out/'tuning_progress.json',{'status':'tuning','active_trial':trial.number+1,'fold_completed':k,'completed_trials':len([t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]),'planned_trials':args.trials,'elapsed_seconds':time.time()-start})
            trial.set_user_attr('training_params',params)
            return float(np.mean(aucs))
        def checkpoint(study,trial):
            completed=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
            study.trials_dataframe().to_csv(out/'optuna_trials.csv',index=False)
            write(out/'tuning_progress.json',{'status':'tuning','completed_trials':len(completed),'planned_trials':args.trials,'best_trial':study.best_trial.number,'best_cv_auc':study.best_value,'elapsed_seconds':time.time()-start})
            if len(completed)>=int(json.loads((out/'trial_budget.json').read_text())['limit']): study.stop()
        study.optimize(objective,n_trials=args.trials,n_jobs=1,callbacks=[checkpoint],gc_after_trial=True)
        best=study.best_trial; params=best.user_attrs['training_params']
        rounds=max(1,int(np.rint(np.median(best.user_attrs['fold_best_iterations']))))
        write(out/'best_parameters.json',{'trial_number':best.number,'mean_cv_auc':best.value,'fold_auc':best.user_attrs['fold_auc'],
                                        'fold_best_iterations':best.user_attrs['fold_best_iterations'],'final_rounds':rounds,'parameters':params})
        cached.clear(); del train,valid; gc.collect()
        log(f'Fitting final clean victim on 120,000 rows for {rounds} rounds')
        final=lgb.train(params,lgb.Dataset(x,label=y,params=base),num_boost_round=rounds)
        model_path=out/'victim_lightgbm.txt'; final.save_model(str(model_path))
        scores=final.predict(vx,num_threads=args.threads)
        np.save(out/'validation_scores.npy',scores,allow_pickle=False)
        threshold=select_threshold(vy,scores)
        default_metrics=evaluate(vy,scores,.5); selected_metrics=evaluate(vy,scores,threshold)
        write(out/'threshold.json',{'value':threshold,'rule':manifest['threshold_rule'],'selected_on':'victim_validation',
                                   'prediction_rule':manifest['threshold_comparison'],'freeze_for_later_matched_victim_conditions':True})
        write(out/'validation_metrics.json',{'partition':'victim_validation','rows':len(vy),
                                            'scope':manifest['validation_metric_scope'],
                                            'at_0_5':default_metrics,'at_selected_threshold':selected_metrics})
        # Independent saved-model/prediction checks and exhaustive threshold optimality.
        reloaded=lgb.Booster(model_file=str(model_path))
        reproduced=reloaded.predict(vx,num_threads=args.threads)
        assert np.array_equal(scores,reproduced) and reloaded.num_feature()==2568
        assert np.isfinite(scores).all() and np.all((scores>=0)&(scores<=1))
        order=np.argsort(-scores,kind='stable'); sorted_scores=scores[order]; labels=np.asarray(vy)[order]
        ends=np.r_[np.flatnonzero(np.diff(sorted_scores)!=0),len(scores)-1]
        tp=np.cumsum(labels==1)[ends]; fp=np.cumsum(labels==0)[ends]
        all_balanced=.5*(tp/(vy==1).sum()+1-fp/(vy==0).sum())
        assert np.isclose(selected_metrics['balanced_accuracy'],all_balanced.max(),rtol=0,atol=1e-12)
        # Recalculate confusion counts without sklearn to verify saved metrics.
        for t,metrics in ((.5,default_metrics),(threshold,selected_metrics)):
            predicted=scores>=t
            counts={'tn':int(((vy==0)&~predicted).sum()),'fp':int(((vy==0)&predicted).sum()),
                    'fn':int(((vy==1)&~predicted).sum()),'tp':int(((vy==1)&predicted).sum())}
            assert metrics['confusion_matrix']==counts
        assert all(sha(root/name)==digest for name,digest in identities.items()),'Source files changed during training'
        completed=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
        assert all(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials)
        expected_trials=min(args.trials,int(json.loads((out/'trial_budget.json').read_text())['limit']))
        assert len(completed)==expected_trials
        assert best.value==max(t.value for t in completed)
        report={'status':'passed','completed_trials':len(completed),'model_reload':'identical predictions on all 80,000 victim validation rows',
                'source_checksum_verification':'matched dataset checksums before training; unchanged after training',
                'fold_indices':'matched saved calendar-week definitions; all disjoint and chronological',
                'train_validation_sha256_overlap':0,'threshold_optimality':'verified by independent exhaustive cumulative count calculation',
                'confusion_counts':'independently reproduced at both thresholds','feature_count':reloaded.num_feature(),
                'num_trees':reloaded.num_trees(),'attacker_data_used':False,'final_test_used':False}
        write(out/'independent_validation.json',report)
        manifest.update({'status':'complete','finished_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-start,
                         'completed_trials':len(completed),'best_trial':best.number,'best_cv_auc':best.value,'final_rounds':rounds,
                         'selected_threshold':threshold,'model_sha256':sha(model_path)})
        write(out/'run_manifest.json',manifest)
        write(out/'tuning_progress.json',{'status':'complete','completed_trials':len(completed),'planned_trials':expected_trials,
                                         'best_cv_auc':best.value,'elapsed_seconds':time.time()-start})
        provenance=out/'provenance'; provenance.mkdir(); shutil.copy2(Path(__file__),provenance/'train_victim_model.py')
        (out/'README.md').write_text('# Clean victim LightGBM baseline\n\n'
            'Optuna selects hyperparameters using three saved chronological folds entirely inside victim_train (120,000 rows). '
            'The final model fits all 120,000 rows. The median of the winning fold best iterations determines final boosting rounds. '
            'Victim validation (80,000 rows) selects the threshold maximizing balanced accuracy. Validation metrics at both that threshold '
            'and 0.5 are reported. These are development metrics, not final-test results. Attacker data and final test are not consumed.\n\n'
            'The threshold, parameters, and training seed should be frozen for matched clean, benign-insertion, and poisoned comparisons. '
            'No trigger or poisoned model is produced by this script. See run_manifest.json, threshold.json, best_parameters.json, '
            'validation_metrics.json, independent_validation.json, optuna_trials.csv, and optuna.sqlite3.\n')
        readme=Path(__file__).resolve().parents[1]/'README.md'
        text=readme.read_text()
        if '## Clean victim model' not in text:
            text+='\n## Clean victim model\n\nRun `python3 tools/train_victim_model.py --help` for the clean victim trainer. '
            text+='The completed run is in `artifacts/victim_lightgbm_optuna_seed2026/`: 10 Optuna trials on the saved chronological victim-training folds, '
            text+='final fitting on 120,000 victim-training samples, and threshold selection on 80,000 victim-validation samples by maximum balanced accuracy. '
            text+='Metrics at the selected threshold and at 0.5 are saved. Attacker data and final test are not consumed.\n'
            readme.write_text(text)
        log('COMPLETE '+str(out)); log(json.dumps({'best_cv_auc':best.value,'final_rounds':rounds,'validation':selected_metrics}))
        log_handler.flush()
        with (out/'checksums.sha256').open('w') as stream:
            for path in sorted(out.rglob('*')):
                if path.is_file() and path.name!='checksums.sha256' and not path.name.endswith(('-wal','-shm')):
                    stream.write(f'{sha(path)}  {path.relative_to(out)}\n')
    except BaseException as error:
        manifest.update({'status':'failed','error':repr(error),'elapsed_seconds':time.time()-start})
        write(out/'run_manifest.json',manifest)
        raise


if __name__=='__main__': main()
