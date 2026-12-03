"""Fresh model fits and graphs from saved project feature tables; no report values.
Run: python run_models.py --device cpu --threads 4
Optional NVIDIA XGBoost training: --device cuda (fails if CUDA is not actually used).
"""
import os
import argparse
from pathlib import Path
import json
import time
import hashlib
import platform
import subprocess
from datetime import datetime, timezone

parser = argparse.ArgumentParser()
parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
parser.add_argument('--threads', type=int, default=4)
args = parser.parse_args()
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = str(args.threads)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
import xgboost as xgb
import joblib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
for d in ['figures', 'tables', 'predictions', 'models']:
    (OUT / d).mkdir(parents=True, exist_ok=True)
SEED = 42
COLORS = ['#146B8C', '#D77732', '#7652A5']
POL_COLORS = ['#8A949C', '#3477B5', '#E29632', '#36846A']
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
NAMES = ['BrEaST', 'BUS-BRA', 'UCI Mass']
specs = [('BrEaST', 'breast', 'BrEaST'), ('BUS-BRA', 'busbra', 'BUSBRA'),
         ('UCI Mass', 'uci_mmd', 'UCI_MMD')]
MODEL_LABELS = {'LogReg':'Logistic regression', 'SVC_RBF':'RBF SVM',
                'RandomForest':'Random forest', 'HistGBDT':'Histogram boosting', 'XGBoost':'XGBoost'}

def savefig(fig, name):
    fig.savefig(OUT / 'figures' / (name + '.png'), dpi=220, bbox_inches='tight')
    fig.savefig(OUT / 'figures' / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)

def split_folds(X, y, groups, n=5):
    if groups is None:
        return list(StratifiedKFold(n_splits=n, shuffle=True, random_state=SEED).split(X,y))
    folds = list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED).split(X,y,groups))
    for tr, va in folds:
        assert set(groups[tr]).isdisjoint(groups[va])
    return folds

def pipeline(model):
    return Pipeline([('impute', SimpleImputer(strategy='median')),
                     ('scale', StandardScaler()), ('model', clone(model))])

def calibrated(model, X, y, groups):
    # The whole preprocessing pipeline is refitted within each calibration fold.
    cal = CalibratedClassifierCV(pipeline(model), method='sigmoid',
                                cv=split_folds(X,y,groups,n=3), ensemble=True, n_jobs=1)
    cal.fit(X,y)
    if args.device == 'cuda' and isinstance(model, xgb.XGBClassifier):
        for fitted in cal.calibrated_classifiers_:
            cfg = json.loads(fitted.estimator.named_steps['model'].get_booster().save_config())
            assert cfg['learner']['generic_param']['device'].startswith('cuda'), 'GPU requested but XGBoost used CPU'
    return cal

def boot_ci(y, p, groups=None, iterations=1000):
    rng = np.random.default_rng(SEED)
    if groups is None: groups = np.arange(len(y))
    ids = np.unique(groups)
    blocks = {g:np.flatnonzero(groups==g) for g in ids}
    aucs=[]
    for _ in range(iterations):
        ix=np.concatenate([blocks[g] for g in rng.choice(ids, len(ids), replace=True)])
        if len(np.unique(y[ix])) == 2: aucs.append(roc_auc_score(y[ix],p[ix]))
    return np.quantile(aucs,[.025,.975]).tolist()

def hardware():
    cpu=platform.processor()
    if Path('/proc/cpuinfo').exists():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'): cpu=line.split(':',1)[1].strip(); break
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
    except (OSError,subprocess.SubprocessError): gpu='No accessible NVIDIA device reported'
    return {'os':platform.platform(),'cpu':cpu or 'Not exposed by runtime','logical_cpus':os.cpu_count(),
            'threads_requested':args.threads,'gpu':gpu,'xgboost_device_requested':args.device}

def main():
    start=time.perf_counter()
    metadata={'started_utc':datetime.now(timezone.utc).isoformat(),'seed':SEED,'hardware':hardware(),
              'versions':{m.__name__:m.__version__ for m in [np,pd,sklearn,matplotlib,xgb]},
              'source_sha256':{},'cohorts':{},'protocol':'Fresh fits on cached features; fixed historical holdouts; not exact reproduction of prior report'}
    for f in sorted((ROOT/'data').glob('*')):
        metadata['source_sha256'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    metadata['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata['hardware'],indent=2),flush=True)
    splits=json.loads((ROOT/'data/splits_manifest.json').read_text())
    metrics=[]; comparisons=[]; policies=[]; imports=[]; all_results={}
    models={
        'LogReg':LogisticRegression(max_iter=2000,class_weight='balanced',random_state=SEED),
        'SVC_RBF':SVC(kernel='rbf',probability=False,class_weight='balanced',random_state=SEED),
        'RandomForest':RandomForestClassifier(n_estimators=300,min_samples_leaf=5,class_weight='balanced',random_state=SEED,n_jobs=args.threads),
        'HistGBDT':HistGradientBoostingClassifier(random_state=SEED),
        'XGBoost':xgb.XGBClassifier(n_estimators=300,max_depth=3,learning_rate=.05,subsample=1,colsample_bytree=1,
                                  tree_method='hist',device=args.device,n_jobs=args.threads,random_state=SEED,eval_metric='logloss')}
    for name, prefix, splitkey in specs:
        print('\nCOHORT '+name,flush=True)
        df=pd.read_csv(ROOT/'data'/f'{prefix}_processed.csv')
        correction=0
        if name=='BrEaST':
            fixed=(df['Margin'].astype(str).str.strip().str.lower()!='circumscribed').astype(int)
            correction=int((fixed!=df.margin_binary).sum());df['margin_binary']=fixed
            features=[c for c in df if c.startswith('rad_')]+['shape_binary','margin_binary','age']
        elif name=='BUS-BRA': features=[c for c in df if c.startswith('rad_')]
        else: features=['Age','Shape','Margin','Density','shape_binary','margin_binary']
        dev=np.asarray(splits[splitkey]['dev_idx']); test=np.asarray(splits[splitkey]['test_idx'])
        assert len(set(dev))==len(dev) and len(set(test))==len(test)
        assert set(dev).isdisjoint(test) and set(dev)|set(test)==set(range(len(df)))
        X=df[features].astype(float);y=df.malignant.to_numpy(dtype=int)
        assert set(np.unique(y))=={0,1} and not np.isinf(X).any().any()
        group=df.patient_id.to_numpy() if name=='BUS-BRA' else None
        if group is not None: assert set(group[dev]).isdisjoint(group[test])
        Xd=X.iloc[dev].reset_index(drop=True);yd=y[dev];Xt=X.iloc[test].reset_index(drop=True);yt=y[test]
        gd=group[dev] if group is not None else None; gt=group[test] if group is not None else None
        cv=split_folds(Xd,yd,gd)
        cohort_meta={'dev_n':len(dev),'holdout_n':len(test),'features':features,'margin_values_corrected':correction,
                     'dev_malignant':int(yd.sum()),'holdout_malignant':int(yt.sum()),
                     'dev_patients':len(np.unique(gd)) if gd is not None else None,
                     'holdout_patients':len(np.unique(gt)) if gt is not None else None}
        oof_models={}; best_ap=-1;best=None
        for mname,model in models.items():
            t=time.perf_counter();oof=np.full(len(yd),np.nan)
            for tr,va in cv:
                fit=calibrated(model,Xd.iloc[tr],yd[tr],gd[tr] if gd is not None else None)
                oof[va]=fit.predict_proba(Xd.iloc[va])[:,1]
            assert np.isfinite(oof).all()
            ap=average_precision_score(yd,oof)
            comparisons.append({'cohort':name,'model':mname,'selection_oof_AP':ap,
                                'selection_oof_AUC':roc_auc_score(yd,oof),'cv_seconds':time.perf_counter()-t})
            oof_models[mname]=oof
            if ap>best_ap: best_ap=ap;best=mname
            print(f'  {mname}: selection CV AP={ap:.4f}; {time.perf_counter()-t:.1f}s',flush=True)
        print('  Selected: '+best,flush=True)
        pd.DataFrame({'source_row':dev,'y':yd,**oof_models}).to_csv(OUT/'predictions'/f'{prefix}_development_oof.csv',index=False)
        model=calibrated(models[best],Xd,yd,gd)
        p=model.predict_proba(Xt)[:,1];pred=(p>=.5).astype(int)
        cm=confusion_matrix(yt,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
        lo,hi=boot_ci(yt,p,gt)
        row={'cohort':name,'selected_model':best,'n':len(yt),'malignant':int(yt.sum()),
             'AUC':roc_auc_score(yt,p),'AUC_CI_low':lo,'AUC_CI_high':hi,
             'AP':average_precision_score(yt,p),'Brier':brier_score_loss(yt,p),'accuracy':float((pred==yt).mean()),
             'sensitivity':tp/(tp+fn),'specificity':tn/(tn+fp),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}
        metrics.append(row)
        # Fit gate on development out-of-fold errors, never historical holdout errors.
        poof=oof_models[best]; ed=((poof>=.5).astype(int)!=yd).astype(int)
        wg=np.where((yd==1)&(poof<.5),5.,1.)
        Xgd=Xd.assign(p_hat=poof,p_margin=np.abs(poof-.5));Xgt=Xt.assign(p_hat=p,p_margin=np.abs(p-.5))
        gate=pipeline(LogisticRegression(max_iter=2000,class_weight='balanced',random_state=SEED))
        gate.fit(Xgd,ed,model__sample_weight=wg)
        learned=gate.predict_proba(Xgt)[:,1]
        candidates=np.linspace(.01,.5,500)
        valid=[t for t in candidates if np.mean(poof[yd==1]>=t)>=.95]
        low=float(max(valid)) if valid else 0.;high=.7
        asym=np.where((p>=low)&(p<=high),1-np.abs(p-(low+high)/2),-np.minimum(np.abs(p-low),np.abs(p-high)))
        scores={'Symmetric uncertainty':-np.abs(p-.5),'Asymmetric priority':asym,'Learned gate':learned}
        prediction=pd.DataFrame({'source_row':test,'y':yt,'probability':p,'prediction':pred,**scores})
        if gt is not None: prediction['patient_id']=gt
        else: prediction['case_id']=df.iloc[test].CaseID.to_numpy() if name=='BrEaST' else test
        for cap in np.arange(0,51)/100:
            k=int(round(len(yt)*cap)); retained=len(yt)-k
            policies.append({'cohort':name,'policy':'Random expectation','capacity':cap,'referred':k,'retained':retained,
                             'FN':fn*retained/len(yt),'FP':fp*retained/len(yt),'weighted_error':(10*fn+fp)*retained/len(yt)})
            for policy,sc in scores.items():
                # Stable ties retain file order, never labels.
                order=np.argsort(-sc,kind='stable'); keep=order[k:]
                fnr=int(((yt[keep]==1)&(pred[keep]==0)).sum());fpr=int(((yt[keep]==0)&(pred[keep]==1)).sum())
                policies.append({'cohort':name,'policy':policy,'capacity':cap,'referred':k,'retained':retained,
                                 'FN':fnr,'FP':fpr,'weighted_error':10*fnr+fpr})
                if cap==.2:
                    referral=np.zeros(len(yt),dtype=int);referral[order[:k]]=1
                    prediction[policy+'_referred_20pct']=referral
        prediction.to_csv(OUT/'predictions'/f'{prefix}_holdout_predictions.csv',index=False)
        imp=permutation_importance(model,Xt,yt,scoring='average_precision',n_repeats=20,random_state=SEED,n_jobs=1)
        for col,mu,sd in zip(features,imp.importances_mean,imp.importances_std):
            imports.append({'cohort':name,'feature':col,'AP_decrease_mean':mu,'permutation_SD':sd})
        joblib.dump(model,OUT/'models'/f'{prefix}_classifier.joblib')
        joblib.dump(gate,OUT/'models'/f'{prefix}_gate.joblib')
        cohort_meta.update({'selected_model':best,'tau_low':low,'tau_high':high,'gate_FN_weight':5})
        metadata['cohorts'][name]=cohort_meta
        all_results[name]={'y':yt,'p':p,'cm':cm,'metric':row}
        print('  HOLDOUT '+json.dumps(row),flush=True)
        pd.DataFrame(metrics).to_csv(OUT/'tables/holdout_metrics.csv',index=False)
        pd.DataFrame(comparisons).to_csv(OUT/'tables/model_selection.csv',index=False)
        pd.DataFrame(policies).to_csv(OUT/'tables/referral_curves.csv',index=False)
        pd.DataFrame(imports).to_csv(OUT/'tables/permutation_importance.csv',index=False)
        (OUT/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
    draw_graphs(all_results,pd.DataFrame(comparisons),pd.DataFrame(policies),pd.DataFrame(imports))
    metadata['elapsed_seconds']=time.perf_counter()-start
    metadata['completed_utc']=datetime.now(timezone.utc).isoformat()
    metadata['status']='complete'
    (OUT/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
    print(f'COMPLETE: {metadata["elapsed_seconds"]:.1f} seconds. Graphs: {OUT / "figures"}',flush=True)

def draw_graphs(results,comparisons,policies,importance):
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.5),layout='constrained')
    for name,col in zip(NAMES,COLORS):
        r=results[name];y,p=r['y'],r['p'];m=r['metric']
        fpr,tpr,_=roc_curve(y,p);precision,recall,_=precision_recall_curve(y,p)
        axs[0].plot(fpr,tpr,color=col,lw=2,label=f'{name}  AUC {m["AUC"]:.3f}')
        axs[1].plot(recall,precision,color=col,lw=2,label=f'{name}  AP {m["AP"]:.3f}')
        axs[1].axhline(y.mean(),color=col,ls=':',alpha=.35)
    axs[0].plot([0,1],[0,1],ls='--',color='#B9BEC4',lw=1)
    axs[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curves')
    axs[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall curves')
    for ax in axs: ax.set_xlim(0,1);ax.set_ylim(0,1.03);ax.legend(fontsize=9,loc='lower left');ax.grid(alpha=.15)
    savefig(fig,'01_discrimination')
    fig,axs=plt.subplots(1,3,figsize=(11.5,3.6),layout='constrained')
    for ax,name in zip(axs,NAMES):
        cm=results[name]['cm'];ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(cm.max(),1))
        for i in range(2):
            for j in range(2): ax.text(j,i,f'{[ ["TN","FP"],["FN","TP"] ][i][j]}\n{cm[i,j]}',ha='center',va='center',fontsize=14,color='white' if cm[i,j]>cm.max()*.55 else '#172E43')
        ax.set(xticks=[0,1],xticklabels=['Benign','Malignant'],yticks=[0,1],yticklabels=['Benign','Malignant'],xlabel='Predicted',ylabel='Observed',title=f'{name}  (n={cm.sum()})')
    savefig(fig,'02_confusion_matrices')
    fig,axs=plt.subplots(1,3,figsize=(11.5,3.9),layout='constrained')
    for ax,name in zip(axs,NAMES):
        sub=policies[policies.cohort==name]
        for pol,col in zip(['Random expectation','Symmetric uncertainty','Asymmetric priority','Learned gate'],POL_COLORS):
            d=sub[sub.policy==pol];ax.plot(d.capacity*100,d.weighted_error,color=col,lw=2,label=pol,ls='--' if pol=='Random expectation' else '-')
        ax.axvline(20,color='#C7CDD3',ls=':',lw=1);ax.set(title=name,xlabel='Images or records referred (%)',ylabel='Retained weighted error (10 FN + FP)',xlim=(0,50),ylim=(0,None));ax.grid(alpha=.15)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=9)
    savefig(fig,'03_referral_tradeoff')
    fig,axs=plt.subplots(1,3,figsize=(11.5,3.9),layout='constrained')
    for ax,name in zip(axs,NAMES):
        d=policies[(policies.cohort==name)&(policies.capacity==.2)].set_index('policy').loc[['Random expectation','Symmetric uncertainty','Asymmetric priority','Learned gate']]
        xx=np.arange(4);a=ax.bar(xx-.18,d.FN,.36,color='#BF534A',label='False negatives');b=ax.bar(xx+.18,d.FP,.36,color='#4A80A0',label='False positives')
        ax.bar_label(a,fmt='%.1f',fontsize=8,padding=2);ax.bar_label(b,fmt='%.1f',fontsize=8,padding=2)
        ax.set(xticks=xx,xticklabels=['Random\nexpected','Symmetric\nuncertainty','Asymmetric\npriority','Learned\ngate'],ylabel='Errors among retained cases',title=f'{name} | {int(d.iloc[0].referred)}/{int(d.iloc[0].referred+d.iloc[0].retained)} referred')
        ax.tick_params(axis='x',labelsize=9)
        ax.set_ylim(0,max(d.FN.max(),d.FP.max())*1.25+1);ax.grid(axis='y',alpha=.15)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
    savefig(fig,'04_referral_errors_20pct')
    fig,axs=plt.subplots(1,3,figsize=(11.5,3.7),layout='constrained')
    for ax,name,col in zip(axs,NAMES,COLORS):
        r=results[name];frac,mean=calibration_curve(r['y'],r['p'],n_bins=5,strategy='quantile')
        ax.plot([0,1],[0,1],'--',color='#AAB1B9');ax.plot(mean,frac,'o-',color=col,lw=2)
        ax.set(xlim=(0,1),ylim=(0,1),title=f'{name} | Brier {r["metric"]["Brier"]:.3f}',xlabel='Mean predicted probability',ylabel='Observed malignant fraction');ax.grid(alpha=.15)
    savefig(fig,'05_calibration')
    fig,axs=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
    labels={'rad_area':'Lesion area','rad_perimeter':'Perimeter','rad_circularity':'Circularity','rad_solidity':'Solidity','rad_eccentricity':'Eccentricity','rad_extent':'Extent','rad_aspect_ratio':'Aspect ratio','rad_in_mean':'Lesion mean intensity','rad_in_std':'Lesion intensity SD','rad_in_skew':'Lesion skewness','rad_in_entropy':'Lesion entropy','rad_ring_mean':'Ring mean intensity','rad_ring_std':'Ring intensity SD','rad_ring_skew':'Ring skewness','rad_ring_entropy':'Ring entropy','rad_contrast_ratio':'Contrast ratio','shape_binary':'Binary shape','margin_binary':'Binary margin','age':'Age'}
    for ax,name,col in zip(axs,NAMES,COLORS):
        d=importance[importance.cohort==name].nlargest(6,'AP_decrease_mean').sort_values('AP_decrease_mean')
        ax.barh([labels.get(f,f) for f in d.feature],d.AP_decrease_mean,xerr=d.permutation_SD,color=col,alpha=.9,capsize=2,error_kw={'elinewidth':1})
        ax.axvline(0,color='#AAAAAA',lw=1);ax.set(title=name,xlabel='Decrease in holdout average precision');ax.grid(axis='x',alpha=.15)
    savefig(fig,'06_feature_importance')
    fig,axs=plt.subplots(1,3,figsize=(11.5,3.8),layout='constrained')
    for ax,name,col in zip(axs,NAMES,COLORS):
        d=comparisons[comparisons.cohort==name].sort_values('selection_oof_AP')
        ax.barh([MODEL_LABELS[x] for x in d.model],d.selection_oof_AP,color=col)
        for i,v in enumerate(d.selection_oof_AP): ax.text(v+.01,i,f'{v:.3f}',va='center',fontsize=9)
        ax.set(xlim=(0,1.08),title=name,xlabel='Selection CV average precision');ax.grid(axis='x',alpha=.15)
    savefig(fig,'07_model_selection')
    fig,ax=plt.subplots(figsize=(11.5,4.6));ax.set_xlim(0,11.5);ax.set_ylim(0,4.6);ax.axis('off')
    boxes=[(.2,3.2,2.4,.9,'Saved feature tables\nThree separate cohorts'),(3.15,3.2,3,.9,'Development data\n5-fold model comparison'),(6.8,3.2,4.3,.9,'Fold-contained fitting\nMedian imputation → scaling\nClassifier → sigmoid calibration'),(3.15,1.7,3,.9,'Select family by CV AP\nRefit calibrated classifier'),(6.8,1.7,4.3,.9,'Development OOF errors\nFit referral gate and tune\nasymmetric threshold'),(.2,.2,2.4,.9,'Historical holdout\nNo fitting on these rows'),(3.15,.2,3,.9,'Predict malignancy\nThreshold at 0.5'),(6.8,.2,4.3,.9,'Rank cases for referral\nMeasure retained FN and FP\nNo assumed clinician outcome')]
    for x,y,w,h,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',facecolor='#EDF4F8',edgecolor='#6C8EA3'))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=10)
    for a,b in [((2.68,3.65),(3.05,3.65)),((6.22,3.65),(6.7,3.65)),((4.65,3.1),(4.65,2.7)),((8.95,3.1),(8.95,2.7)),((4.65,1.6),(4.65,1.2)),((8.95,1.6),(8.95,1.2)),((2.68,.65),(3.05,.65)),((6.22,.65),(6.7,.65))]:
        ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#425F74','lw':1.5})
    savefig(fig,'08_model_workflow')

if __name__=='__main__':
    with threadpool_limits(limits=args.threads): main()
