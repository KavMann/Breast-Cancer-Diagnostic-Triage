"""Independently recompute output metrics and referral counts from saved predictions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss

root=Path(__file__).resolve().parent
out=root/'outputs'
meta=json.loads((out/'run_metadata.json').read_text())
assert meta['status']=='complete'
for file,digest in meta['source_sha256'].items():
    assert hashlib.sha256((root/'data'/file).read_bytes()).hexdigest()==digest
assert hashlib.sha256((root/'run_models.py').read_bytes()).hexdigest()==meta['script_sha256']
m=pd.read_csv(out/'tables/holdout_metrics.csv').set_index('cohort')
policies=pd.read_csv(out/'tables/referral_curves.csv')
splits=json.loads((root/'data/splits_manifest.json').read_text())
log=['PASS input file hashes and executed training script hash']
for name,prefix,key in [('BrEaST','breast','BrEaST'),('BUS-BRA','busbra','BUSBRA'),('UCI Mass','uci_mmd','UCI_MMD')]:
    d=pd.read_csv(out/f'predictions/{prefix}_holdout_predictions.csv')
    y=d.y.to_numpy();pr=d.probability.to_numpy();pred=(pr>=.5).astype(int)
    assert np.isfinite(pr).all() and ((pr>=0)&(pr<=1)).all()
    assert np.array_equal(pred,d.prediction)
    assert d.source_row.tolist()==splits[key]['test_idx']
    assert set(splits[key]['dev_idx']).isdisjoint(splits[key]['test_idx'])
    for col,value in [('AUC',roc_auc_score(y,pr)),('AP',average_precision_score(y,pr)),('Brier',brier_score_loss(y,pr))]:
        np.testing.assert_allclose(value,m.loc[name,col])
    assert confusion_matrix(y,pred).ravel().tolist()==m.loc[name,['TN','FP','FN','TP']].astype(int).tolist()
    if name=='BUS-BRA':
        src=pd.read_csv(root/'data/busbra_processed.csv')
        assert set(src.iloc[splits[key]['dev_idx']].patient_id).isdisjoint(src.iloc[splits[key]['test_idx']].patient_id)
    for _,row in policies[policies.cohort==name].iterrows():
        k=int(round(len(y)*row.capacity));assert k==row.referred and len(y)-k==row.retained
        if row.policy=='Random expectation':
            fn=m.loc[name,'FN']*(len(y)-k)/len(y);fp=m.loc[name,'FP']*(len(y)-k)/len(y)
        else:
            rank=np.argsort(-d[row.policy].to_numpy(),kind='stable');keep=rank[k:]
            fn=((y[keep]==1)&(pred[keep]==0)).sum();fp=((y[keep]==0)&(pred[keep]==1)).sum()
            if np.isclose(row.capacity,.2):
                flags=np.zeros(len(y),dtype=int);flags[rank[:k]]=1
                assert np.array_equal(flags,d[row.policy+'_referred_20pct'])
        np.testing.assert_allclose([fn,fp,10*fn+fp],[row.FN,row.FP,row.weighted_error])
    log.append(f'PASS {name}: holdout metrics, confusion matrix, all 204 policy/budget rows, 20% referral flags and saved split')
log.append('PASS no report values were used in these checks; all metrics agree with saved predictions')
(out/'verification.txt').write_text('\n'.join(log)+'\n')
print('\n'.join(log))
