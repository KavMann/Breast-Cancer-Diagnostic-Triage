"""Usage: python uci_encoding_check.py PATH_TO_REPOSITORY OUTPUT_DIRECTORY"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    data = args.repo / 'data'
    hashes = {p: hashlib.sha256((data/p).read_bytes()).hexdigest() for p in
              ('splits_manifest.json', 'uci_mmd_processed.csv')}
    saved = json.loads((args.repo/'outputs/run_metadata.json').read_text())['source_sha256']
    assert all(hashes[p] == saved[p] for p in hashes), 'Input hash mismatch'
    split = json.loads((data/'splits_manifest.json').read_text())['UCI_MMD']
    dev = split['dev_idx']
    assert len(dev) == len(set(dev)) == 768 and set(dev).isdisjoint(split['test_idx'])
    features = ['Age', 'Shape', 'Margin', 'Density', 'shape_binary', 'margin_binary']
    frame = pd.read_csv(data/'uci_mmd_processed.csv', usecols=features+['malignant']).iloc[dev]
    X = frame[features].astype(float)
    y = frame.malignant.to_numpy(dtype=int)
    outer = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    folds = [(tr, va, list(StratifiedKFold(3, shuffle=True, random_state=42).split(X.iloc[tr], y[tr]))) for tr, va in outer]
    results = {}
    for name in ('numeric', 'one_hot'):
        predictions = np.full(len(y), np.nan)
        for tr, va, inner in folds:
            steps = [('impute', SimpleImputer(strategy='median'))]
            if name == 'one_hot':
                steps.append(('encode', ColumnTransformer([('shape_margin', OneHotEncoder(handle_unknown='ignore', sparse_output=False), [1, 2])], remainder='passthrough')))
            steps += [('scale', StandardScaler()), ('classifier', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42))]
            model = CalibratedClassifierCV(Pipeline(steps), method='sigmoid', cv=inner, ensemble=True, n_jobs=1)
            model.fit(X.iloc[tr], y[tr])
            predictions[va] = model.predict_proba(X.iloc[va])[:, 1]
        assert np.isfinite(predictions).all()
        results[name] = float(average_precision_score(y, predictions))
        if name == 'numeric' and round(results[name], 3) != 0.810:
            raise ValueError(f'Baseline did not match Figure 2: {results[name]}')
    results['one_hot_minus_numeric'] = results['one_hot'] - results['numeric']
    output = dict(development_n=len(y), holdout_rows_evaluated=0, pooled_oof_ap=results,
                  versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__), sha256=hashes)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'uci_encoding_results.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output, indent=2))

if __name__ == '__main__':
    main()
