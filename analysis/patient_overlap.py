"""Reproduce the BUS-BRA 43-patient queue comparison from the repository root."""
from pathlib import Path
import argparse
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    policies = ['Asymmetric priority', 'Learned gate']
    d = pd.read_csv(args.repo / 'outputs/predictions/busbra_holdout_predictions.csv')
    g = d.groupby('patient_id', sort=False)[policies].max()
    assert len(d) == 375 and len(g) == 213
    a, b = [set(g[p].nlargest(43, keep='first').index) for p in policies]
    rows = []
    for label, selected in [('both', a & b), ('asymmetric_only', a-b), ('learned_only', b-a),
                            ('outside_asymmetric', set(g.index)-a), ('outside_learned', set(g.index)-b)]:
        s = d[d.patient_id.isin(selected)]
        fn = s[(s.y == 1) & (s.prediction == 0)]
        rows.append(dict(group=label, patients=len(selected), images=len(s), fn_images=len(fn),
                         patients_with_fn=fn.patient_id.nunique(), fp_images=int(((s.y == 0) & (s.prediction == 1)).sum())))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir/'patient_overlap.csv', index=False)

if __name__ == '__main__':
    main()
