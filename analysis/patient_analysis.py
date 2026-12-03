"""Run with python patient_analysis.py REPOSITORY_PATH OUTPUT_PATH. No fitting or label-based tuning."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(exist_ok=True,parents=True)
a,b='Asymmetric priority','Learned gate'
d=pd.read_csv(root/'outputs/predictions/busbra_holdout_predictions.csv')
pol=[a,b]; scores=d[pol].to_numpy(); groups=d.groupby('patient_id',sort=False).indices
g=list(groups.values()); n=len(g); assert n==213 and len(d)==375
fn=((d.y==1)&(d.prediction==0)).to_numpy(int); fp=((d.y==0)&(d.prediction==1)).to_numpy(int)
cost=10*fn+fp
count=np.array([len(x) for x in g]); patient_scores=np.array([scores[x].max(axis=0) for x in g])
def keep(s,cap=.2):
    k=round(len(s)*cap)
    mask=np.ones(len(s),bool);mask[np.argsort(-s,kind='stable')[:k]]=False
    return mask
results=[]
for mode in ('image','patient'):
 for j,p in enumerate(pol):
    if mode=='image': m=keep(scores[:,j])
    else:
        m=np.ones(len(d),bool)
        for x in np.flatnonzero(~keep(patient_scores[:,j])):m[g[x]]=False
    results.append([mode,p,(~m).sum(),d.patient_id[~m].nunique(),fn[m].sum(),fp[m].sum(),cost[m].sum()])
t=pd.DataFrame(results,columns=['budget','policy','images_reviewed','patients_reviewed','retained_FN','retained_FP','weighted_error'])
t.to_csv(out/'workload.csv',index=False); print(t.to_string(index=False))
rng=np.random.default_rng(42); diff=[]; gc=np.array([cost[x].sum() for x in g])
for _ in range(10000):
    z=rng.integers(n,size=n); ix=np.concatenate([g[i] for i in z])
    vals=[[cost[ix][keep(scores[ix,j])].sum()*375/len(ix) for j in (0,1)],
          [gc[z][keep(patient_scores[z,j])].sum() for j in (0,1)]]
    diff.append([v[1]-v[0] for v in vals])
cis=np.quantile(diff,[.025,.975],axis=0).T
ci=pd.DataFrame(cis,index=['image','patient'],columns=['lower95','upper95']);ci.to_csv(out/'paired_intervals.csv'); print(ci)
c=pd.read_csv(root/'outputs/tables/referral_curves.csv'); rows=[]
for (coh,q),s in c[c.capacity.isin([.1,.2,.3])].groupby(['cohort','capacity']):
 v=s.set_index('policy'); rows.append([coh,q,*[int((v.loc[b,'FN']-v.loc[a,'FN'])*w+v.loc[b,'FP']-v.loc[a,'FP']) for w in [5,10,20]]])
s=pd.DataFrame(rows,columns=['cohort','capacity','delta5','delta10','delta20']); s.to_csv(out/'scenarios.csv',index=False);print(s.to_string(index=False))
