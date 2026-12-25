"""Reanalyse archived binary scores. No model, sequence or API required.
Run in the unzipped directory with Python 3, numpy and pandas.
"""
import numpy as np
import pandas as pd
p=pd.read_csv('scores.csv')
q=pd.read_csv('pilot.csv',keep_default_na=False)
assert not p.duplicated(['unit','arm','seed']).any()
assert (p.groupby(['unit','arm']).size()==3).all()
assert (p.both==p.correct_count.eq(2).astype(int)).all()
assert p.unit.nunique()==240 and q.unit.nunique()==5
# Every resample carries all checkpoints and both systems for that unit.
rng=np.random.default_rng(20261221)
lines=[]
for label,mask in [('All',p.unit.notna()),('Change',p.group=='Change'),('Stable',p.group=='Stable'),('Stable positive',(p.group=='Stable')&(p.feasible==2)),('Stable negative',(p.group=='Stable')&(p.feasible==0))]+[(s,p.stratum==s) for s in sorted(p.stratum.unique())]:
 sub=p[mask].copy()
 m=sub.pivot_table(index=['stratum','unit'],columns='arm',values='both',aggfunc='mean')
 res=np.zeros((20000,m.shape[1]))
 for _,part in m.groupby(level=0):
  a=part.to_numpy()
  ix=rng.integers(len(a),size=(len(res),len(a)))
  res+=a[ix].sum(axis=1)
 res/=len(m)
 for i,arm in enumerate(m.columns):
  b=sub[sub.arm==arm]
  assert len(b)==3*len(m)
  lo,hi=np.quantile(res[:,i],[.025,.975])
  d=res[:,i]-res[:,m.columns.get_loc('baseline_distance')]
  dl,dh=np.quantile(d,[.025,.975])
  lines.append([label,arm,len(m),len(b),b.both.sum(),b.both.mean(),lo,hi,(m[arm]==1).sum(),(m[arm]==0).sum(),b.changed.sum(),b.correct_count.sum(),len(b)*2,b.feasible.sum(),b.false_positive.sum(),b.false_reject.sum(),b.wrong_pair_when_feasible.sum(),100*(m[arm]-m.baseline_distance).mean(),dl*100,dh*100])
out=pd.DataFrame(lines,columns='subset arm units unit_runs both_correct fraction lo95 hi95 all_runs_correct no_runs_correct changed decisions_correct total_decisions eligible_decisions false_positives false_rejections wrong_choice diff_vs_baseline_distance_pp diff_lo95_pp diff_hi95_pp'.split())
out.to_csv('summary.csv',index=False,float_format='%.6f')
print(out[(out.arm=='linked_distance') & (out.subset.isin(['All','Change','Stable','Stable positive','Stable negative','Newly eligible','Choice changes','No longer eligible']))][['subset','units','both_correct','fraction','lo95','hi95','diff_vs_baseline_distance_pp','diff_lo95_pp','diff_hi95_pp']].round(3).to_string(index=False))
per=q.groupby(['model','seed','group']).both.agg(['sum','size'])
per.to_csv('pilot_by_run.csv')
by=p.groupby(['arm','group','seed']).both.agg(['sum','size'])
by.to_csv('by_run.csv')
