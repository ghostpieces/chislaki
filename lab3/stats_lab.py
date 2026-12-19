import numpy as np
import pandas as pd
from pathlib import Path
out=Path('results')
out.mkdir(exist_ok=True)
cols=['sepal_length','sepal_width','petal_length','petal_width']
try:
    from sklearn.datasets import load_iris
    iris=load_iris(as_frame=True)
    df=iris.data.copy()
    df.columns=cols
    df['species']=iris.target_names[iris.target.to_numpy()]
except ImportError:
    df=pd.read_csv('iris.csv',skiprows=1,names=cols+['species'])
    df['species']=df.species.map(dict(enumerate(['setosa','versicolor','virginica'])))
print(df.head(),df.shape,df.dtypes,df.isna().sum(),df.species.value_counts())
df.to_csv(out/'flowers.csv',index=False)
rng=np.random.default_rng(67)
a=rng.normal(size=1000)
b=rng.uniform(-3,3,1000)
c=np.r_[rng.normal(-2,.5,500),rng.normal(2,.5,500)]
rng.shuffle(c)
s=pd.DataFrame(dict(A=a,B=b,C=c))
s.to_csv(out/'samples.csv',index=False)
print(np.sort(a)[np.r_[0:5,-5:0]])
def summary(d):
    t=d.describe().T
    t['R']=t['max']-t['min']
    t['IQR']=t['75%']-t['25%']
    return t
tab=pd.concat([summary(s),summary(df[cols])])
tab.to_csv(out/'summary.csv')
g=df.groupby('species').petal_length
group=g.describe()
group['IQR']=group['75%']-group['25%']
group['le4']=g.apply(lambda x:(x<=4).sum())
group['fraction']=group.le4/group['count']
group.to_csv(out/'groups.csv')
r=df[cols].corr()
r.to_csv(out/'corr.csv')
print(tab.round(4).to_string(),group.to_string(),r, r.where(np.triu(np.ones(r.shape),1).astype(bool)).abs().stack().idxmax())
x=g.get_group('setosa').to_numpy()
z=rng.choice(x,(1000,len(x)))
boot=pd.DataFrame(dict(mean=z.mean(1),median=np.median(z,axis=1)))
boot.to_csv(out/'bootstrap.csv',index=False)
print(boot.describe(),boot['median'].value_counts())
assert df.shape==(150,5) and group.le4.tolist()==[50,16,0]
