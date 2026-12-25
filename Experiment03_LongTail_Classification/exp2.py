import numpy as np, warnings; warnings.filterwarnings('ignore')
exec(open('exp1.py').read().split("res={}")[0])
Fh=f_hc(X); augF=f_hc(X[:,:,::-1])
for C in [1,3]:
  for cw in [None,'balanced']:
    cvrun(f'SVC C={C} cw={cw} aug',Fh,lambda:make_pipeline(StandardScaler(),SVC(C=C,gamma='scale',class_weight=cw)),aug=True)
for C in [0.01,0.05]:
  for cw in [None,'balanced']:
    cvrun(f'LR C={C} cw={cw} aug',Fh,lambda:make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=500,class_weight=cw)),aug=True)
