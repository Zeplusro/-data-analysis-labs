import numpy as np, warnings, time; warnings.filterwarnings('ignore')
exec(open('exp1.py').read().split("res={}")[0])
from sklearn.svm import LinearSVC
def run_km(name,k,p,clf,aug=True,stride=1):
    t=time.time();f1s=[];accs=[]
    for tr,va in cv:
        Xtr=np.concatenate([X[tr],X[tr][:,:,::-1]]) if aug else X[tr]
        ytr=np.concatenate([y[tr],y[tr]]) if aug else y[tr]
        km=KMeansFeat(k=k,p=p,stride=stride,n_per_img=30).fit(Xtr)
        Ftr=km.transform(Xtr); Fva=km.transform(X[va])
        sc=StandardScaler().fit(Ftr); m=clf().fit(sc.transform(Ftr),ytr); pr=m.predict(sc.transform(Fva))
        f1s.append(f1_score(y[va],pr,average='macro')); accs.append(accuracy_score(y[va],pr))
    print(f'{name:40s} macroF1={np.mean(f1s):.3f}±{np.std(f1s):.3f} acc={np.mean(accs):.3f} ({time.time()-t:.0f}s)',flush=True)


print('--- grid')
for k in [200,400]:
  for C in [0.01,0.05]:
    run_km(f'KM k={k} p=6 LR bal C={C}',k,6,lambda:LogisticRegression(C=C,max_iter=500,class_weight='balanced'))
run_km('KM k=200 p=5 LR bal C=.01',200,5,lambda:LogisticRegression(C=0.01,max_iter=500,class_weight='balanced'))
run_km('KM k=200 p=6 LR NO-bal C=.01',200,6,lambda:LogisticRegression(C=0.01,max_iter=500))
