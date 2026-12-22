import numpy as np, time, json, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from feats import *
d=np.load('data.npz',allow_pickle=True); X,y=d['X'],d['y']
cv=list(RepeatedStratifiedKFold(n_splits=4,n_repeats=2,random_state=0).split(X,y))
def cvrun(name,F,make,aug=False,Xraw=None):
    t=time.time(); f1s=[];accs=[]; pc=np.zeros(10)
    for tr,va in cv:
        Ftr,ytr=F[tr],y[tr]
        if aug:
            Ff=augF[tr]; Ftr=np.vstack([Ftr,Ff]); ytr=np.concatenate([ytr,y[tr]])
        m=make().fit(Ftr,ytr); p=m.predict(F[va])
        f1s.append(f1_score(y[va],p,average='macro')); accs.append(accuracy_score(y[va],p))
        pc+=precision_recall_fscore_support(y[va],p,labels=range(10),zero_division=0)[2]
    print(f'{name:40s} macroF1={np.mean(f1s):.3f}±{np.std(f1s):.3f} acc={np.mean(accs):.3f}  ({time.time()-t:.0f}s)',flush=True)
    return np.mean(f1s),np.mean(accs),pc/len(cv)
from sklearn.pipeline import make_pipeline
res={}
Fp=f_pix(X)
res['v0']=cvrun('V0 pixels+LR',Fp,lambda:make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=300)))
t=time.time();Fh=f_hc(X);print('feat time',time.time()-t)
res['v1']=cvrun('V1 HOG+color+SVM',Fh,lambda:make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')))
res['v2']=cvrun('V2 +class_weight',Fh,lambda:make_pipeline(StandardScaler(),SVC(C=10,gamma='scale',class_weight='balanced')))
augF=f_hc(X[:,:,::-1])
res['v3']=cvrun('V3 +flip aug',Fh,lambda:make_pipeline(StandardScaler(),SVC(C=10,gamma='scale',class_weight='balanced')),aug=True)
import pickle; pickle.dump(res,open('res1.pkl','wb'))
