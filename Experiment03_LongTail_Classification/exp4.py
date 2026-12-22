import numpy as np, warnings, time, pickle; warnings.filterwarnings('ignore')
exec(open('exp1.py').read().split("res={}")[0])
def shift(X,dy,dx):
    return np.roll(np.roll(X,dy,1),dx,2)
def augset(Xs,ys,mode):
    L=[Xs];Y=[ys]
    L.append(Xs[:,:,::-1]);Y.append(ys)
    if mode=='shift':
        for dy,dx in [(2,0),(-2,0),(0,2),(0,-2)]:
            for fl in [0,1]:
                Z=shift(Xs,dy,dx); Z=Z[:,:,::-1] if fl else Z
                L.append(Z);Y.append(ys)
    return np.concatenate(L),np.concatenate(Y)
def evalp(name,P):
    f=[f1_score(y[va],P[i].argmax(1),average='macro') for i,(tr,va) in enumerate(cv)]
    a=[accuracy_score(y[va],P[i].argmax(1)) for i,(tr,va) in enumerate(cv)]
    print(f'{name:40s} macroF1={np.mean(f):.3f}±{np.std(f):.3f} acc={np.mean(a):.3f}',flush=True)
    return np.mean(f),np.mean(a)
PK={};PH={};PKs={}
t=time.time()
for i,(tr,va) in enumerate(cv):
    # KM, flip aug
    Xa,ya=augset(X[tr],y[tr],'flip')
    km=KMeansFeat(k=200,p=6,n_per_img=30).fit(Xa)
    Fa=km.transform(Xa);Fv=km.transform(X[va]);sc=StandardScaler().fit(Fa)
    PK[i]=LogisticRegression(C=0.01,max_iter=500,class_weight='balanced').fit(sc.transform(Fa),ya).predict_proba(sc.transform(Fv))
    # HC LR, flip aug
    Ha=f_hc(Xa);Hv=f_hc(X[va]);sc2=StandardScaler().fit(Ha)
    PH[i]=LogisticRegression(C=0.01,max_iter=500,class_weight='balanced').fit(sc2.transform(Ha),ya).predict_proba(sc2.transform(Hv))
    # KM shift aug
    Xs,ys=augset(X[tr],y[tr],'shift')
    Fs=km.transform(Xs);sc3=StandardScaler().fit(Fs)
    PKs[i]=LogisticRegression(C=0.01,max_iter=500,class_weight='balanced').fit(sc3.transform(Fs),ys).predict_proba(sc3.transform(Fv))
    print('fold',i,time.time()-t,flush=True)
pickle.dump((PK,PH,PKs),open('p4.pkl','wb'))
r={}
r['KM']=evalp('KM flip',PK); r['HC']=evalp('HC-LR flip',PH); r['KMs']=evalp('KM shift-aug',PKs)
r['ens1']=evalp('ens KM+HC',{i:PK[i]+PH[i] for i in PK})
r['ens2']=evalp('ens KMshift+HC',{i:PKs[i]+PH[i] for i in PK})
r['ens3']=evalp('ens KM+KMshift+HC',{i:PK[i]+PKs[i]+PH[i] for i in PK})
r['ens4']=evalp('ens 2KM+HC',{i:PKs[i]+PK[i]+0.5*PH[i] for i in PK})
pickle.dump(r,open('r4.pkl','wb'))
