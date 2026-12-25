import numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
exec(open('exp1.py').read().split("res={}")[0])
PK,PH,PKs=pickle.load(open('p4.pkl','rb'))
prior=np.bincount(y)/len(y)
def ev(P,a):
    f=[];ac=[];pc=np.zeros(10)
    for i,(tr,va) in enumerate(cv):
        Q=P[i]/prior**a; p=Q.argmax(1)
        f.append(f1_score(y[va],p,average='macro'));ac.append(accuracy_score(y[va],p))
        pc+=precision_recall_fscore_support(y[va],p,labels=range(10),zero_division=0)[2]
    return np.mean(f),np.std(f),np.mean(ac),pc/len(cv)
cands={'KM':PK,'ens KM+HC':{i:PK[i]+PH[i] for i in PK},'ens KM+KMs+HC':{i:PK[i]+PKs[i]+PH[i] for i in PK}}
out={}
for n,P in cands.items():
    for a in [0,0.25,0.5,0.75,1.0]:
        f,s,ac,pc=ev(P,a); out[(n,a)]=(f,s,ac,pc)
        print(f'{n:16s} alpha={a:.2f} macroF1={f:.3f}±{s:.3f} acc={ac:.3f}')
pickle.dump(out,open('r5.pkl','wb'))
