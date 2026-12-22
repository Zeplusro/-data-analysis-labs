import numpy as np, pandas as pd, pickle, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from sklearn.metrics import confusion_matrix
exec(open('exp1.py').read().split("res={}")[0])
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK-Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name(); plt.rcParams['axes.unicode_minus']=False
cn=['飞机','汽车','鸟','猫','鹿','狗','青蛙','马','船','卡车']
Xt=d['Xt']; ids=d['ids']; prior=np.bincount(y)/len(y)
# ---- final fit on all training data ----
Xa=np.concatenate([X,X[:,:,::-1]]); ya=np.concatenate([y,y])
km=KMeansFeat(k=200,p=6,n_per_img=30).fit(Xa)
Fa=km.transform(Xa);Ft=km.transform(Xt);sc=StandardScaler().fit(Fa)
Pk=LogisticRegression(C=0.01,max_iter=500,class_weight='balanced').fit(sc.transform(Fa),ya).predict_proba(sc.transform(Ft))
Ha=f_hc(Xa);Ht=f_hc(Xt);sc2=StandardScaler().fit(Ha)
Ph=LogisticRegression(C=0.01,max_iter=500,class_weight='balanced').fit(sc2.transform(Ha),ya).predict_proba(sc2.transform(Ht))
pred=((Pk+Ph)/prior**0.25).argmax(1)
sub=pd.read_csv('pkg/sample_submission.csv'); assert (sub.image_id.values==ids).all()
sub['label']=pred; sub.to_csv('out/submission.csv',index=False,lineterminator='\r\n')
print('test pred dist',np.bincount(pred,minlength=10),'train prior*378',np.round(prior*378).astype(int))
# ---- OOF confusion for final config ----
PK,PH,PKs=pickle.load(open('p4.pkl','rb'))
yt=[];yp=[]
for i,(tr,va) in enumerate(cv):
    yt+=list(y[va]); yp+=list(((PK[i]+PH[i])/prior**0.25).argmax(1))
cm=confusion_matrix(yt,yp,labels=range(10))
pc=precision_recall_fscore_support(yt,yp,labels=range(10),zero_division=0)
print('per-class P',np.round(pc[0],2)); print('R',np.round(pc[1],2)); print('F1',np.round(pc[2],2))
pickle.dump((cm,pc),open('cm.pkl','wb'))
# ---- figures ----
cnt=np.bincount(y)
fig,ax=plt.subplots(figsize=(6.4,3.0)); o=np.argsort(-cnt)
b=ax.bar([cn[i] for i in o],cnt[o],color='#4C78A8')
for r,v in zip(b,cnt[o]): ax.text(r.get_x()+r.get_width()/2,v+1,str(v),ha='center',fontsize=9)
ax.set_ylabel('训练图片数'); ax.set_title('训练集类别分布(最多100,最少8,比例12.5:1)'); plt.tight_layout(); plt.savefig('fig/dist.png',dpi=200); plt.close()
fig,axs=plt.subplots(10,8,figsize=(6.4,8))
rng=np.random.default_rng(1)
for c in range(10):
    idx=np.where(y==c)[0]; sel=rng.choice(idx,min(8,len(idx)),replace=False)
    for j in range(8):
        a=axs[c,j]; a.axis('off')
        if j<len(sel): a.imshow(X[sel[j]])
    axs[c,0].text(-0.15,0.5,cn[c],transform=axs[c,0].transAxes,ha='right',va='center',fontsize=9)
plt.subplots_adjust(left=0.1,right=0.99,top=0.99,bottom=0.01,wspace=0.05,hspace=0.05); plt.savefig('fig/samples.png',dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(4.6,4.0)); cmn=cm/cm.sum(1,keepdims=True)
im=ax.imshow(cmn,cmap='Blues',vmin=0,vmax=1); ax.set_xticks(range(10));ax.set_yticks(range(10))
ax.set_xticklabels(cn,rotation=60,fontsize=8);ax.set_yticklabels(cn,fontsize=8)
for i in range(10):
    for j in range(10): ax.text(j,i,f'{cmn[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if cmn[i,j]>0.5 else 'black')
ax.set_xlabel('预测');ax.set_ylabel('真实');ax.set_title('最终模型交叉验证混淆矩阵(行归一化)',fontsize=9); plt.tight_layout(); plt.savefig('fig/cm.png',dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(6.4,3.0)); x=np.arange(10)
ax.bar(x-0.2,pc[2],0.4,label='F1',color='#4C78A8'); ax.bar(x+0.2,pc[1],0.4,label='召回率',color='#F58518')
ax.set_xticks(x);ax.set_xticklabels([f'{cn[i]}\n({cnt[i]})' for i in range(10)],fontsize=8); ax.legend(); ax.set_title('最终模型各类别 F1 / 召回率(交叉验证,括号内为训练张数)',fontsize=10)
plt.tight_layout(); plt.savefig('fig/perclass.png',dpi=200); plt.close()
vers=['V0\n像素+LR','V1\nHOG+颜色\nSVM','V2\n+翻转增强\n+类别权重','V3\n调小C','V4\nk-means\n特征','V5\n集成+先验\n校正']
mf=[0.239,0.181,0.231,0.260,0.417,0.421]; ac=[0.405,0.422,0.471,0.492,0.546,0.557]
fig,ax=plt.subplots(figsize=(6.4,3.2)); x=np.arange(6)
ax.bar(x-0.2,mf,0.4,label='Macro-F1',color='#4C78A8'); ax.bar(x+0.2,ac,0.4,label='准确率',color='#B0B0B0')
for i in range(6): ax.text(x[i]-0.2,mf[i]+0.01,f'{mf[i]:.3f}',ha='center',fontsize=8)
ax.set_xticks(x);ax.set_xticklabels(vers,fontsize=7.5);ax.legend(loc='upper left');ax.set_title('各版本交叉验证成绩(4折×2次重复)'); plt.tight_layout(); plt.savefig('fig/versions.png',dpi=200); plt.close()
