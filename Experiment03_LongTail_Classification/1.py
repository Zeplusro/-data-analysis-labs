import numpy as np, pandas as pd, warnings, time
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score, accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import MiniBatchKMeans
from skimage.feature import hog
from skimage.color import rgb2hsv, rgb2gray

warnings.filterwarnings('ignore')

print("1. 正在读取图片和数据 (可能需要1-2分钟)...")
# 读取训练集
df_train = pd.read_csv('train.csv')
X_train = np.stack([np.array(Image.open(f'train/{i}.png').convert('RGB')) for i in df_train.image_id])
y_train = df_train.label.values

# 读取测试集
df_test = pd.read_csv('sample_submission.csv')
X_test = np.stack([np.array(Image.open(f'test/{i}.png').convert('RGB')) for i in df_test.image_id])

# ==== 特征提取函数 ====
def f_hog(X):
    out=[]
    for im in X:
        g=rgb2gray(im)
        out.append(hog(g,orientations=9,pixels_per_cell=(4,4),cells_per_block=(2,2),block_norm='L2-Hys'))
    return np.array(out)

def f_color(X):
    out=[]
    for im in X:
        hsv=rgb2hsv(im)
        h=[]
        for gy in range(2):
            for gx in range(2):
                p=hsv[gy*16:(gy+1)*16,gx*16:(gx+1)*16].reshape(-1,3)
                for c,b in enumerate([8,4,4]):
                    hh,_=np.histogram(p[:,c],bins=b,range=(0,1)); h.append(hh/len(p))
        h.append(im.reshape(-1,3).mean(0)/255); h.append(im.reshape(-1,3).std(0)/255)
        out.append(np.concatenate(h))
    return np.array(out)

def f_hc(X):
    return np.hstack([f_hog(X), 2.0*f_color(X)])

# ==== K-Means 特征学习类 ====
def extract_patches(X, n_per_img, rng, p=6):
    P=[]
    for im in X:
        for _ in range(n_per_img):
            y,x=rng.integers(0,32-p+1,2)
            P.append(im[y:y+p,x:x+p].reshape(-1))
    return np.array(P,dtype=np.float64)

def normalize_patches(P):
    P=P-P.mean(1,keepdims=True)
    P=P/np.sqrt(P.var(1,keepdims=True)+10)
    return P

class KMeansFeat:
    def __init__(self,k=200,p=6,stride=1,seed=0,n_per_img=20):
        self.k,self.p,self.stride,self.seed,self.n=k,p,stride,seed,n_per_img
    def fit(self,X):
        rng=np.random.default_rng(self.seed)
        P=normalize_patches(extract_patches(X,self.n,rng,self.p))
        self.mu=P.mean(0)
        Pc=P-self.mu
        U,S,Vt=np.linalg.svd(np.cov(Pc.T)); self.W=U@np.diag(1/np.sqrt(S+0.1))@U.T
        Pw=Pc@self.W
        km=MiniBatchKMeans(self.k,random_state=self.seed,n_init=3,batch_size=512,max_iter=100).fit(Pw)
        self.C=km.cluster_centers_
        return self
    def transform(self,X):
        p=self.p; n=len(X); out=[]
        for im in X:
            im=im.astype(np.float64)
            idx=[(y,x) for y in range(0,32-p+1,self.stride) for x in range(0,32-p+1,self.stride)]
            P=np.array([im[y:y+p, x:x+p].reshape(-1) for y,x in idx])
            P=normalize_patches(P); P=(P-self.mu)@self.W
            d=((P**2).sum(1,keepdims=True)-2*P@self.C.T+(self.C**2).sum(1)[None])
            d=np.sqrt(np.maximum(d,0)); mu=d.mean(1,keepdims=True)
            f=np.maximum(0,mu-d) 
            g=int(np.sqrt(len(idx))); f=f.reshape(g,g,-1)
            h=g//2
            q=[f[:h,:h].sum((0,1)),f[:h,h:].sum((0,1)),f[h:,:h].sum((0,1)),f[h:,h:].sum((0,1))]
            out.append(np.concatenate(q))
        return np.array(out)

# ==== 训练最终模型并预测 ====
print("2. 正在训练模型并预测测试集...")
Xa=np.concatenate([X_train,X_train[:,:,::-1]]); ya=np.concatenate([y_train,y_train])
prior=np.bincount(y_train)/len(y_train)

# K-Means 特征
print(" - 提取 K-Means 特征...")
km=KMeansFeat(k=200,p=6,n_per_img=30).fit(Xa)
Fa=km.transform(Xa); Ft=km.transform(X_test); sc=StandardScaler().fit(Fa)
Pk=LogisticRegression(C=0.01,max_iter=500,class_weight='balanced').fit(sc.transform(Fa),ya).predict_proba(sc.transform(Ft))

# HOG + 颜色特征
print(" - 提取 HOG 和 颜色特征...")
Ha=f_hc(Xa); Ht=f_hc(X_test); sc2=StandardScaler().fit(Ha)
Ph=LogisticRegression(C=0.01,max_iter=500,class_weight='balanced').fit(sc2.transform(Ha),ya).predict_proba(sc2.transform(Ht))

# 集成 + 先验校正
pred=((Pk+Ph)/prior**0.25).argmax(1)

# 生成提交文件
df_test['label']=pred
df_test.to_csv('submission_final.csv',index=False,lineterminator='\r\n')
print("3. 成功生成 submission_final.csv！")

# ==== 画图与报告数据 (快速跑一次交叉验证) ====
print("4. 正在计算交叉验证分数并画图 (请稍等)...")
cv=list(RepeatedStratifiedKFold(n_splits=4,n_repeats=1,random_state=0).split(X_train,y_train))
yt=[];yp=[]
for tr,va in cv:
    X_tr_aug=np.concatenate([X_train[tr],X_train[tr][:,:,::-1]]); y_tr_aug=np.concatenate([y_train[tr],y_train[tr]])
    km_cv=KMeansFeat(k=200,p=6,n_per_img=15).fit(X_tr_aug)
    F_tr=km_cv.transform(X_tr_aug); F_va=km_cv.transform(X_train[va])
    sc_cv=StandardScaler().fit(F_tr)
    m=LogisticRegression(C=0.01,max_iter=500,class_weight='balanced').fit(sc_cv.transform(F_tr),y_tr_aug)
    p=m.predict_proba(sc_cv.transform(F_va))
    preds=(p/prior**0.25).argmax(1)
    yt+=list(y_train[va]); yp+=list(preds)

cm=confusion_matrix(yt,yp,labels=range(10))
pc=precision_recall_fscore_support(yt,yp,labels=range(10),zero_division=0)

# 尝试找中文字体，找不到就用英文
try:
    fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f or 'SimHei' in f or 'Microsoft YaHei' in f][0]
    fm.fontManager.addfont(fp)
    plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
except:
    plt.rcParams['font.family']='sans-serif'

cn=['airplane','auto','bird','cat','deer','dog','frog','horse','ship','truck']

# 画图 1：类别分布
cnt=np.bincount(y_train)
fig,ax=plt.subplots(figsize=(6.4,3.0))
b=ax.bar(cn,cnt,color='#4C78A8')
for r,v in zip(b,cnt): ax.text(r.get_x()+r.get_width()/2,v+1,str(v),ha='center',fontsize=9)
ax.set_ylabel('Count'); ax.set_title('Class Distribution'); plt.tight_layout(); plt.savefig('dist.png'); plt.close()

# 画图 2：混淆矩阵
fig,ax=plt.subplots(figsize=(5,4)); cmn=cm/cm.sum(1,keepdims=True)
im=ax.imshow(cmn,cmap='Blues',vmin=0,vmax=1); ax.set_xticks(range(10));ax.set_yticks(range(10))
ax.set_xticklabels(cn,rotation=60,fontsize=8);ax.set_yticklabels(cn,fontsize=8)
for i in range(10):
    for j in range(10): ax.text(j,i,f'{cmn[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if cmn[i,j]>0.5 else 'black')
ax.set_xlabel('Pred');ax.set_ylabel('True');ax.set_title('Confusion Matrix'); plt.tight_layout(); plt.savefig('confusion_matrix.png'); plt.close()

print("全部搞定！生成了 submission_final.csv, dist.png, confusion_matrix.png")