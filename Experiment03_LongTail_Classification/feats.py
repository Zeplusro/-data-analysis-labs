import numpy as np
from skimage.feature import hog
from skimage.color import rgb2hsv, rgb2gray
from scipy.ndimage import uniform_filter

def f_pix(X):
    return (X.reshape(len(X),-1)/255.0)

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
        # global rgb mean/std
        h.append(im.reshape(-1,3).mean(0)/255); h.append(im.reshape(-1,3).std(0)/255)
        out.append(np.concatenate(h))
    return np.array(out)

def f_hc(X):
    return np.hstack([f_hog(X), 2.0*f_color(X)])

# ---- Coates & Ng style single-layer k-means feature learning ----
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
        from sklearn.cluster import MiniBatchKMeans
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
            P=np.array([im[y:x_+0 if False else y+p, x:x+p].reshape(-1) for y,x in idx])
            P=normalize_patches(P); P=(P-self.mu)@self.W
            d=((P**2).sum(1,keepdims=True)-2*P@self.C.T+(self.C**2).sum(1)[None])
            d=np.sqrt(np.maximum(d,0)); mu=d.mean(1,keepdims=True)
            f=np.maximum(0,mu-d)  # triangle activation
            g=int(np.sqrt(len(idx))); f=f.reshape(g,g,-1)
            h=g//2
            q=[f[:h,:h].sum((0,1)),f[:h,h:].sum((0,1)),f[h:,:h].sum((0,1)),f[h:,h:].sum((0,1))]
            out.append(np.concatenate(q))
        return np.array(out)
