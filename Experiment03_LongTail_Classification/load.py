import numpy as np, pandas as pd
from PIL import Image
def load(split):
    if split=='train':
        df=pd.read_csv('pkg/train.csv')
    else:
        df=pd.read_csv('pkg/sample_submission.csv')
    X=np.stack([np.array(Image.open(f'pkg/{split}/{i}.png').convert('RGB')) for i in df.image_id])
    return df,X
if __name__=='__main__':
    df,X=load('train'); print(X.shape,X.dtype,X.mean((0,1,2)))
    dt,Xt=load('test'); print(Xt.shape)
    np.savez('data.npz',X=X,y=df.label.values,Xt=Xt,ids=dt.image_id.values)
