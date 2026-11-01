#!/usr/bin/env python3
"""Sleep-EDFx training"""
import sys,os,pickle,time,argparse,glob
import numpy as np,torch,torch.nn as nn,mne
from torch.utils.data import DataLoader,TensorDataset
D="/data2/ylhan2026/09_Benchmark_EEGDenoise/data/sleep/sleep-edfx/sleep-cassette"
S="/data2/ylhan2026/09_Benchmark_EEGDenoise/classifiers/trained_models/sleep"
def load_subj(f):
    raw=mne.io.read_raw_edf(f,preload=True,verbose=False)
    eeg=raw.get_data(picks=['EEG Fpz-Cz','EEG Pz-Oz']).astype(np.float64)
    sfreq=raw.info['sfreq']
    eeg=mne.filter.resample(eeg,down=sfreq/256.0,verbose=False).astype(np.float32) if abs(sfreq-256)>1 else eeg.astype(np.float32)
    hp=f.replace("-PSG.edf","-Hypnogram.edf")
    if not os.path.exists(hp):return None,None
    rh=mne.io.read_raw_edf(hp,preload=True,verbose=False);anns=rh.annotations
    sm={'Sleep stage W':0,'Sleep stage 1':1,'Sleep stage 2':2,'Sleep stage 3':3,'Sleep stage 4':3,'Sleep stage R':4}
    ws=512;nT=eeg.shape[1];nW=nT//ws;lbs=np.full(nW,-1,dtype=np.int64)
    for a in anns:
        s=sm.get(a['description'],-1)
        if s<0:continue
        sw=int(a['onset']*256/ws);ew=int((a['onset']+a['duration'])*256/ws)
        sw=max(0,sw);ew=min(nW,ew);lbs[sw:ew]=s
    v=np.where(lbs>=0)[0]
    if len(v)==0:return None,None
    X=np.stack([eeg[:,w*ws:(w+1)*ws] for w in v],0);y=lbs[v]
    return X.astype(np.float32),y.astype(np.int64)
class C2(nn.Conv2d):
    def __init__(s,*a,mn=1,**k):s.mn=mn;super().__init__(*a,**k)
    def forward(s,x):s.weight.data=torch.renorm(s.weight.data,p=2,dim=0,maxnorm=s.mn);return super().forward(x)
def enet(nC,nT,nCls,F1=8,D=2,C1=128):
    F2=D*F1
    b1=nn.Sequential(nn.Conv2d(1,F1,(1,C1),padding=(0,C1//2),bias=False),nn.BatchNorm2d(F1),
        C2(F1,F2,(nC,1),bias=False,groups=F1),nn.BatchNorm2d(F2),nn.ELU(),nn.AvgPool2d((1,4),4),nn.Dropout(0.25))
    b2=nn.Sequential(nn.Conv2d(F2,F2,(1,22),padding=(0,11),bias=False,groups=F2),nn.Conv2d(F2,F2,(1,1),bias=False),
        nn.BatchNorm2d(F2),nn.ELU(),nn.AvgPool2d((1,8),8),nn.Dropout(0.25))
    with torch.no_grad():fs=b2(b1(torch.rand(1,1,nC,nT))).shape[2:]
    return nn.Sequential(b1,b2,nn.Conv2d(F2,nCls,(1,fs[1])),nn.Flatten(1))
M={"EEGNetRef":enet}
def train_one(mn,dev):
    files=sorted(glob.glob(os.path.join(D,"*PSG.edf")))
    print(f"Found {len(files)} PSG files",flush=True)
    accs,sts=[],[]
    for fold in range(3):
        tf=files[fold*2:(fold+1)*2];rf=[f for f in files if f not in tf][:5]
        print(f"Fold{fold}: load {len(rf)} train + {len(tf)} test...",flush=True)
        Xtl,ytl,Xel,yel=[],[],[],[]
        for f in rf:
            X,y=load_subj(f)
            if X is not None and len(X)>0:Xtl.append(X);ytl.append(y)
        for f in tf:
            X,y=load_subj(f)
            if X is not None and len(X)>0:Xel.append(X);yel.append(y)
        if not Xtl or not Xel:continue
        Xt=np.concatenate(Xtl,0);yt=np.concatenate(ytl,0);Xe=np.concatenate(Xel,0);ye=np.concatenate(yel,0)
        if len(Xt)>5000:
            idx=np.random.RandomState(42+fold).choice(len(Xt),5000,replace=False);Xt,yt=Xt[idx],yt[idx]
        nC,nT,nCls=Xt.shape[1],Xt.shape[2],len(np.unique(yt))
        print(f"Xt{Xt.shape} nCls={nCls}",flush=True)
        try:
            m=M[mn](nC,nT,nCls).to(dev)
            Xtt=torch.from_numpy(Xt).float().unsqueeze(1);ytt=torch.from_numpy(yt).long()
            dl=DataLoader(TensorDataset(Xtt,ytt),batch_size=64,shuffle=True)
            opt=torch.optim.Adam(m.parameters(),lr=1e-3);crit=nn.CrossEntropyLoss();m.train()
            for ep in range(30):
                for bx,by in dl:bx,by=bx.to(dev),by.to(dev);opt.zero_grad();crit(m(bx),by).backward();opt.step()
            m.eval()
            with torch.no_grad():
                pred=m(torch.from_numpy(Xe).float().unsqueeze(1).to(dev))
                if pred.dim()>2:pred=pred.squeeze(2)
                pred=pred.argmax(1).cpu().numpy()
            acc=float(np.mean(pred==ye));accs.append(acc)
            sts.append({k:v.cpu().clone() for k,v in m.state_dict().items()})
            print(f"Acc={acc:.4f}",flush=True)
        except Exception as e:print(f"ERR {e}",flush=True)
        del m,Xt,yt,Xe,ye;torch.cuda.empty_cache()
    os.makedirs(S,exist_ok=True)
    with open(os.path.join(S,f"{mn}.pkl"),"wb") as f:pickle.dump({"states":sts,"accs":accs},f)
    print(f"AVG: {np.mean(accs):.4f}" if accs else "NO FOLDS",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("gpu",nargs="?",default="2");a=p.parse_args()
    dev=torch.device(f"cuda:{a.gpu}")
    print(f"Sleep GPU{a.gpu}",flush=True)
    train_one("EEGNetRef",dev)
    print("DONE",flush=True)
