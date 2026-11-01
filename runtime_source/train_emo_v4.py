#!/usr/bin/env python3
"""DEAP emotion — lazy fold loading, absolute paths."""
import sys,os,pickle,time,argparse,glob
import numpy as np,torch,torch.nn as nn
from torch.utils.data import DataLoader,TensorDataset
D="/data2/ylhan2026/09_Benchmark_EEGDenoise/data/emotion/DEAP/data_preprocessed_python"
S="/data2/ylhan2026/09_Benchmark_EEGDenoise/classifiers/trained_models/emotion"
class L:
    def __init__(s):s.files=sorted(glob.glob(os.path.join(D,"s*.dat")))
    def subs(s):return [os.path.basename(x).replace(".dat","") for x in s.files]
    def load(s,subj):
        with open(os.path.join(D,f"{subj}.dat"),"rb") as f:d=pickle.load(f,encoding="latin1")
        return d["data"][:,:32,384:].astype(np.float32),(d["labels"][:,0]>=5).astype(np.int64)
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
def dcn(nC,nT,nCls):
    m=nn.Sequential(nn.Conv2d(1,25,(1,10),bias=False),nn.Conv2d(25,25,(nC,1),bias=False),
        nn.BatchNorm2d(25),nn.ELU(),nn.AvgPool2d((1,3),3),nn.Dropout(0.5),
        nn.Conv2d(25,50,(1,10),bias=False),nn.BatchNorm2d(50),nn.ELU(),nn.AvgPool2d((1,3),3),nn.Dropout(0.5),
        nn.Conv2d(50,100,(1,10),bias=False),nn.BatchNorm2d(100),nn.ELU(),nn.AvgPool2d((1,3),3),nn.Dropout(0.5),
        nn.Conv2d(100,200,(1,10),bias=False),nn.BatchNorm2d(200),nn.ELU(),nn.AvgPool2d((1,3),3),nn.Dropout(0.5))
    with torch.no_grad():fs=m(torch.rand(1,1,nC,nT)).shape;fi=fs[1]*fs[2]*fs[3]
    m.add_module("fl",nn.Flatten());m.add_module("fc",nn.Linear(fi,nCls));return m
M={"EEGNetRef":enet,"DeepConvNet":dcn}
def train_one(mn,dev):
    l=L();subs=l.subs();accs,sts=[],[]
    for fi,ts in enumerate(subs):
        if fi>=10:break
        tr=[x for x in subs if x!=ts]
        print(f"  Fold{fi}: loading...",flush=True,end="")
        t0=time.time()
        Xt=np.concatenate([l.load(x)[0] for x in tr],0);yt=np.concatenate([l.load(x)[1] for x in tr],0)
        Xe,ye=l.load(ts)
        print(f" {time.time()-t0:.0f}s, Xt{Xt.shape}",flush=True)
        if len(Xt)>5000:
            idx=np.random.RandomState(42+fi).choice(len(Xt),5000,replace=False);Xt,yt=Xt[idx],yt[idx]
        if len(Xe)>2000:
            idx=np.random.RandomState(99+fi).choice(len(Xe),2000,replace=False);Xe,ye=Xe[idx],ye[idx]
        nC,nT,nCls=Xt.shape[1],Xt.shape[2],len(np.unique(yt))
        try:
            m=M[mn](nC,nT,nCls).to(dev)
            Xtt=torch.from_numpy(Xt).float().unsqueeze(1);ytt=torch.from_numpy(yt).long()
            dl=DataLoader(TensorDataset(Xtt,ytt),batch_size=128,shuffle=True)
            opt=torch.optim.Adam(m.parameters(),lr=1e-3);crit=nn.CrossEntropyLoss();m.train()
            t1=time.time()
            for ep in range(60):
                for bx,by in dl:bx,by=bx.to(dev),by.to(dev);opt.zero_grad();crit(m(bx),by).backward();opt.step()
            m.eval()
            with torch.no_grad():
                pred=m(torch.from_numpy(Xe).float().unsqueeze(1).to(dev))
                if pred.dim()>2:pred=pred.squeeze(2)
                pred=pred.argmax(1).cpu().numpy()
            acc=float(np.mean(pred==ye));accs.append(acc)
            sts.append({k:v.cpu().clone() for k,v in m.state_dict().items()})
            print(f"    Acc={acc:.4f} (train {time.time()-t1:.0f}s)",flush=True)
        except Exception as e:
            print(f"    ERR {e}",flush=True)
            import traceback;traceback.print_exc()
        del m,Xt,yt,Xe,ye;torch.cuda.empty_cache()
    os.makedirs(S,exist_ok=True)
    with open(os.path.join(S,f"{mn}.pkl"),"wb") as f:pickle.dump({"states":sts,"accs":accs},f)
    print(f"  AVG: {np.mean(accs):.4f}" if accs else "  NO FOLDS",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("gpu",nargs="?",default="1");a=p.parse_args()
    dev=torch.device(f"cuda:{a.gpu}")
    n=len(glob.glob(os.path.join(D,"s*.dat")))
    print(f"Emotion GPU{a.gpu} {n} subjects",flush=True)
    for m in ["EEGNetRef","DeepConvNet"]:train_one(m,dev)
    print("DONE",flush=True)
