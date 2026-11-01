#!/usr/bin/env python3
"""Self-contained MI-BCI training. Absolute paths."""
import sys, os, pickle, time, argparse
import numpy as np, scipy.io as sio, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

DATA_DIR = "/data2/ylhan2026/09_Benchmark_EEGDenoise/data/motor_imagery/BCIC_2a"
SAVE_DIR = "/data2/ylhan2026/09_Benchmark_EEGDenoise/classifiers/trained_models/mi_bci"

class Loader:
    def __init__(s): s.d = Path(DATA_DIR)
    def subs(s): return sorted([x.name for x in s.d.iterdir() if x.is_dir() and x.name.startswith("A")])
    def load(s, subj, ses="both"):
        xl, yl = [], []
        for sn in (["training"] if ses=="train" else ["evaluation"] if ses=="eval" else ["training","evaluation"]):
            m = sio.loadmat(str(s.d/subj/f"{sn}.mat"))
            xl.append(np.transpose(m["EEG_data"],(2,0,1)).astype(np.float32))
            yl.append(m["label"].squeeze(-1).astype(np.int64)-1)
        return np.concatenate(xl,0), np.concatenate(yl,0)
    def loso(s):
        for ts in s.subs():
            tr = [x for x in s.subs() if x!=ts]
            Xt = np.concatenate([s.load(x,"both")[0] for x in tr],0)
            yt = np.concatenate([s.load(x,"both")[1] for x in tr],0)
            Xe, ye = s.load(ts,"both")
            yield tr, ts, Xt, yt, Xe, ye

class C2dC(nn.Conv2d):
    def __init__(s,*a,max_norm=1,**k):s.max_norm=max_norm;super().__init__(*a,**k)
    def forward(s,x):s.weight.data=torch.renorm(s.weight.data,p=2,dim=0,maxnorm=s.max_norm);return super().forward(x)

def eegnet(nCh,nT,nCls,F1=8,D=2,C1=128):
    F2=D*F1
    b1=nn.Sequential(nn.Conv2d(1,F1,(1,C1),padding=(0,C1//2),bias=False),nn.BatchNorm2d(F1),
        C2dC(F1,F2,(nCh,1),bias=False,groups=F1),nn.BatchNorm2d(F2),nn.ELU(),nn.AvgPool2d((1,4),4),nn.Dropout(0.25))
    b2=nn.Sequential(nn.Conv2d(F2,F2,(1,22),padding=(0,11),bias=False,groups=F2),nn.Conv2d(F2,F2,(1,1),bias=False),
        nn.BatchNorm2d(F2),nn.ELU(),nn.AvgPool2d((1,8),8),nn.Dropout(0.25))
    with torch.no_grad():fs=b2(b1(torch.rand(1,1,nCh,nT))).shape[2:]
    return nn.Sequential(b1,b2,nn.Conv2d(F2,nCls,(1,fs[1])),nn.Flatten(1))

def deepconv(nCh,nT,nCls):
    m=nn.Sequential(nn.Conv2d(1,25,(1,10),bias=False),nn.Conv2d(25,25,(nCh,1),bias=False),
        nn.BatchNorm2d(25),nn.ELU(),nn.AvgPool2d((1,3),3),nn.Dropout(0.5),
        nn.Conv2d(25,50,(1,10),bias=False),nn.BatchNorm2d(50),nn.ELU(),nn.AvgPool2d((1,3),3),nn.Dropout(0.5),
        nn.Conv2d(50,100,(1,10),bias=False),nn.BatchNorm2d(100),nn.ELU(),nn.AvgPool2d((1,3),3),nn.Dropout(0.5),
        nn.Conv2d(100,200,(1,10),bias=False),nn.BatchNorm2d(200),nn.ELU(),nn.AvgPool2d((1,3),3),nn.Dropout(0.5))
    with torch.no_grad():fs=m(torch.rand(1,1,nCh,nT)).shape;fc_in=fs[1]*fs[2]*fs[3]
    m.add_module("flatten",nn.Flatten());m.add_module("fc",nn.Linear(fc_in,nCls))
    return m

MODELS={"EEGNetRef":eegnet,"DeepConvNet":deepconv}

def train(model_name,device):
    loader=Loader();splits=list(loader.loso());accs,states=[],[]
    for fi,(_,_,Xt,yt,Xe,ye) in enumerate(splits):
        if fi>=9:break
        if len(Xt)>8000:
            idx=np.random.RandomState(42+fi).choice(len(Xt),8000,replace=False);Xt,yt=Xt[idx],yt[idx]
        if len(Xe)>3000:
            idx=np.random.RandomState(99+fi).choice(len(Xe),3000,replace=False);Xe,ye=Xe[idx],ye[idx]
        nCls,nCh,nT=len(np.unique(yt)),Xt.shape[1],Xt.shape[2]
        try:
            m=MODELS[model_name](nCh,nT,nCls).to(device)
            Xtt=torch.from_numpy(Xt).float().unsqueeze(1);ytt=torch.from_numpy(yt).long()
            dl=DataLoader(TensorDataset(Xtt,ytt),batch_size=256,shuffle=True)
            opt=torch.optim.Adam(m.parameters(),lr=1e-3);crit=nn.CrossEntropyLoss();m.train()
            for ep in range(80):
                for bx,by in dl:bx,by=bx.to(device),by.to(device);opt.zero_grad();crit(m(bx),by).backward();opt.step()
            m.eval()
            with torch.no_grad():
                pred=m(torch.from_numpy(Xe).float().unsqueeze(1).to(device))
                if pred.dim()>2:pred=pred.squeeze(2)
                pred=pred.argmax(1).cpu().numpy()
            acc=float(np.mean(pred==ye));accs.append(acc)
            states.append({k:v.cpu().clone() for k,v in m.state_dict().items()})
            print(f"  Fold{fi}: {acc:.4f}",flush=True)
        except Exception as e:print(f"  Fold{fi}: ERROR {e}",flush=True);import traceback;traceback.print_exc()
        del m;torch.cuda.empty_cache()
    os.makedirs(SAVE_DIR,exist_ok=True)
    fn=os.path.join(SAVE_DIR,f"{model_name}.pkl")
    with open(fn,"wb") as f:pickle.dump({"states":states,"accs":accs},f)
    mean_a=np.mean(accs) if accs else 0
    print(f"  AVG: {mean_a:.4f} +- {np.std(accs):.4f} -> {fn}",flush=True)
    return accs

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("gpu",nargs="?",default="0");a=p.parse_args()
    device=torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, Data: {DATA_DIR}",flush=True)
    for m in ["EEGNetRef","DeepConvNet"]:train(m,device)
    print("DONE",flush=True)
