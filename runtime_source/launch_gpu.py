import subprocess,sys,os,time
BASE="/data2/ylhan2026/09_Benchmark_EEGDenoise"
PY=sys.executable

# GPU 0: Emotion DeepConvNet continuation
# GPU 2: Sleep EEGNetRef  
# GPU 3: train more classifiers

scripts={
    0: f"{BASE}/train_emo_v4.py",
    2: f"{BASE}/train_sleep.py",
}
for gpu,script in scripts.items():
    if os.path.exists(script):
        p=subprocess.Popen([PY,"-u",script,str(gpu)],cwd=BASE)
        print(f"GPU{gpu} PID={p.pid} script={script}")

# Also: launch epilepsy inline on GPU3
p3=subprocess.Popen([PY,"-u","-c",f"""
import os,time
os.environ["CUDA_VISIBLE_DEVICES"]="3"
import torch
print(f"GPU3 test: cuda available={{torch.cuda.is_available()}}",flush=True)
"""],cwd=BASE)
print(f"GPU3 PID={p3.pid}")
