"""How many gradient steps is one per-part fine-tune epoch, really?"""
import sys
from pathlib import Path
import numpy as np
HERE = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft')
for p in (HERE, HERE.parent, HERE.parents[1], HERE.parents[1]/'denoisers'):
    sys.path.insert(0, str(p))
from denoisers.finetune import _prepare_batch, _prepare_val_loader
from utils.noise_injector_v2 import NoiseInjectorV2

z = np.load(HERE/'corpus'/'seed'/'p3.npz')
Xtr = z['X_train']; Xv = z['X_val']
print('X_train', Xtr.shape, 'X_val', Xv.shape)
BS = 256
inj = NoiseInjectorV2(sfreq=256, seed=1, artifact_partition='train')
tr = _prepare_batch(Xtr, inj, 'EOG', BS)
vl = _prepare_val_loader(Xv, NoiseInjectorV2(sfreq=256, seed=1,
                                             artifact_partition='validation'),
                        'EOG', BS)
nb, nv = len(tr), len(vl)
print(f'batch_size={BS}')
print(f'  train batches/epoch = {nb}   (= {Xtr.shape[0]} windows x '
      f'{Xtr.shape[1]} ch / {BS})')
print(f'  val   batches/epoch = {nv}')
print(f'  per-part 15 epochs  = {15*nb} gradient steps   (docstring claims ~60)')
print(f'  shared 8000win 25ep = {25*8000*62//BS} gradient steps')
