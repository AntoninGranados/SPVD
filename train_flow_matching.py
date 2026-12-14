from models.ddpm_unet_attn import SPVUnet

import sys
import torch
import torch.nn as nn
from datasets.shapenet_pointflow_sparse_fm import get_dataloaders
from functools import partial
from pclab.utils import DataLoaders

path = sys.argv[1]

train_dl, valid_dl = get_dataloaders(path, ['car'], pres=1e-5, batch_size=32, num_workers=8)
dls = DataLoaders(train_dl, valid_dl)


from pclab.learner import *
from utils.callbacks import FMCB, DeviceCBSparse, LossCBStr, GradientClipCB, CheckpointCB

lr = 0.0001
epochs = int(sys.argv[2])

model = SPVUnet(voxel_size=0.1, nfs=(32, 64, 128, 256), num_layers=1, attn_chans=8, attn_start=3)
model.load_state_dict(torch.load('checkpoints/SPVD_S_car.pt', weights_only=True)['state_dict'])

# scheduler
total_steps = epochs * len(dls.train)
sched = partial(torch.optim.lr_scheduler.OneCycleLR, max_lr=lr, total_steps = total_steps)

# Callbacks
fm_cb = FMCB()
checkpoint_cb = CheckpointCB(100, 'fm_car')
cbs = [fm_cb, DeviceCBSparse(), ProgressCB(plot=False), LossCBStr(), GradientClipCB(), checkpoint_cb, BatchSchedCB(sched)]

learn = TrainLearner(model, dls, nn.MSELoss(), lr=lr, cbs=cbs, opt_func=torch.optim.Adam)
learn.fit(epochs)
