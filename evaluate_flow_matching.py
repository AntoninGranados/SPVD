import os
import sys
import torch
from functools import partial
from models.ddpm_unet_attn import SPVUnet
from utils.schedulers import DDIMSparseSchedulerGPU, FMSparseSchedulerGPU
from test_generation import evaluate_gen

path = sys.argv[1]

get_model = partial(SPVUnet, voxel_size=0.1, nfs=(32, 64, 128, 256), num_layers=1, attn_chans=8, attn_start=3)

def load(checkpoint):
    model = get_model()
    model.load_state_dict(torch.load(checkpoint, weights_only=True)['state_dict'])
    return model.cuda().eval()

ddpm = load('checkpoints/SPVD_S_car.pt')
fm = load('checkpoints/fm_car_100.pt')

runs = {
    'ddim_10': (ddpm, DDIMSparseSchedulerGPU(s_steps=10)),
    'ddim_50': (ddpm, DDIMSparseSchedulerGPU(s_steps=50)),
    'euler_10': (fm, FMSparseSchedulerGPU(n_steps=10, solver='euler')),
    'euler_50': (fm, FMSparseSchedulerGPU(n_steps=50, solver='euler')),
    'heun_25': (fm, FMSparseSchedulerGPU(n_steps=25, solver='heun')),
}

for name, (model, sampler) in runs.items():
    print(name)
    os.makedirs(f'results/{name}', exist_ok=True)
    torch.manual_seed(0)
    evaluate_gen(path, model, sampler, save_path=f'results/{name}/', cates=['car'])
