"""Generate images with Phase 5.

    python3 sample.py --checkpoint ../BruteForce_DDPM/checkpoints/ddpm_mnist_epoch_15.pt
"""
import argparse
import time

import torch
from torchvision.utils import save_image

import paths  # noqa: F401
import ddpm_fused
from common import load_unet
from diffusion.scheduler import ddpmScheduler
from fast_sampler import FastSampler
from fused_unet import FusedUNet

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--num-images", type=int, default=16)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--output", default="samples_phase5.png")
args = p.parse_args()

torch.backends.cudnn.benchmark = True
unet, cfg = load_unet(args.checkpoint)
sched = ddpmScheduler(cfg["diffusion"], "cuda")
sampler = FastSampler(FusedUNet(unet, ddpm_fused, timesteps=sched.T), sched, (args.num_images, 1, 32, 32))
torch.cuda.synchronize()
start = time.perf_counter()
x = sampler.sample(args.seed)
torch.cuda.synchronize()
print(f"{args.num_images} images, {sched.T} steps: {time.perf_counter() - start:.2f} s")
save_image((x.clamp(-1, 1) + 1) / 2, args.output, nrow=4)
print("Saved", args.output)
