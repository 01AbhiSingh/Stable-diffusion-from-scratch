"""Paths and loading shared by the scripts in this folder."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHASE1 = ROOT / "BruteForce_DDPM"
PHASE2 = ROOT / "Optimized_DDPM" / "Optimized_DDPM"
PHASE3 = ROOT / "CUDA_DDPM_Phase3" / "CUDA_DDPM"
sys.path[:0] = [str(HERE), str(PHASE2)]

from models.unet import get_model  # noqa: E402  (Phase 2)
from utils.config import load_config  # noqa: E402


def load_unet(checkpoint=None, device="cuda"):
    """The Phase 1/2 UNet, with trained weights when a checkpoint is given."""
    cfg = load_config()
    torch.manual_seed(0)
    model = get_model(cfg)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        ema = ckpt.get("ema_state_dict")
        model.load_state_dict(ema["model"] if ema else ckpt["model_state_dict"], strict=True)
    return model.to(device).eval().requires_grad_(False), cfg
