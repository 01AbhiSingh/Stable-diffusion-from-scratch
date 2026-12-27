"""Makes the Phase 4 helpers and extension importable."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE4 = HERE.parent / "CUDA_DDPM_Phase4"
sys.path[:0] = [str(HERE), str(PHASE4)]
