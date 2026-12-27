from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

phase4 = Path(__file__).resolve().parent.parent / "CUDA_DDPM_Phase4" / "csrc"

setup(
    name="ddpm_fused",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            name="ddpm_fused",
            sources=["csrc/fused_bindings.cpp", "csrc/fused_launch.cu"],
            include_dirs=[str(phase4)],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-lineinfo"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
