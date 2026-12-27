
from setuptools import setup
from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
)

setup(
    name="gn_silu_cuda",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            name="gn_silu_cuda",
            sources=[
                "csrc/groupnorm_silu.cpp",
                "csrc/groupnorm_silu_kernel.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
