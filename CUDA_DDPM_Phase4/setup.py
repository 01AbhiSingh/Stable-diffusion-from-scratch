from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="ddpm_fast",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            name="ddpm_fast",
            sources=["csrc/bindings.cpp", "csrc/launch.cu"],
            # -lineinfo only adds debug info, so Nsight can point at source lines.
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-lineinfo"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
