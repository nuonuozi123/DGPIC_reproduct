import glob
import os
import os.path as osp

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# 强制设置CUDA路径 - 使用绝对路径
cuda_path = "/usr/local/cuda-12.8"
os.environ["CUDA_HOME"] = cuda_path
os.environ["PATH"] = f"{cuda_path}/bin:{os.environ['PATH']}"  # 确保bin目录在PATH中

this_dir = osp.dirname(osp.abspath(__file__))
_ext_src_root = osp.join("pointnet2_ops", "_ext-src")
_ext_sources = glob.glob(osp.join(_ext_src_root, "src", "*.cpp")) + glob.glob(
    osp.join(_ext_src_root, "src", "*.cu")
)
_ext_headers = glob.glob(osp.join(_ext_src_root, "include", "*"))

requirements = ["torch>=2.0.0"]

exec(open(osp.join("pointnet2_ops", "_version.py")).read())

# 设置支持的CUDA架构（包含5090显卡的预期架构）
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0;8.6;9.0;10.0"  # 精简架构列表

# 获取当前PyTorch安装的CUDA版本
import torch
torch_cuda_version = torch.version.cuda
print(f"PyTorch使用的CUDA版本: {torch_cuda_version}")

setup(
    name="pointnet2_ops",
    version=__version__,
    author="Erik Wijmens",
    packages=find_packages(),
    install_requires=requirements,
    ext_modules=[
        CUDAExtension(
            name="pointnet2_ops._ext",
            sources=_ext_sources,
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "-Xfatbin", "-compress-all",
                    "-gencode", "arch=compute_80,code=sm_80",  # Ampere
                    "-gencode", "arch=compute_86,code=sm_86",  # Ampere
                    "-gencode", "arch=compute_90,code=sm_90",  # Ada Lovelace
                    "-gencode", "arch=compute_100,code=sm_100",  # Blackwell (RTX 5090)
                    "-gencode", "arch=compute_100,code=compute_100",  # PTX后备
                ],
            },
            include_dirs=[
                osp.join(this_dir, _ext_src_root, "include"),
                "/usr/local/cuda-12.8/include",  # 显式指定
            ],

        )
    ],
    cmdclass={"build_ext": BuildExtension},
    include_package_data=True,
)