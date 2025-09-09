import glob
import os
import os.path as osp

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# 强制设置CUDA路径 - 使用绝对路径
cuda_path = "/usr/local/cuda-11.8"  # 或您实际安装的版本
os.environ["CUDA_HOME"] = cuda_path
os.environ["PATH"] = f"{cuda_path}/bin:{os.environ['PATH']}"

this_dir = osp.dirname(osp.abspath(__file__))
_ext_src_root = osp.join("pointnet2_ops", "_ext-src")
_ext_sources = glob.glob(osp.join(_ext_src_root, "src", "*.cpp")) + glob.glob(
    osp.join(_ext_src_root, "src", "*.cu")
)
_ext_headers = glob.glob(osp.join(_ext_src_root, "include", "*"))

requirements = ["torch>=1.4"]

exec(open(osp.join("pointnet2_ops", "_version.py")).read())

# 设置支持的CUDA架构（包含4090显卡的sm_90）
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5;8.0;8.6;8.9+PTX;9.0"

# 获取当前PyTorch安装的CUDA版本
import torch
torch_cuda_version = torch.version.cuda
print(f"PyTorch使用的CUDA版本: {torch_cuda_version}")

# 确保PyTorch CUDA版本与系统CUDA版本匹配
if torch_cuda_version != "11.8":
    print(f"警告: PyTorch使用CUDA {torch_cuda_version}, 但系统配置为CUDA 11.8")
    print("可能需要重新安装匹配的PyTorch版本: pip install torch==... -f https://download.pytorch.org/whl/cu118/torch_stable.html")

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
                    # 显式指定支持的架构
                    "-gencode", "arch=compute_75,code=sm_75",
                    "-gencode", "arch=compute_80,code=sm_80",
                    "-gencode", "arch=compute_86,code=sm_86",
                    "-gencode", "arch=compute_89,code=sm_89",
                    "-gencode", "arch=compute_90,code=sm_90",  # 4090显卡
                    "-gencode", "arch=compute_90,code=compute_90"
                ],
            },
            include_dirs=[osp.join(this_dir, _ext_src_root, "include")],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    include_package_data=True,
)