"""Execution environment for the historical CPU floating-point path."""
import importlib.metadata
import os
import platform
import sys
import torch

def configure():
    torch.set_num_threads(3)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    assert torch.get_default_dtype()==torch.float32
    assert torch.__version__.split('+')[0]=='2.11.0'
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            model=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    else: model=platform.processor()
    versions={}
    for name in ('torch','torchvision','numpy','pandas','pyarrow','PyYAML','transformers','scikit-learn'):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]=None
    return dict(device='cpu',dtype='float32',python=sys.version,executable=sys.executable,
                os=platform.platform(),cpu=model,logical_cpus=os.cpu_count(),threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(),packages=versions,
                matmul_precision=torch.get_float32_matmul_precision(),mkldnn=torch.backends.mkldnn.enabled,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),build=torch.__config__.show(),
                thread_environment={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                historical_comparison='Same PyTorch 2.11.0 core and CPU FP32 operation. Windows CPU wheel and libraries differ from the historical Linux CUDA-capable wheel used on CPU. Historical thread count, CPU model and epoch-zero tensor bytes unavailable.')


