import os
from pathlib import Path


def kernel_library():
    import torch
    major, minor = torch.cuda.get_device_capability()
    directory = Path(os.environ.get("DEEPX_INFER_KERNEL_DIRECTORY", "target/rwkernel"))
    return max((int(path.parent.name[2:]), path) for path in directory.glob("sm*/libinference.so")
               if int(path.parent.name[2:]) <= major * 10 + minor)[1]
