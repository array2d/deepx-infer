import ctypes
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rwkernel.common import layout


def indexed_library(path):
    library = ctypes.CDLL(str(path.resolve()))
    if ctypes.c_int.in_dll(library, "indexed_context_tokens").value != layout.context_tokens:
        raise ValueError(f"invalid indexed context capacity in {path}")
    return library


def kernel_library():
    import torch
    major, minor = torch.cuda.get_device_capability()
    directory = Path(os.environ.get("DEEPX_INFER_KERNEL_DIRECTORY", "target/rwkernel"))
    return max((int(path.parent.name[2:]), path) for path in directory.glob("sm*/libinference.so")
               if int(path.parent.name[2:]) <= major * 10 + minor)[1]
