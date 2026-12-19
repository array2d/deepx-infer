from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path


@contextmanager
def publication(operation, **fields):
    library = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "target/release/libdeepx_infer.so"))
    library.deepx_infer_model_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
    library.deepx_infer_model_load.restype = ctypes.c_void_p
    library.deepx_infer_model_close.argtypes = [ctypes.c_void_p]
    library.deepx_infer_model_close.restype = None
    request = json.dumps(dict(operation=operation, **fields), default=os.fspath, allow_nan=False)
    response = ctypes.c_char_p()
    handle = library.deepx_infer_model_load(request.encode(), ctypes.byref(response))
    try:
        message = json.loads(response.value)
        if "error" in message:
            raise ValueError(message["error"])
        yield message["result"]
    finally:
        library.deepx_infer_model_close(handle)


def publish(operation, **fields):
    with publication(operation, **fields) as result:
        return result
