from kernel_library import kernel_library
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys

import tilelang
import torch
from kernelagent.candidates.source_files import materialize, source_digest
from kernelagent.execution.performance_measurement import compare_pairs, measure, summarize
from rwkernel.common.float8 import projection_float8
from deepseek_float8 import load


shapes = [(640, 8192), (1024, 4096), (4096, 1280)]
variants = [(tile, warps, 1) for tile in (1, 4, 8) for warps in (1, 2, 4, 8)]
variants.extend([(4, 4, 2), (8, 4, 2), (8, 4, 4)])


def compile_candidates(directory):
    major, minor = torch.cuda.get_device_capability()
    target = tilelang.tvm.target.Target({"kind": "cuda", "arch": f"sm_{major}{minor}"})
    code = []
    for tile, warps, rows_per_warp in variants:
        name = f"candidate_{tile}_{warps}_{rows_per_warp}"
        kernel = projection_float8(tile, warps, rows_per_warp=rows_per_warp).with_attr("global_symbol", name)
        with target:
            code.append(tilelang.lower(kernel, target=target).kernel_source)
        code.append(f"""
extern "C" int run_{name}(const unsigned char* weight, const uint64_t* scale, const float* vector,
                           float* output, int rows, int columns, int batch) {{
    {name}_kernel<<<dim3(rows / {warps * rows_per_warp}, batch / {tile}), {warps * 32}>>>(
        output, scale, vector, weight, batch / {tile}, columns / 32, 1, 1, rows / 32);
    return cudaGetLastError();
}}
""")
    source = directory / "candidates.cu"
    source.write_text("\n".join(code))
    root = Path(tilelang.__file__).parent
    library = directory / "candidates.so"
    subprocess.run([Path(os.environ["CUDA_HOME"]) / "bin/nvcc", "--shared", "--cudart", "shared",
                    "-Xcompiler", "-fPIC", "-arch=native", "-O3", "-std=c++17", f"-I{root}/src",
                    f"-I{root}/3rdparty/cutlass/include", source, "-o", library], check=True)
    return ctypes.CDLL(str(library.resolve()))


def search(library, baseline, rows, columns, batch):
    weight = torch.randint(0, 256, (rows, columns), device="cuda", dtype=torch.uint8)
    weight[(weight & 127) == 127] = 126
    scale = torch.randint(115, 130, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
    vector = torch.randn(batch, columns, device="cuda").bfloat16().float()
    reference = torch.empty(batch, rows, device="cuda")
    output = torch.empty_like(reference)
    inputs = (weight.data_ptr(), scale.data_ptr(), vector.data_ptr())

    def original():
        assert baseline(*inputs, reference.data_ptr(), rows, columns, 1, batch) == 0

    original()
    for tile, warps, rows_per_warp in variants:
        if batch % tile:
            continue
        kernel = getattr(library, f"run_candidate_{tile}_{warps}_{rows_per_warp}")
        kernel.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3

        def candidate():
            assert kernel(*inputs, output.data_ptr(), rows, columns, batch) == 0

        output.fill_(torch.nan)
        candidate()
        assert torch.equal(output.view(torch.int32), reference.view(torch.int32))
        times = [[], []]
        for turn in range(3):
            for index in [turn % 2, 1 - turn % 2]:
                timing = measure([original, candidate][index], "cuda", 5, 31)
                times[index].append(summarize(timing, 31, "cuda"))
        result = compare_pairs(*times)
        print(json.dumps(dict(rows=rows, columns=columns, batch=batch, tile=tile, warps=warps,
                              rows_per_warp=rows_per_warp, nanoseconds=times, **result)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    directory = Path(sys.argv[1])
    sources = {"float8.py": Path("rwkernel/common/float8.py").read_text()}
    materialize(directory, sources)
    print(json.dumps(dict(source_digest=source_digest(sources), device=torch.cuda.get_device_name())), flush=True)
    candidates = compile_candidates(directory)
    torch.manual_seed(357)
    for rows, columns in shapes:
        for batch in [1, 8, 16, 32]:
            search(candidates, load(kernel_library(), 0), rows, columns, batch)
