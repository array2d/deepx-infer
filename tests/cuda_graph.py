import ctypes
from contextlib import ExitStack, contextmanager
from statistics import median

import torch


@contextmanager
def recorded(build, index):
    runtime = ctypes.CDLL("libcudart.so.12")
    graph = ctypes.c_void_p()
    executable = ctypes.c_void_p()
    assert runtime.cudaGraphCreate(ctypes.byref(graph), 0) == 0
    try:
        build(index, graph)
        assert runtime.cudaGraphInstantiateWithFlags(ctypes.byref(executable), graph, ctypes.c_uint64(0)) == 0
    finally:
        assert runtime.cudaGraphDestroy(graph) == 0

    def replay():
        assert runtime.cudaGraphLaunch(executable, None) == 0

    try:
        yield replay
    finally:
        assert runtime.cudaGraphExecDestroy(executable) == 0


def elapsed(launch):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    launch()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


@contextmanager
def paired_replay(build, prepare=lambda: None):
    samples = [[], []]
    with ExitStack() as stack:
        graphs = [stack.enter_context(recorded(build, i)) for i in range(2)]
        for turn in range(8):
            for index in (turn % 2, 1 - turn % 2):
                prepare()
                duration = elapsed(graphs[index])
                if turn >= 2:
                    samples[index].append(duration)
        yield graphs, tuple(map(median, samples))
