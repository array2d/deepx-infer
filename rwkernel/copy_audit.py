"""Conservative source diagnostics for TileLang and native GPU transfers.

Runs before lowering, without importing TileLang. A warning identifies a site
to measure, not a byte count or proof that the compiler emits a transfer.
"""
import ast
import re
import sys
from pathlib import Path

# Also used on embedded launcher strings and generated CUDA.
TRANSFER = re.compile(
    r"\b(?:(?:cuda|cu)(?:Graph\w*)?Memcpy\w*|(?:__builtin_)?mem(?:cpy|move)\w*"
    r"|(?:std::)?copy(?:_n|_backward)?|(?:cuda::)?memcpy_async"
    r"|(?:nccl|cublas)(?:Send|Recv|Broadcast|AllGather|[A-Z]copy)\w*)\s*\("
    r"|\b(?:cp\.async(?!\.(?:commit|wait))|(?:tl::)?cp_async\w*|(?:tl::)?tma_(?:load|store)\w*)\b"
)
# Catch handwritten stores such as keys[page * stride + j] = original[j].
STORE = re.compile(r"\b\w+\s*\[[^;\n]+?\]\s*=\s*\w+\s*\[[^;\n]+?\]\s*;")
COPY_OPS = {
    "copy", "async_copy", "copy_async", "memcpy", "memmove", "copy_",
    "clone", "contiguous", "tma_copy", "tma_load", "tma_store",
    "ptx_cp_async", "cp_async", "copy_from", "copy_to", "copyto",
}


def native_sites(source, *, stores=True):
    for pattern in ([TRANSFER, STORE] if stores else [TRANSFER]):
        for match in pattern.finditer(source):
            i = match.start()
            yield (source.count("\n", 0, i) + 1, i - source.rfind("\n", 0, i),
                   "indexed store" if pattern is STORE else match[0].rstrip("( "))


def name(expr):
    return getattr(expr, "id", getattr(expr, "attr", ""))


class TileSites(ast.NodeVisitor):
    def __init__(self):
        self.sites = set()
        self.aliases = {}
        self.loads = set()

    def mark(self, node, kind):
        self.sites.add((node.lineno, node.col_offset + 1, kind))

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self.aliases[alias.asname or alias.name] = alias.name

    def visit_FunctionDef(self, node):
        outer = self.loads, self.aliases
        self.loads, self.aliases = set(), self.aliases.copy()
        self.generic_visit(node)
        self.loads, self.aliases = outer

    def visit_Call(self, node):
        op = name(node.func)
        if isinstance(node.func, ast.Name):
            op = self.aliases.get(op, op)
        if op in COPY_OPS or op.startswith(("cudaMemcpy", "cuMemcpy", "copy_")):
            self.mark(node, op)
        if op in {"call_extern", "call_intrin", "call_pure_extern"}:
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if TRANSFER.search(arg.value + "("):
                        self.mark(arg, arg.value)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and "\n" in node.value:
            for line, col, kind in native_sites(node.value):
                self.sites.add((node.lineno + line - 1, col, kind))

    def is_load(self, expr):
        if isinstance(expr, ast.Subscript):
            return True
        if isinstance(expr, ast.Name):
            return expr.id in self.loads
        if isinstance(expr, ast.Call) and name(expr.func) in {
            "Cast", "cast", "reinterpret", "Select", "if_then_else"
        }:
            return any(self.is_load(arg) for arg in expr.args)
        return False

    def visit_Assign(self, node):
        loaded = self.is_load(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if loaded:
                    self.loads.add(target.id)
                else:
                    self.loads.discard(target.id)
                op = name(node.value)
                if op in COPY_OPS or op in self.aliases:
                    self.aliases[target.id] = self.aliases.get(op, op)
            elif isinstance(target, ast.Subscript) and loaded:
                self.mark(target, "indexed store")
        self.generic_visit(node)


def tile_sites(source, path="<kernel>"):
    visitor = TileSites()
    visitor.visit(ast.parse(source, filename=str(path)))
    return visitor.sites


def audit(root, cargo=False):
    for path in sorted(root.rglob("*")):
        if path.resolve() == Path(__file__).resolve():
            continue
        if path.suffix not in {".py", ".cu", ".cuh"} or not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        sites = tile_sites(source, path) if path.suffix == ".py" else native_sites(source)
        for line, col, op in sorted(sites):
            location = f"{path}:{line}:{col}"
            if cargo:
                print(f"cargo:warning={location} [copy] GPU transfer candidate via {op}")
            else:
                print(f"{location}: warning: [copy] GPU transfer candidate via {op}", file=sys.stderr)


if __name__ == "__main__":
    audit(Path("rwkernel"), cargo="--cargo" in sys.argv)
