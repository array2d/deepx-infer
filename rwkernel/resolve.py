from importlib import import_module
from pathlib import Path


def source(root, architecture, family, module):
    file = Path(module + ".py")
    for path in (root / architecture / family / file.name, root / architecture / "common" / file.name, root / "common" / file):
        if path.is_file():
            return path
    raise FileNotFoundError(f"{architecture}/{family}/{module}")


def resolve(architecture, family, module):
    root = Path(__file__).parent
    path = source(root, architecture, family, module)
    return import_module(".".join(path.relative_to(root.parent).with_suffix("").parts))
