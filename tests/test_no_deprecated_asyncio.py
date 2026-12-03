"""Guard: no use of asyncio's deprecated ``iscoroutinefunction`` (removed in Python 3.16)."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("router", "scripts", "litellm", "tests")


def attribute_root(node: ast.expr) -> str | None:
    """The name an attribute chain starts from (``asyncio`` for ``asyncio.coroutines.x``)."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def asyncio_names(tree: ast.Module) -> set[str]:
    """Names an import binds to asyncio or to something imported from it (aliases included)."""
    names = {"asyncio"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "asyncio" or alias.name.startswith("asyncio."):
                    names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "asyncio":
            names.update(alias.asname or alias.name for alias in node.names)
    return names


def deprecated_calls(path: Path, root: Path = ROOT) -> list[str]:
    """Every use of asyncio's iscoroutinefunction in a Python file, as ``path:line``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = asyncio_names(tree)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "iscoroutinefunction":
            if attribute_root(node.value) in names:
                hits.append(f"{path.relative_to(root)}:{node.lineno}")
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "asyncio":
            if any(alias.name == "iscoroutinefunction" for alias in node.names):
                hits.append(f"{path.relative_to(root)}:{node.lineno}")
    return sorted(hits, key=lambda hit: int(hit.rsplit(":", 1)[1]))


def test_no_source_uses_asyncio_iscoroutinefunction():
    files = sorted(ROOT.glob("*.py"))
    for top in SOURCE_DIRS:
        files += sorted(p for p in (ROOT / top).rglob("*.py") if "__pycache__" not in p.parts)
    assert files
    assert [hit for path in files for hit in deprecated_calls(path)] == []


def test_the_scan_finds_the_deprecated_forms(tmp_path):
    old = "asyncio" + ".iscoroutinefunction"  # split: a grep of the repository finds no call
    sample = tmp_path / "sample.py"
    sample.write_text(
        "import asyncio\n"
        "from asyncio import iscoroutinefunction\n"
        f"{old}(print)\n"
        "asyncio.coroutines.iscoroutinefunction(print)\n"
        "import inspect\n"
        "inspect.iscoroutinefunction(print)\n"
        f"text = '{old}'\n"
        "import asyncio as aio\n"
        "aio.iscoroutinefunction(print)\n"
        "from asyncio import coroutines as co\n"
        "co.iscoroutinefunction(print)\n"
        "import asyncio.coroutines as aco\n"
        "aco.iscoroutinefunction(print)\n"
    )
    assert deprecated_calls(sample, root=tmp_path) == [
        "sample.py:2",
        "sample.py:3",
        "sample.py:4",
        "sample.py:9",
        "sample.py:11",
        "sample.py:13",
    ]
