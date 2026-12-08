from __future__ import annotations

import ast
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "apex_telecommunications"


def _cyclomatic_complexity(node: ast.AST) -> int:
    complexity = 1
    branch_nodes = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.AsyncWith,
        ast.ExceptHandler,
        ast.IfExp,
    )
    for child in ast.walk(node):
        if isinstance(child, branch_nodes):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += len(child.values) - 1
        elif isinstance(child, ast.comprehension):
            complexity += 1 + len(child.ifs)
    return complexity


class AstInvariantTests(unittest.TestCase):
    def test_complexity_and_safety_gates(self) -> None:
        py_files = sorted(SRC_ROOT.rglob("*.py"))
        self.assertGreater(len(py_files), 0)
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    cc = _cyclomatic_complexity(node)
                    self.assertLessEqual(
                        cc,
                        15,
                        f"{path.name}:{node.name} cyclomatic complexity {cc} > 15",
                    )
                if isinstance(node, ast.ExceptHandler):
                    self.assertIsNotNone(node.type, f"Bare except in {path.name}")
