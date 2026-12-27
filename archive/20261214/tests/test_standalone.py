import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class StandaloneTests(unittest.TestCase):
    def test_no_legacy_import_or_runtime_source_rewrite(self):
        for name in ["racecar_policy_core.py", "rma_student_core.py"]:
            self.assertEqual(
                (ROOT / "src/icrl_bench/deployment" / name).read_bytes(),
                (ROOT / "deploy/ros1/racecar_policy/src" / name).read_bytes(),
            )
        forbidden = {"gymkhana", "gmmvi", "train"}
        for path in (ROOT / "src").rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse({n.name.split(".")[0] for n in node.names} & forbidden, str(path))
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden, str(path))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, {"exec", "eval", "compile"}, str(path))

    def test_imports_with_old_project_blocked(self):
        script = """
import importlib, importlib.abc, pkgutil, sys
class BlockLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'gymkhana', 'gmmvi', 'train', 'omegaconf', 'matplotlib', 'gymnasium', 'stable_baselines3', 'brax'}:
            raise ImportError('Legacy project deliberately unavailable: ' + fullname)
sys.meta_path.insert(0, BlockLegacy())
import icrl_bench
for item in pkgutil.walk_packages(icrl_bench.__path__, icrl_bench.__name__ + '.'):
    if item.name.endswith('.export_onnx'):
        continue
    importlib.import_module(item.name)
assert not any(k.startswith('gymkhana') for k in sys.modules)
print('standalone imports passed')
"""
        with tempfile.TemporaryDirectory() as directory:
            env = dict(
                os.environ, PYTHONPATH=str(ROOT / "src"), JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
