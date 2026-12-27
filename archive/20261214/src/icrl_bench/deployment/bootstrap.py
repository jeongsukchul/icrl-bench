"""Load a bundle's own verified inference package under its distinct code identity."""

import hashlib
import importlib
import importlib.util
import json
import re
import sys
from pathlib import Path


def load_pinned_flow_bundle(directory, root_key=None):
    directory = Path(directory).resolve()
    contract = json.loads((directory / "contract.json").read_text())
    namespace = contract.get("runtime_package", "")
    if contract.get("contract_version") != 11 or not re.fullmatch(
        r"safe_racing_runtime_[0-9a-f]{12}", namespace
    ):
        raise ValueError("Expected a current pinned FM/AM bundle")
    for name, digest in contract["sha256"].items():
        path = (directory / name).resolve()
        if directory not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Invalid or changed bundle member: " + name)
    initial = namespace + "/__init__.py"
    if initial not in contract["sha256"]:
        raise ValueError("Missing pinned runtime package")
    import jax

    jax.config.update("jax_default_matmul_precision", "highest")
    existing = sys.modules.get(namespace)
    if existing is not None and Path(existing.__file__).resolve() != directory / initial:
        # Export validation loads from a staging directory before publication.
        # Rebind this private package after a move without touching installed code.
        for name in list(sys.modules):
            if name == namespace or name.startswith(namespace + "."):
                sys.modules.pop(name, None)
    if namespace not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            namespace, directory / initial, submodule_search_locations=[str(directory / namespace)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[namespace] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(namespace, None)
            raise
    runtime = importlib.import_module(namespace + ".deployment.flow_bundle")
    return runtime.load_bundle(directory, root_key)
