"""CPU-only unit tests for d2d_inkling.backbone (no GPU, no bitsandbytes).

Run directly::

    python tests/test_backbone.py

or via pytest.  All tests construct the deterministic CPU stub or check the
InklingBackbone API surface; nothing here imports bitsandbytes or touches the
GPU, and the lazy-import test spawns a clean interpreter without the extra
runtime package dirs on PYTHONPATH.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from d2d_inkling.backbone import BackboneStub, InklingBackbone  # noqa: E402
from d2d_inkling.schema import HIDDEN, N_TOKEN  # noqa: E402


def test_stub_shape_and_dtype():
    stub = BackboneStub()
    x = torch.randn(2, N_TOKEN, HIDDEN)
    out = stub(x)
    assert out.shape == (2, N_TOKEN, HIDDEN)
    assert out.dtype == x.dtype
    assert torch.isfinite(out).all()


def test_stub_determinism():
    stub = BackboneStub(hidden=64)
    x = torch.randn(1, 16, 64)
    assert torch.equal(stub(x), stub(x))
    # Same seed -> same stub; a different seed -> different function.
    assert torch.equal(stub(x), BackboneStub(hidden=64, seed=0)(x))
    assert not torch.allclose(stub(x), BackboneStub(hidden=64, seed=1)(x))


def test_stub_causal():
    """Token i output must not depend on tokens j > i."""
    stub = BackboneStub(hidden=64)
    stub.eval()
    torch.manual_seed(7)
    x = torch.randn(1, 12, 64)
    out1 = stub(x)
    for cut in (0, 3, 11):
        x2 = x.clone()
        x2[:, cut + 1 :, :] = torch.randn(1, 11 - cut, 64)  # poison the future
        out2 = stub(x2)
        assert torch.equal(out1[:, : cut + 1], out2[:, : cut + 1]), (
            f"output up to token {cut} changed when future tokens were modified"
        )


def test_stub_input_gradients():
    stub = BackboneStub(hidden=64)
    x = torch.randn(1, 10, 64, requires_grad=True)
    out = stub(x)
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_backbone_constructor_does_not_load():
    bb = InklingBackbone()
    assert bb.model is None
    assert bb.lora_parameters() == []
    assert bb.adapter_state_dict() == {}
    assert bb.describe()["loaded"] is False


def test_backbone_api_surface():
    import inspect

    assert inspect.isclass(InklingBackbone)
    for name in ("load", "forward", "attach_lora", "adapter_state_dict",
                 "load_adapter_state_dict", "lora_parameters", "describe"):
        assert callable(getattr(InklingBackbone, name)), f"missing API: {name}"
    assert "device_map" in inspect.signature(InklingBackbone.load).parameters
    assert "config" in inspect.signature(InklingBackbone.attach_lora).parameters
    assert "hidden" in inspect.signature(BackboneStub.__init__).parameters


def test_backbone_module_imports_without_bitsandbytes():
    """Importing d2d_inkling.backbone must not pull in bitsandbytes.

    Runs in a clean subprocess with PYTHONPATH stripped of the extra runtime
    package dirs, mirroring a plain torch/transformers environment.
    """
    code = (
        "import sys, importlib\n"
        "m = importlib.import_module('d2d_inkling.backbone')\n"
        "bad = [k for k in sys.modules if k.startswith('bitsandbytes')]\n"
        "assert not bad, f'bitsandbytes leaked into sys.modules: {bad}'\n"
        "assert hasattr(m, 'InklingBackbone') and hasattr(m, 'BackboneStub')\n"
        "print('lazy-import-ok')\n"
    )
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=300,
    )
    assert result.returncode == 0, (
        f"clean import failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    )
    assert "lazy-import-ok" in result.stdout


def main() -> int:
    tests = [
        test_stub_shape_and_dtype,
        test_stub_determinism,
        test_stub_causal,
        test_stub_input_gradients,
        test_backbone_constructor_does_not_load,
        test_backbone_api_surface,
        test_backbone_module_imports_without_bitsandbytes,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # pragma: no cover
            failed += 1
            print(f"ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
