"""Google Colab / notebook helpers for the ``rl_ccpp`` package.

These utilities are intentionally self-contained and side-effect free at import
time so the module can be written verbatim into a notebook cell with
``%%writefile rl_ccpp/colab_utils.py``.
"""

from __future__ import annotations

import os
import platform
import random
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union


def is_colab() -> bool:
    """Return True when running inside Google Colab (best-effort check)."""
    return "google.colab" in sys.modules or Path("/content").exists()


def detect_runtime(
    device: Union[str, Path] = "auto",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Inspect Python / torch / GPU availability with CPU fallback probing.

    Detection performs a tiny CUDA tensor probe so old GPUs with unsupported
    compute capability (e.g. Maxwell 940M with modern CUDA wheels) or broken
    CUDA drivers fall back to CPU instead of failing mid-training.

    Parameters
    ----------
    device:
        Requested torch device string (``"auto"``, ``"cpu"``, ``"cuda"`` ...).
    verbose:
        Print a concise runtime summary.
    """
    request = str(device)
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "in_colab": bool(is_colab()),
        "torch": None,
        "torch_cuda_build": None,
        "cuda_available": False,
        "cuda_device_count": 0,
        "gpu_name": None,
        "gpu_compute_capability": None,
        "cuda_usable": False,
        "selected_device": "cpu",
        "cpu_count": os.cpu_count(),
        "notes": [],
    }

    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on environment
        info["notes"].append(f"torch import failed: {exc}")
        if verbose:
            _print_runtime(info)
        return info

    info["torch"] = getattr(torch, "__version__", None)
    info["torch_cuda_build"] = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        cuda_available = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_available
        if cuda_available:
            info["cuda_device_count"] = int(torch.cuda.device_count())
            try:
                info["gpu_name"] = str(torch.cuda.get_device_name(0))
            except Exception as exc:
                info["notes"].append(f"get_device_name failed: {exc}")
            try:
                cap = torch.cuda.get_device_capability(0)
                info["gpu_compute_capability"] = [int(cap[0]), int(cap[1])]
            except Exception as exc:
                info["notes"].append(f"get_device_capability failed: {exc}")
            try:
                t = torch.zeros(1, device="cuda")
                _ = (t + 1.0).item()
                torch.cuda.synchronize()
                info["cuda_usable"] = True
            except Exception as exc:
                info["notes"].append(
                    f"CUDA tensor probe failed ({exc}); using CPU fallback"
                )
        else:
            if request.startswith("cuda"):
                info["notes"].append("CUDA requested but torch.cuda.is_available() is False")
    except Exception as exc:
        info["notes"].append(f"CUDA detection failed: {exc}")

    try:
        from .models import resolve_device

        selected = resolve_device(request)
        info["selected_device"] = str(selected)
    except Exception as exc:
        info["notes"].append(f"resolve_device failed ({exc}); defaulting to CPU")
        info["selected_device"] = "cpu"

    if info["selected_device"] == "cpu" and info["cuda_available"]:
        if not info["cuda_usable"]:
            info["notes"].append("CUDA listed as available but unusable; CPU selected")
    if verbose:
        _print_runtime(info)
    return info


def _print_runtime(info: Dict[str, Any]) -> None:
    print("[rl_ccpp] runtime:")
    print(f"  python={info['python']} platform={info['platform']}")
    print(
        f"  torch={info['torch']} cuda_build={info['torch_cuda_build']} "
        f"cuda_available={info['cuda_available']} cuda_usable={info['cuda_usable']}"
    )
    if info.get("gpu_name"):
        print(
            f"  gpu={info['gpu_name']} "
            f"compute_capability={info.get('gpu_compute_capability')} "
            f"count={info.get('cuda_device_count')}"
        )
    print(f"  selected_device={info['selected_device']} cpu_count={info['cpu_count']}")
    for note in info.get("notes", []):
        print(f"  note: {note}")


def configure_runtime(
    device: Any = "auto",
    threads: Optional[int] = None,
    verbose: bool = True,
):
    """Resolve the training device and configure CPU thread count.

    Returns a ``torch.device``. ``threads=None`` chooses ``min(4, cpu_count)``.
    On CUDA, this still configures CPU threads because environment stepping
    and observation construction run on CPU.
    """
    import torch

    info = detect_runtime(device=device, verbose=verbose)
    if threads is None:
        cpu = os.cpu_count() or 1
        threads = max(1, min(4, int(cpu)))
    threads = max(1, int(threads))
    try:
        torch.set_num_threads(threads)
    except Exception as exc:
        warnings.warn(f"could not set torch threads: {exc}")
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        # Can fail if interop threads were already initialized in a process.
        pass
    info["threads"] = threads
    if verbose:
        print(f"[rl_ccpp] torch threads={threads}, device={info['selected_device']}")
    selected = info["selected_device"]
    try:
        from .models import resolve_device

        return resolve_device(selected)
    except Exception:
        return torch.device(selected if str(selected).startswith("cuda") else "cpu")


def set_global_seeds(seed: int = 0, deterministic: bool = False) -> int:
    """Seed Python, NumPy, torch and CUDA RNGs for reproducible runs."""
    seed = int(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            try:
                torch.cuda.manual_seed_all(seed)
            except Exception:
                pass
        if deterministic:
            try:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except Exception:
                pass
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except Exception:
        pass
    return seed


def zip_checkpoints(
    zip_path: Union[str, Path] = "rl_ccpp_artifacts.zip",
    paths: Optional[Sequence[Union[str, Path]]] = None,
    root_dir: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> str:
    """Zip checkpoints/logs for downloading from Colab.

    If ``paths`` is None, gathers ``rl_ccpp/checkpoints/*.pt`` and
    ``rl_ccpp/logs/*.jsonl|*.json`` from this package directory. Returns the
    absolute/relative path string of the created zip archive.
    """
    pkg_dir = Path(__file__).resolve().parent
    if paths is None:
        candidates: List[Path] = []
        ckpt_dir = pkg_dir / "checkpoints"
        log_dir = pkg_dir / "logs"
        if ckpt_dir.exists():
            candidates.extend(sorted(ckpt_dir.glob("*.pt")))
        if log_dir.exists():
            candidates.extend(sorted(log_dir.glob("*.jsonl")))
            candidates.extend(sorted(log_dir.glob("*.json")))
        paths = candidates

    files: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(x for x in p.rglob("*") if x.is_file()))
        elif verbose:
            print(f"[rl_ccpp] skipping missing path: {p}")
    if not files:
        raise FileNotFoundError("no checkpoint/log files found to zip")

    zip_p = Path(zip_path)
    if zip_p.parent and str(zip_p.parent) not in ("", "."):
        zip_p.parent.mkdir(parents=True, exist_ok=True)
    root = Path(root_dir).resolve() if root_dir is not None else pkg_dir.parent
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            resolved = f.resolve()
            try:
                arcname = str(resolved.relative_to(root))
            except ValueError:
                arcname = resolved.name
            zf.write(resolved, arcname)
    if verbose:
        print(f"[rl_ccpp] wrote {zip_p} ({len(files)} files)")
    return str(zip_p)
