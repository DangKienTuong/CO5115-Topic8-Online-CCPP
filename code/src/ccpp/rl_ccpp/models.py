"""SGCNN multi-scale policy/value network and checkpoint utilities."""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .env_wrapper import PRIORITY, PRIORITY8


@dataclass
class SGCNNConfig:
    m: int = 4
    scale_factor: int = 2
    patch_size: int = 15
    in_channels: int = 4
    conv_channels: Tuple[int, int, int, int] = (16, 24, 24, 16)
    map_hidden: int = 128
    local_dim: int = 48
    local_hidden: int = 128
    fusion_hidden: int = 256
    action_dim: int = 8
    diagonal: bool = True
    sense_radius: int = 2
    escape_steps: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["conv_channels"] = list(self.conv_channels)
        d["channels_per_scale"] = self.in_channels
        d["hidden_dims"] = {
            "map": self.map_hidden,
            "local": self.local_hidden,
            "fusion": self.fusion_hidden,
        }
        d["model_type"] = "SGCNN"
        d["format_version"] = 1
        d["action_names"] = list(PRIORITY8 if self.diagonal else PRIORITY)
        d["trained_sense_radius"] = int(self.sense_radius)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SGCNNConfig":
        allowed = {f.name for f in dataclasses.fields(cls)}
        kwargs: Dict[str, Any] = {}
        for k, v in d.items():
            if k in allowed:
                if k == "conv_channels" and v is not None:
                    v = tuple(int(x) for x in v)
                elif k in ("m", "scale_factor", "patch_size", "in_channels",
                           "map_hidden", "local_dim", "local_hidden",
                           "fusion_hidden", "action_dim", "sense_radius",
                           "escape_steps"):
                    v = int(v)
                elif k == "diagonal":
                    v = bool(v)
                kwargs[k] = v
        if "in_channels" not in kwargs and "channels_per_scale" in d:
            kwargs["in_channels"] = int(d["channels_per_scale"])
        dims = d.get("hidden_dims")
        if isinstance(dims, Mapping):
            if "map_hidden" not in kwargs and "map" in dims:
                kwargs["map_hidden"] = int(dims["map"])
            if "local_hidden" not in kwargs and "local" in dims:
                kwargs["local_hidden"] = int(dims["local"])
            if "fusion_hidden" not in kwargs and "fusion" in dims:
                kwargs["fusion_hidden"] = int(dims["fusion"])
        elif isinstance(dims, (list, tuple)) and len(dims) == 3:
            kwargs.setdefault("map_hidden", int(dims[0]))
            kwargs.setdefault("local_hidden", int(dims[1]))
            kwargs.setdefault("fusion_hidden", int(dims[2]))
        if "sense_radius" not in kwargs and "trained_sense_radius" in d:
            kwargs["sense_radius"] = int(d["trained_sense_radius"])
        if "action_dim" not in kwargs and "action_names" in d:
            kwargs["action_dim"] = len(d["action_names"])
        return cls(**kwargs)


class SGCNN(nn.Module):
    """Scale-grouped CNN policy/value network (rl.pdf Sec. 3.6 / App. B.2)."""

    def __init__(self, cfg: SGCNNConfig):
        super().__init__()
        self.cfg = cfg
        self.m = int(cfg.m)
        self.in_channels = int(cfg.in_channels)
        self.patch_size = int(cfg.patch_size)
        ch = tuple(int(c) for c in cfg.conv_channels)
        if len(ch) != 4:
            raise ValueError("conv_channels must have four entries")
        self.conv_channels = ch

        def grouped_conv(c_in: int, c_out: int, k: int, stride: int, pad: int):
            return nn.Conv2d(
                c_in * self.m, c_out * self.m, kernel_size=k, stride=stride,
                padding=pad, groups=self.m, bias=True,
            )

        self.conv1 = grouped_conv(self.in_channels, ch[0], 2, 2, 0)
        self.conv2 = grouped_conv(ch[0], ch[1], 3, 1, 1)
        self.conv3 = grouped_conv(ch[1], ch[2], 3, 1, 0)
        self.conv4 = grouped_conv(ch[2], ch[3], 3, 1, 0)
        self.relu = nn.ReLU()

        # Compute spatial size after the four conv layers.
        def conv_out(size: int, k: int, stride: int, pad: int) -> int:
            return (size + 2 * pad - k) // stride + 1

        s = self.patch_size
        s = conv_out(s, 2, 2, 0)
        s = conv_out(s, 3, 1, 1)
        s = conv_out(s, 3, 1, 0)
        s = conv_out(s, 3, 1, 0)
        if s <= 0:
            raise ValueError(f"patch_size {self.patch_size} too small for SGCNN")
        self.out_side = s
        flat_dim = self.m * ch[3] * s * s
        self.flat_dim = flat_dim

        self.fc_map = nn.Linear(flat_dim, cfg.map_hidden)
        self.fc_local = nn.Linear(cfg.local_dim, cfg.local_hidden)
        self.fc_fusion1 = nn.Linear(cfg.map_hidden + cfg.local_hidden, cfg.fusion_hidden)
        self.fc_fusion2 = nn.Linear(cfg.fusion_hidden, cfg.fusion_hidden)
        self.policy_head = nn.Linear(cfg.fusion_hidden, cfg.action_dim)
        self.value_head = nn.Linear(cfg.fusion_hidden, 1)

    def forward(self, maps: torch.Tensor, local: torch.Tensor):
        if maps.dim() == 5:
            # (B, m, C, P, P) -> (B, m*C, P, P), scale-major flattening
            B, m, C, P, Q = maps.shape
            if m != self.m or C != self.in_channels or P != self.patch_size or Q != self.patch_size:
                raise ValueError(
                    f"maps shape {tuple(maps.shape)} incompatible with cfg "
                    f"(m={self.m}, in_channels={self.in_channels}, patch={self.patch_size})"
                )
            x = maps.reshape(B, m * C, P, Q)
        elif maps.dim() == 4:
            x = maps
            if x.shape[1] != self.m * self.in_channels:
                raise ValueError(f"maps channels {x.shape[1]} != {self.m * self.in_channels}")
        else:
            raise ValueError(f"maps must be 4D or 5D, got {tuple(maps.shape)}")

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        map_feat = self.relu(self.fc_map(x.reshape(x.shape[0], -1)))
        local_feat = self.relu(self.fc_local(local))
        z = torch.cat([map_feat, local_feat], dim=-1)
        h = self.relu(self.fc_fusion1(z))
        h = self.relu(self.fc_fusion2(h))
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def resolve_device(device: Union[str, torch.device] = "auto") -> torch.device:
    if isinstance(device, torch.device):
        requested = str(device)
    else:
        requested = str(device)

    def _try_cuda(dev: torch.device) -> bool:
        try:
            if not torch.cuda.is_available():
                return False
            t = torch.zeros(1, device=dev)
            _ = t + 1
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev)
            return True
        except Exception as exc:  # pragma: no cover - hardware dependent
            warnings.warn(f"CUDA device {dev} unavailable/failed ({exc}); falling back to CPU")
            return False

    if requested == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            if _try_cuda(dev):
                return dev
        return torch.device("cpu")
    if requested.startswith("cuda"):
        dev = torch.device(requested)
        if _try_cuda(dev):
            return dev
        return torch.device("cpu")
    return torch.device(requested)


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    cfg: SGCNNConfig,
    extra: Optional[Mapping[str, Any]] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    config = cfg.to_dict()
    extra_dict = dict(extra) if extra else {}
    config.update(extra_dict)
    # Guarantee required config keys for auto-loading and auditing.
    config.setdefault("format_version", 1)
    config.setdefault("model_type", "SGCNN")
    config.setdefault("m", cfg.m)
    config.setdefault("scale_factor", cfg.scale_factor)
    config.setdefault("patch_size", cfg.patch_size)
    config.setdefault("channels_per_scale", cfg.in_channels)
    config.setdefault("conv_channels", list(cfg.conv_channels))
    config.setdefault("hidden_dims", {
        "map": cfg.map_hidden,
        "local": cfg.local_hidden,
        "fusion": cfg.fusion_hidden,
    })
    config.setdefault("action_names", list(PRIORITY8 if cfg.diagonal else PRIORITY))
    config.setdefault("diagonal", cfg.diagonal)
    config.setdefault("sense_radius", cfg.sense_radius)
    config.setdefault("trained_sense_radius", config["sense_radius"])
    config.setdefault("local_dim", cfg.local_dim)
    config.setdefault("escape_steps", int(cfg.escape_steps))
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload = {"state_dict": state, "config": config, "extra": extra_dict}
    torch.save(payload, p)


def load_checkpoint(
    path: Union[str, Path],
    map_location: Union[str, torch.device] = "cpu",
):
    p = Path(path)
    try:
        payload = torch.load(p, map_location=map_location, weights_only=False)
    except TypeError:  # older torch without weights_only
        payload = torch.load(p, map_location=map_location)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"invalid checkpoint format at {p}")
    config = dict(payload.get("config", {}))
    extra = payload.get("extra", {}) or {}
    for k, v in extra.items():
        config.setdefault(k, v)
    cfg = SGCNNConfig.from_dict(config)
    model = SGCNN(cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    payload["config"] = config
    return model, cfg, payload
