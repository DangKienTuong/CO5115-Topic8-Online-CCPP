"""RL CCPP package: zero-leakage grid wrapper, SGCNN, RLRobot and PPO trainer."""

from importlib import import_module

from .models import SGCNN, SGCNNConfig, count_parameters, load_checkpoint, save_checkpoint
from .agent import RLRobot, astar_to_nearest_frontier
from .env_wrapper import (
    ActionMask,
    GridEnvironment,
    GridRLEnv,
    ObsBuilder,
    tv_delta_on_cover,
)

# Lazily loaded helpers keep ``import rl_ccpp`` light and avoid importing
# ``rl_ccpp.train`` before ``python -m rl_ccpp.train`` executes.
_LAZY_EXPORTS = {
    "train_agent": (".train", "train_agent"),
    "default_output_paths": (".train", "default_output_paths"),
    "generate_training_map": (".train", "generate_training_map"),
    "build_validation_maps": (".validate", "build_validation_maps"),
    "evaluate": (".validate", "evaluate"),
    "configure_runtime": (".colab_utils", "configure_runtime"),
    "detect_runtime": (".colab_utils", "detect_runtime"),
    "is_colab": (".colab_utils", "is_colab"),
    "set_global_seeds": (".colab_utils", "set_global_seeds"),
    "zip_checkpoints": (".colab_utils", "zip_checkpoints"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(import_module(mod_name, __name__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "SGCNN",
    "SGCNNConfig",
    "count_parameters",
    "load_checkpoint",
    "save_checkpoint",
    "RLRobot",
    "astar_to_nearest_frontier",
    "ActionMask",
    "GridEnvironment",
    "GridRLEnv",
    "ObsBuilder",
    "tv_delta_on_cover",
    *_LAZY_EXPORTS.keys(),
]
