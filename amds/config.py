"""Unified configuration and path resolution for the AMDS codebase."""

import os
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load config.yaml with environment variable overrides."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    try:
        import yaml  # type: ignore

        with path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
    except ImportError:
        # Minimal fallback if PyYAML is not installed
        cfg = {
            "paths": {
                "cicids_dir": "./data/cicids2018",
                "unsw_dir": "./data/unsw_nb15",
                "qwen_gguf": "./models/Qwen3-8B-Q4_K_M.gguf",
                "output_dir": "./outputs",
            },
            "evaluation": {
                "seeds": [42, 43, 44, 45, 46],
                "runtime_benchmark": {
                    "repeats": 5,
                    "warmup_cycles_per_run": 20,
                    "measured_cycles_per_run": 200,
                },
            },
            "scheduling": {"runtime_benchmark_R": 5, "executor_pool_N": 10},
        }

    paths = cfg.setdefault("paths", {})
    env_map = {
        "cicids_dir": "AMDS_CICIDS_DIR",
        "unsw_dir": "AMDS_UNSW_DIR",
        "qwen_gguf": "AMDS_QWEN_GGUF",
        "output_dir": "AMDS_OUT_DIR",
    }
    for key, env_name in env_map.items():
        if os.environ.get(env_name):
            paths[key] = os.environ[env_name]
    return cfg


def resolve_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Resolve configured paths relative to repository root."""
    out: Dict[str, Path] = {}
    for key, raw in cfg.get("paths", {}).items():
        p = Path(raw)
        out[key] = p if p.is_absolute() else (REPO_ROOT / p).resolve()
    return out
