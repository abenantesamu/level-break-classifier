"""Configuration loading: config.yaml (+ optional config.local.yaml) and environment variables."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load the YAML config, apply `config.local.yaml` on top if present, and resolve paths."""
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    local = cfg_path.with_name("config.local.yaml")
    if local.exists():
        with open(local, encoding="utf-8") as fh:
            cfg = _deep_update(cfg, yaml.safe_load(fh) or {})
    cfg = copy.deepcopy(cfg)
    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = str(p if p.is_absolute() else ROOT / p)
    return cfg


def remote_settings() -> dict[str, str]:
    """Remote host settings for the optional `pull` command, read from the environment / .env."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:  # python-dotenv is optional
        pass
    return {
        "host": os.environ.get("REMOTE_HOST", ""),
        "ssh_key": os.environ.get("REMOTE_SSH_KEY", ""),
        "data_dir": os.environ.get("REMOTE_DATA_DIR", ""),
    }
