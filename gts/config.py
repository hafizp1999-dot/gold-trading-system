from __future__ import annotations

from pathlib import Path

import yaml

from .backtest import CostConfig
from .risk import RiskConfig
from .validation import Gates


def load_config(path: str | Path = "config.yaml") -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    cfg = yaml.safe_load(path.read_text())
    for section in ("data", "account", "risk", "costs", "validation"):
        if section not in cfg:
            raise KeyError(f"config.yaml is missing the '{section}' section")
    return cfg


def risk_config(cfg: dict) -> RiskConfig:
    return RiskConfig(**cfg["risk"])


def cost_config(cfg: dict) -> CostConfig:
    return CostConfig(**cfg["costs"])


def gates(cfg: dict) -> Gates:
    return Gates(**cfg["validation"]["gates"])
