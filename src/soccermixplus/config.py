import json
from pathlib import Path


def merge(base, override):
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path):
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    if "base" in config:
        config = merge(load_config(path.parent / config.pop("base")), config)
    return config
