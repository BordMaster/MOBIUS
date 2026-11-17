import json
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_DIR / "config"
DEFAULT_PATH = CONFIG_DIR / "default.json"
LOCAL_PATH = CONFIG_DIR / "local.json"


def mergeConfig(base, override):
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = mergeConfig(out[key], value)
        else:
            out[key] = value
    return out


def loadConfig(defaultPath=DEFAULT_PATH, localPath=LOCAL_PATH):
    config = json.loads(Path(defaultPath).read_text())
    if localPath is not None and Path(localPath).exists():
        config = mergeConfig(config, json.loads(Path(localPath).read_text()))
    return config


def recordingsDir(config):
    path = Path(config["recordingsDir"]).expanduser()
    return path if path.is_absolute() else REPO_DIR / path
