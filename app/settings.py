import json
from pathlib import Path

from mobius.config import DEFAULT_PATH, LOCAL_PATH

SECTIONS = ("thermal", "tracker")


# Writes only the thermal and tracker values that differ from default.json, and leaves
# everything else already in local.json (addresses, recordingsDir) as it is.
def saveLocal(config, defaultPath=DEFAULT_PATH, localPath=LOCAL_PATH):
    default = json.loads(Path(defaultPath).read_text())
    localPath = Path(localPath)
    local = json.loads(localPath.read_text()) if localPath.exists() else {}
    for section in SECTIONS:
        changed = {key: value for key, value in config[section].items()
                   if key not in default[section] or default[section][key] != value}
        if changed:
            local[section] = changed
        else:
            local.pop(section, None)
    localPath.write_text(json.dumps(local, indent=2) + "\n")
    return local
