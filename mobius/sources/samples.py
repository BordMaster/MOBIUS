from pathlib import Path

import numpy as np

from mobius.sources.frame import ThermalFrame

SAMPLE_SPACING_S = 1.0
SAMPLE_GLOB = "*_thermal.npy"


# The survey saved one frame per second without its timestamps, so tHost is made up from
# the sample number and tDevice is None.
def sampleFrames(folder):
    folder = Path(folder)
    if (folder / "samples").is_dir():
        folder = folder / "samples"
    for path in sorted(folder.glob(SAMPLE_GLOB)):
        seq = int(path.name.split("_")[0])
        yield ThermalFrame(seq, seq * SAMPLE_SPACING_S, None, np.load(path).astype(np.float32))
