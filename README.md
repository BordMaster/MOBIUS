# MOBIUS

**MOB Identification & Unified Sensing** is the perception system for MOB-SEA, an Embry-Riddle senior capstone USV that finds a person in the water and brings them a flotation device.

Three sensors each run their own person detector. Every detector reports where the target is as a bearing from the sensor, and the detections are then fused into one target. The requirement is to detect a person at 50 m.

## Sensors

| Sensor | Data | Job |
| --- | --- | --- |
| Luxonis OAK-T | thermal (256x192) + color | Find the target at range. A person's head is warm against cold water. |
| Livox Mid-40 lidar | point cloud, 38.4 deg circular field of view | Find the target at range. Water returns almost nothing, so anything that does return stands out. A Livox HAP replaces it later. |
| Luxonis OAK 4 D Pro | color + stereo depth, runs a neural net on the camera | Confirm the target and measure its range up close. |

## Status

This repo is at the foundation stage: the sensor survey scripts, their results, and the shared code every detector will use. There is no detector, UI, or ROS code yet.

Roadmap:

1. Foundation (this stage)
2. OAK-T detector + recorder/replay
3. Desktop app (development UI)
4. Mid-40 detector
5. OAK 4 detector
6. Fusion

Development is on Windows in plain Python. The final target is a LattePanda running Ubuntu 22.04 with ROS 2 Humble. Everything under `mobius/` runs headless with no ROS or GUI imports, so it can be wrapped for either.

## Setup (Windows)

Python 3.10 or newer. Ubuntu 22.04 ships Python 3.10, so code under `mobius/` has to stay compatible with it.

```powershell
git clone https://github.com/BordMaster/MOBIUS.git
cd MOBIUS
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that window first.

`depthai` is pinned to 3.12.0, the version the surveys were run on.

## Sensor addresses

Defaults are in `config/default.json`. To change one for your machine, create `config/local.json` with only the values that differ. It is gitignored.

```json
{
  "mid40": { "hostIp": "192.168.1.50" }
}
```

| Sensor | Default |
| --- | --- |
| OAK-T | 169.254.1.222 |
| OAK 4 D Pro | `null`, which means auto-discover. Its link-local address changes. |
| Mid-40 | sensor 192.168.1.67, host (your Ethernet port) 192.168.1.230 |

`mobius.config.loadConfig()` returns the merged result. The survey scripts do not read this file yet. They take `--ip` on the command line.

## Survey scripts

Each survey connects to one sensor, records everything it sends for 30 s, and writes a report into a new timestamped folder under `data/surveys/`. Run them from the repo root with the venv active.

```powershell
python tools/surveys/oakt_survey.py
python tools/surveys/oak4_survey.py
python tools/surveys/mid40_survey.py
```

Options shared by all three: `--seconds 60` to record longer, `--noShow` to run without preview windows, `--ip <address>` to skip the default address or discovery. Use `--help` for the rest.

Before running:

- **OAK-T and OAK 4**: the PC's Ethernet port needs a 169.254.x.x address with mask 255.255.0.0. An OAK camera accepts one connection at a time, so close OAK Viewer.
- **OAK 4**: the script finds the camera by itself. If it can't, run `oakctl list` to get the address and pass `--ip`.
- **Mid-40**: the PC's Ethernet port needs a 192.168.1.x address. Close Livox Viewer, because it holds the discovery port (UDP 55000). Allow Python through the firewall, or pass `--ip 192.168.1.67` to skip discovery.

Two small viewers for the OAK-T are in the same folder:

```powershell
python tools/surveys/thermal_view.py
python tools/surveys/thermal_test.py
```

`thermal_view.py` shows the thermal image with the temperature under the mouse. `thermal_test.py` is the minimal stream check. Press `q` to quit either one.

Each survey also saves raw frames into a `samples/` folder next to its report. Those are never committed: the photos show people's faces and the files are large.

## Repo layout

```
mobius/            shared code for all detectors (headless, no ROS or GUI imports)
  detection.py     the Detection record every detector outputs
  geometry.py      pixel and lidar point to bearing
  specs.py         measured sensor constants (resolution, field of view, ...)
  config.py        loads config/default.json, overridden by config/local.json
config/
  default.json     sensor addresses
tools/
  surveys/         sensor survey scripts and the two thermal viewers
data/
  surveys/         survey results (reports, csv, json); samples/ folders stay local
  recordings/      sensor recordings, local only (added with the recorder)
tests/             pytest
```

Bearing convention used everywhere: `azDeg` positive means the target is to the right, `elDeg` positive means up, and (0, 0) is straight ahead of the sensor.

## Credits

The Year 1 MOB-SEA code was written by [Taba6704](https://github.com/Taba6704): [usv_ws](https://github.com/Taba6704/usv_ws) and [mobseap_ws](https://github.com/Taba6704/mobseap_ws). It is used here as reference only and is not part of this repo.

## Team

**TODO: team list**

## Acknowledgements

**TODO: sponsor acknowledgement**

## License

**TODO: license (not chosen yet)**
