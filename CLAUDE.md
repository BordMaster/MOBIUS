# MOBIUS

MOBIUS (MOB Identification & Unified Sensing) is the perception system for MOB-SEA, an Embry-Riddle senior capstone USV that finds a person in the water and brings them a flotation device. The requirement is to detect a person at 50 m.

Three sensors each get their own person detector, and the detections are then fused by bearing:

- Luxonis OAK-T: thermal (256x192) + color. Finds the target at range.
- Livox Mid-40 lidar (a Livox HAP replaces it later). Finds the target at range.
- Luxonis OAK 4 D Pro: color + stereo depth, runs a neural net on the camera. Confirms the target and ranges it up close.

Roadmap: foundation (done), OAK-T detector + recorder/replay, desktop app, Mid-40 detector, OAK 4 detector, fusion. Build only the stage that was asked for.

## Rules

- Development is on a Windows 11 laptop in plain Python. The final target is a LattePanda running Ubuntu 22.04 with ROS 2 Humble (Python 3.10). A desktop app UI will be added for development and removed for the final system.
- Everything under `mobius/` must run headless: no ROS, GUI, or `cv2.imshow` imports. Keep it Python 3.10 compatible. ROS and UI wrappers come later and live outside `mobius/`.
- There is no sensor hardware in a Claude session. Anything that touches a sensor can't be run, so never claim it was tested. Say what was checked instead (compiles, imports, `--help`).
- The repo is public and shared with teammates. Never commit anything under a `samples/` folder (the photos show people's faces) or `data/recordings/`. Keep personal paths out of tracked files.
- `Year_1_Code/` is last year's ROS workspace by another student (github.com/Taba6704). It is gitignored reference material. Read it if useful, never modify or commit it.

## Code style

Match the survey scripts in `tools/surveys/`.

- camelCase for functions and variables, UPPER_CASE constants at the top of the file
- small plain functions and simple classes; no abstract base classes, no framework layers
- minimal comments, no docstring blocks, no type-annotation clutter
- argparse for scripts, pathlib for paths

## Layout

- `mobius/detection.py`: the `Detection` record all three detectors output. `toDict`/`fromDict` for JSON lines.
- `mobius/geometry.py`: `pixelToBearing` (pinhole) and `xyzToBearing` (Livox frame).
- `mobius/specs.py`: measured sensor constants from the surveys.
- `mobius/config.py`: `loadConfig()` reads `config/default.json`, overridden by the gitignored `config/local.json`. OAK 4 address `null` means auto-discover.
- `tools/surveys/`: survey scripts and thermal viewers. They write to `data/surveys/<name>_<timestamp>/`.
- `data/surveys/`: survey outputs. Reports, csv, and json are tracked; `samples/` is not.
- `tests/`: pytest.

## Conventions

- Bearings: `azDeg` positive = target to the right, `elDeg` positive = up, (0, 0) = straight ahead along the sensor's optical axis.
- `pixelToBearing` takes x, y with (0, 0) at the top-left corner of the image and (width, height) at the bottom-right, so the middle of pixel column i is i + 0.5.
- `pixelToBearing` and `xyzToBearing` give the same az/el for the same ray (el is measured from the horizontal plane, not as a separate vertical tangent). Both accept numbers or numpy arrays.
- Livox frame: x forward, y left, z up. Pass meters to get `rangeM` in meters (the raw packets are mm).
- `Detection.tHost` is `time.monotonic()` seconds when the frame reached the computer. It is only comparable within one run.
- `Detection.rangeM` is None when the sensor can't measure range. `trackId` is None until a tracker sets it.
- OAK 4 color: the camera reports VFOV 53.24 for its full 4:3 sensor. The 1920x1080 output is 16:9, and its VFOV is 41.18, calculated from the calibrated fx (1437.5 px). Use `OAK4_COLOR_VFOV_DEG` with 1080p frames. This has not been checked against a real target.

## Commands

```
python -m pytest
python -m compileall -q tools mobius
```

## Sensor gotchas

- OAK-T thermal reads about -30 C for roughly the first 5 s after start (80 of 435 frames in the survey). Frame spacing is uneven (58 ms median, up to 650 ms).
- OAK cameras accept one connection at a time. OAK Viewer must be closed.
- Mid-40: discovery broadcast is on UDP 55000, so Livox Viewer must be closed. Norton firewall blocks it on the dev laptop. No IMU. Timestamps count from power-on, with no shared clock with the OAKs.
- Water: thermal only sees what is above the surface. The lidar gets almost no return from water, so over water the cloud is mostly empty and returns are the signal.
- Existing recorded samples are all indoors. No over-water data exists yet.
