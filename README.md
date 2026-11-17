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

Stage 3 of the roadmap: the OAK-T thermal detector with recording and replay, and a desktop app to view, tune and record it. There is no ROS, lidar, or OAK 4 code yet.

Roadmap:

1. Foundation (done)
2. OAK-T detector + recorder/replay (done)
3. Desktop app, Thermal tab (this stage)
4. Mid-40 detector
5. OAK 4 detector
6. Fusion

What has and has not been run:

- The detector, tracker, recorder, and replay are covered by tests and have been run on the indoor survey samples.
- The live camera source has been run against the camera on the bench, indoors, with `tools/run_oakt.py`.
- The desktop app has been run on the survey samples and on made-up frames, without a screen. It has **not** been run on the camera yet.
- The detector thresholds come from indoor frames. There is no over-water data yet, so expect them to change.

Development is on Windows in plain Python. The final target is a LattePanda running Ubuntu 22.04 with ROS 2 Humble. Everything under `mobius/` runs headless with no ROS or GUI imports, so it can be wrapped for either. The desktop app in `app/` is for development only and stays off the boat.

## Setup (Windows)

Use Python 3.13. Install it from python.org if `py -3.13 --version` does not find it.

```powershell
git clone https://github.com/BordMaster/MOBIUS.git
cd MOBIUS
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
```

The desktop app needs one more install, see [Desktop app](#desktop-app). Without it everything else still works and its window test is skipped.

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that window first.

`depthai` is pinned to 3.12.0, the version the surveys were run on. Ubuntu 22.04 ships Python 3.10, so code under `mobius/` has to stay compatible with 3.10 even though the Windows venv is 3.13.

## Running the thermal detector

`tools/run_oakt.py` runs the detector and tracker on one of three sources. Run it from the repo root with the venv active.

```powershell
python tools/run_oakt.py --show                                                      # live camera
python tools/run_oakt.py --replay data/recordings/<folder> --show --paced             # a recording
python tools/run_oakt.py --samples data/surveys/oakt_survey_20261105_152715 --noShow  # old survey samples
```

- `--show` opens a window: the thermal image, a box on every detection, and the track id on confirmed ones (green). Press `q` to quit.
- `--noShow` (the default) opens no window and prints one summary line per second.
- `--paced` plays a recording or the samples at their recorded speed. Without it they run as fast as possible.
- `--ip <address>` overrides the camera address from the config.

Every run writes `detections.jsonl`, one line per frame, next to the data it ran on: in the recording folder for `--record` and `--replay`, in the `samples/` folder for `--samples`. Use `--out <file>` to put it somewhere else. A live run without `--record` or `--out` writes no file.

The survey samples are one frame per second, so the tracker never confirms a track on them (it needs 3 hits within 0.5 s). Detections still show.

### Recording

```powershell
python tools/run_oakt.py --record pool_10m --show
```

This saves every frame to `data/recordings/pool_10m_<timestamp>/` while the detector runs. Recordings are never committed. The folder is created when the first frame arrives, so a run that never reaches the camera leaves nothing behind.

Recordings are large (see below). If your copy of the repo is in a synced folder such as OneDrive, set `recordingsDir` in `config/local.json` to a folder outside it (see Settings).

Press `m` in the window to add a marker, then type a note in the terminal, for example `person at 10 m`. The marker gets the time of the key press. The window stops updating while you type; the camera is read on its own thread, so frames keep being captured and are written once you press Enter.

A recording is about 1.6 MB per second (roughly 95 MB per minute). Its files:

| File | Content |
| --- | --- |
| `thermal.f16` | every frame as raw float16 deg C, 192 x 256 values per frame |
| `frames.csv` | `seq`, `tHost`, `tDevice` for each frame |
| `markers.csv` | `tHost` and the note for each marker |
| `meta.json` | sensor, frame shape, start time, depthai version, and the config used |
| `detections.jsonl` | what the detector found, rewritten on every replay |

To open the frames yourself:

```python
import numpy as np
frames = np.memmap("thermal.f16", dtype="<f2", mode="r").reshape(-1, 192, 256)
```

### Replay and tuning

```powershell
python tools/run_oakt.py --replay data/recordings/pool_10m_<timestamp> --show --paced
```

`--replay` takes a folder path, or just the folder name (`--replay pool_10m_<timestamp>`), which is looked up in `recordingsDir`.

Replay gives the detector the same arrays and timestamps the camera gave, so results match the live run when the settings are the same. Markers from the recording are printed as the replay passes them.

Replay uses the current config, not the one stored in `meta.json`. To tune, change a value in `config/local.json` and replay again.

## Desktop app

A development tool for looking at a sensor, tuning its detector, and recording data. It is not part of the boat system: it lives in `app/`, and nothing under `mobius/` depends on it. It has one tab so far, Thermal. The Mid-40 and OAK 4 get their own tabs in later stages.

Install and start, from the repo root with the venv active:

```powershell
python -m pip install -r requirements-app.txt
python -m app
```

`requirements-app.txt` adds PySide6 (Qt) on top of `requirements.txt`. To open with a source already running:

```powershell
python -m app --samples data/surveys/oakt_survey_20261105_152715
python -m app --replay pool_10m_<timestamp>
python -m app --live
```

The left side is the view:

- The thermal image, with a box on every detection. Confirmed tracks are green with their track id, unconfirmed detections are grey.
- First line under the image: the source, frames per second (from the frame timestamps, so a replay shows the recorded rate), frames processed, invalid (warm-up) frames, detections in this frame, and the last marker passed in a replay.
- Second line: the temperature and bearing under the mouse, the frame min and max, and the detector's threshold and noise for this frame.
- Third line: messages and errors. A camera that can't be reached shows its error here and the app stays usable.

The right side is the controls:

- **Source**: Live camera (with its address), Replay a recording, or Survey samples (with a folder). Start and Stop. The image stays on screen after Stop.
- **Replay** (recordings and samples): Pause, Step (one frame forward), Speed (0.5x, 1x, 2x, max), a slider to jump to any frame, and Loop. A replay pauses on its last frame; releasing Pause there starts it again from the first frame. Jumping or looping restarts the tracks, because the tracker needs consecutive frames.
- **Recording** (live camera only): type a name and press Record to start, press it again to stop. The recording goes to `recordingsDir`, in the same format as `--record`, except that no `detections.jsonl` is written (a replay with `tools/run_oakt.py` makes one). Type a note and press Marker (or Enter in the note field) to write a line to `markers.csv` with the time of the click.
- **Thermal detector settings** and **Tracker settings**: the values from the config, named as in `config/default.json`. A change applies from the next frame. When a replay is paused, the frame on screen is detected again straight away, so the effect of a change shows immediately. The `minElDeg` / `maxElDeg` limits are off until their box is ticked.
- **Save settings to config/local.json**: writes the thermal and tracker values that differ from the defaults, and leaves the rest of `local.json` alone. Without saving, changes last until the app closes.
- **Reset to defaults**: puts the thermal and tracker settings back to `config/default.json`. It does not change `local.json` until you save.

Closing the window stops the source and finishes the recording.

## Settings

Defaults are in `config/default.json`. To change one for your machine, create `config/local.json` with only the values that differ. It is gitignored.

```json
{
  "recordingsDir": "D:/mobius_recordings",
  "mid40": { "hostIp": "192.168.1.50" },
  "thermal": { "kSigma": 5.0, "polarity": "both" }
}
```

`recordingsDir` is where `--record` saves and where `--replay` looks up a folder name. The default is `data/recordings` inside the repo. A relative path is taken from the repo root; to keep recordings out of the repo, give an absolute path. Use forward slashes on Windows (a backslash has to be doubled in JSON).

Sensor addresses:

| Sensor | Default |
| --- | --- |
| OAK-T | 169.254.1.222 |
| OAK 4 D Pro | `null`, which means auto-discover. Its link-local address changes. |
| Mid-40 | sensor 192.168.1.67, host (your Ethernet port) 192.168.1.230 |

Thermal detector (`thermal`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `minValidMedianC` | -10.0 | A frame whose median is colder than this is invalid. The sensor reads about -30 C for the first ~5 s. |
| `backgroundShrink` | 4 | The background is the frame shrunk by this factor, median filtered, and scaled back up. |
| `backgroundMedianPx` | 5 | Median filter size on the shrunk frame. 3 or 5. |
| `kSigma` | 4.0 | A pixel counts when its contrast is above `kSigma` x noise ... |
| `minDeltaC` | 2.0 | ... and above this many deg C. The larger of the two is the threshold. |
| `polarity` | `"hot"` | `"hot"`, `"cold"`, or `"both"`. |
| `minAreaPx` | 1 | Smallest blob kept. A head at 50 m is about one pixel. |
| `maxAreaPx` | 400 | Largest blob kept. |
| `scoreSpanC` | 4.0 | Score reaches 1.0 when the peak is this far above the threshold. |
| `minElDeg`, `maxElDeg` | `null` | Ignore everything below / above these elevations. Off by default. |

Tracker (`tracker`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `gateDeg` | 3.0 | A detection joins the nearest track within this angle. |
| `confirmHits` | 3 | Hits needed to confirm a track ... |
| `confirmWindowS` | 0.5 | ... within this many seconds. |
| `dropAfterS` | 1.0 | A track is dropped after this long without a hit. |

`mobius.config.loadConfig()` returns the merged result. The survey scripts do not read this file. They take `--ip` on the command line.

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
mobius/              shared code (headless, no ROS or GUI imports)
  detection.py       the Detection record every detector outputs
  geometry.py        pixel and lidar point to bearing
  specs.py           measured sensor constants (resolution, field of view, ...)
  config.py          loads config/default.json, overridden by config/local.json
  recorder.py        writes a recording folder
  tracker.py         turns detections into tracks with ids
  detectors/
    thermal.py       OAK-T thermal person detector
  sources/           frame sources, all yield the same ThermalFrame
    oakt.py          live camera
    replay.py        a recording folder
    samples.py       the old survey samples
config/
  default.json       sensor addresses and detector/tracker settings
app/                 desktop app for development (PySide6), started with python -m app
  session.py         the run loop: source, detector, tracker, recorder (no Qt)
  worker.py          runs a session on a worker thread
  thermal_panel.py   the Thermal tab
  thermal_view.py    the image with boxes
  window.py          the window, one tab per sensor
tools/
  run_oakt.py        run the thermal detector live, on a recording, or on samples
  surveys/           sensor survey scripts and the two thermal viewers
data/
  surveys/           survey results (reports, csv, json); samples/ folders stay local
  recordings/        sensor recordings, local only (default recordingsDir)
tests/               pytest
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
