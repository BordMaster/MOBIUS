# MOBIUS

**MOB Identification & Unified Sensing** is the perception system for MOB-SEA, an Embry-Riddle senior capstone USV that finds a person in the water and brings them a flotation device.

Three sensors each run their own person detector. Every detector reports where the target is as a bearing from the sensor, and the detections are then fused into one target. The requirement is to detect a person at 50 m.

## Sensors

| Sensor | Data | Job |
| --- | --- | --- |
| Luxonis OAK-T | thermal (256x192) + color | Find the target at range. A person's head is warm against cold water. |
| Livox Mid-40 lidar | point cloud, 38.4 deg circular field of view | Find the target at range and give its range. Water returns almost nothing, so anything that does return stands out. A Livox HAP replaces it later. |
| Luxonis OAK 4 D Pro | color + stereo depth, runs a neural net on the camera | Confirm the target and measure its range up close. |

## Status

Stage 5 of the roadmap is half done: the OAK-T thermal detector and the Mid-40 lidar detector, each with recording and replay, a desktop app for the thermal camera, and the minimum for the OAK 4 (live source, recording, replay, a basic detector). There is no ROS or fusion code yet.

Roadmap:

1. Foundation (done)
2. OAK-T detector + recorder/replay (done)
3. Desktop app, Thermal tab (done)
4. Mid-40 detector + recorder/replay (done; its app tab is not built)
5. OAK 4 detector (recording, replay and a basic detector are done; no app tab)
6. Fusion

What has and has not been run:

- **Run on real hardware**: the three survey scripts, and since the first hardware test on 2026-11-17 also the three live sources (`mobius/sources/oakt.py`, `oak4.py`, `mid40.py`), the three run tools on a live sensor with `--record`, `--seconds` and `--note`, the recorder for all three sensors, and `tools/preflight.py` with one sensor attached. That test was indoors, on one scene 2 m away. Its output is in [docs/test_reports/2026-11-17.md](docs/test_reports/2026-11-17.md).
- What that test showed: all three run tools connected, ran and recorded on the first try with no code changes. A replay of each recording gives exactly the detections the live run gave. The thermal detector tracked a heat pack on a rescue dummy's head (19 C above its surroundings). The OAK 4's network reported the dummy as a person (confidence 0.80) and its stereo range was 1.97 m against 1.98 m by tape. The lidar detector found nothing, as expected indoors.
- **Not yet run on hardware**: the desktop app with a camera or used by hand on a real display; the `m` marker key; Mid-40 discovery (`--discover`); the OAK 4 fallbacks (`--noNn`, `--noDepth`, the retry with fewer streams) and the model from the Luxonis zoo; `tools/preflight.py` with all three sensors at once. The `--show` windows opened and closed without an error on all three sensors, but what they displayed has not been checked.
- **No data yet** beyond 2 m, with a real person in front of the lidar or the OAK 4, or over water. The capture list in [docs/TEST_DAY.md](docs/TEST_DAY.md) (empty scene, 5 to 50 m) is still to do.
- The thermal detector, tracker, recorder, and replay are covered by tests and have been run on the indoor survey samples.
- The desktop app has been run on the survey samples from test scripts only.
- The Mid-40 source, detector, recorder and replay are covered by tests, including a fake sensor on localhost that speaks the Livox protocol. The protocol code is copied from the survey script.
- The lidar detector has been run on the indoor survey samples. With the default settings it finds nothing there, see [Running the lidar detector](#running-the-lidar-detector).
- The OAK 4 source, recorder, replay and detector are covered by tests with a fake camera that hands out real depthai messages.
- The detector thresholds come from indoor frames or are first guesses. There is no over-water data yet, so expect them to change.

Hardware tests follow [docs/TEST_DAY.md](docs/TEST_DAY.md). Each one gets a report in `docs/test_reports/`.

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
- `--seconds 30` stops the run by itself 30 s after the first frame.
- `--note "person at 10 m"` writes that text as a marker at the start of the recording (needs `--record`).

`--seconds` and `--note` work the same in all three run tools, so a 30 s capture is one command with no typing during the run:

```powershell
python tools/run_oakt.py --record pool_10m --seconds 30 --note "person at 10 m"
```

Every run writes `detections.jsonl`, one line per frame, next to the data it ran on: in the recording folder for `--record` and `--replay`, in the `samples/` folder for `--samples`. Use `--out <file>` to put it somewhere else. A live run without `--record` or `--out` writes no file.

The survey samples are one frame per second, so the tracker never confirms a track on them (it needs 3 hits within 0.5 s). Detections still show.

### Recording

```powershell
python tools/run_oakt.py --record pool_10m --show
```

This saves every frame to `data/recordings/pool_10m_<timestamp>/` while the detector runs. Recordings are never committed. The folder is created when the first frame arrives, so a run that never reaches the camera leaves nothing behind.

Recordings are large (see below). If your copy of the repo is in a synced folder such as OneDrive, set `recordingsDir` in `config/local.json` to a folder outside it (see Settings).

Press `m` in the window to add a marker, then type a note in the terminal, for example `person at 10 m`. The marker gets the time of the key press. The window stops updating while you type; the camera is read on its own thread, so frames keep being captured and are written once you press Enter.

A recording is about 2.3 MB per second (roughly 140 MB per minute): the camera sends about 23 frames per second when only the thermal stream is on. Its files:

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

## Running the lidar detector

`tools/run_mid40.py` runs the Mid-40 detector and the tracker. It has the same options as `tools/run_oakt.py`.

```powershell
python tools/run_mid40.py --show                                                       # live sensor
python tools/run_mid40.py --record pool_10m --show                                     # live, and save a recording
python tools/run_mid40.py --replay pool_10m_<timestamp> --show --paced                 # a recording
python tools/run_mid40.py --samples data/surveys/mid40_survey_20261110_152650 --noShow # old survey samples
```

### Connecting the Mid-40

- Give the PC's Ethernet port a static address on the sensor's subnet. The config expects the sensor at 192.168.1.67 and the PC at 192.168.1.230 (mask 255.255.255.0). If yours differ, set `mid40.sensorIp` and `mid40.hostIp` in `config/local.json`, or pass `--ip` and `--hostIp`.
- Close Livox Viewer. The sensor talks to one program at a time, and the viewer also holds UDP 55000, the port the sensor announces itself on.
- Let Python through the firewall for UDP. On the dev laptop Norton blocks the sensor until it is allowed.
- `--discover` ignores the configured sensor address and uses the first sensor heard on UDP 55000. On the dev laptop that broadcast did not reach Python on 2026-11-17 (a firewall is the likely cause, not confirmed), while the configured address worked. There, `--discover` and the Mid-40 line of `tools/preflight.py` fail even though the sensor is fine.

A connection problem ends the run with one line saying which step failed (ports, handshake, sensor state, or no point packets).

### What you see

`--show` opens one window with two views. Press `q` to quit, and `m` to add a marker when recording (type the note in the terminal).

- Left, the front view: every return of the last second by azimuth and elevation, brighter when nearer. The circle is the sensor's 38.4 degree field of view.
- Right, the top-down view: the same returns from above, sensor at the bottom, with range rings. Every kept group has a box and its range. A confirmed track is green and shows its id.
- The bar on top: share of shots that returned, returns in the window, groups found, groups dropped as too big, detections, and slices per second.

`--noShow` prints one line per second with the same numbers and the detection with the most points. `--viewRangeM 30` fixes the range of the top-down view.

### How the detector works

The Mid-40 does not scan in frames. It fills its cone a little more every moment, so the source cuts the stream into slices of 0.1 s and the detector works on all returns of the last second.

1. Keep the returns between `minRangeM` and `maxRangeM`, and inside the height band if one is set.
2. Drop them into a top-down grid of 0.2 m cells, close one-cell gaps, and group the cells that touch.
3. Keep a group with at least `minPoints` returns whose footprint is no bigger than `maxSizeM`. A head and shoulders are small; a wall, a pool deck or a shoreline is big.
4. Each kept group is one detection with bearing, range, size and reflectivity. `nRetro` counts returns bright enough to be retroreflective tape, like on a life jacket.

Over water almost nothing returns, so whatever does return stands out. Indoors it is the opposite: floor, walls and ceiling join into one big group and are dropped, and so is a person standing on that floor. On the indoor survey samples the default settings give no detections. For a bench test, set a height band that cuts out the floor and ceiling, for example `"lidar": { "zMinM": 0.0, "zMaxM": 1.0 }` in `config/local.json`.

The one-second window assumes the sensor is not turning. That holds on a bench or a pool side. On the boat it will need the heading to line the slices up.

### Lidar recordings

`--record` writes the same kind of folder as the thermal tool, in `recordingsDir`. Over water a recording is small, because only returns are stored. Indoors it is about 1.1 MB per second (measured with 85 percent of the shots returning).

| File | Content |
| --- | --- |
| `points.bin` | every return as the sensor sent it: x, y, z as int32 mm and reflectivity as uint8, 13 bytes each |
| `frames.csv` | one row per slice: `seq`, `tHost`, `tDevice`, `nShots`, `nReturns`, `status`, and `pointStart`, the index of the slice's first point in `points.bin` |
| `markers.csv` | `tHost` and the note for each marker |
| `meta.json` | sensor, point format, start time, slice and point counts, and the config used |
| `detections.jsonl` | what the detector found, rewritten on every replay |

To open the points yourself:

```python
import numpy as np
points = np.memmap("points.bin", dtype=[("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("refl", "u1")], mode="r")
```

`--replay` works on a lidar recording the same way as on a thermal one. Each tool refuses the other sensors' recordings.

## Running the OAK 4 detector

`tools/run_oak4.py` reads the OAK 4 D Pro: color at 1920x1080 and 10 frames per second, stereo depth at 1280x800 in mm, and person boxes from a YOLOv6 Nano network that runs on the camera. It has the same options as the other two run tools, plus `--noNn` and `--noDepth`.

```powershell
python tools/run_oak4.py --fetchModel                                                  # once, needs the internet
python tools/run_oak4.py --show                                                        # live camera
python tools/run_oak4.py --record dock_10m --seconds 30 --note "person at 10 m"        # live, and save a recording
python tools/run_oak4.py --replay dock_10m_<timestamp> --show --paced                  # a recording
python tools/run_oak4.py --samples data/surveys/oak4_survey_20261105_152258 --noShow   # old survey samples
```

- The camera is found by itself. Its address changes, so leave `oak4.ip` at `null`. The PC's Ethernet port needs a 169.254.x.x address and OAK Viewer has to be closed.
- The model is looked for in last year's code (`Year_1_Code`), then in `.depthai_cached_models/` in the repo, and only then downloaded. `--fetchModel` downloads it ahead of time and shows what will be used.
- Color is required, depth and the network are not. If one of them fails to start, the tool says so in one line and carries on with the rest: `nn off: ...`, `depth off: ...`, or `the camera did not start with ..., trying again with ...`. `--noNn` and `--noDepth` switch them off on purpose.
- `--show` draws the color image. A person the detector kept has a white box with the confidence and the range, green with the track id once tracked. Everything else the network found is grey.
- The survey samples have color and depth but no network results, so that run shows no detections.

### How the detector works

1. Keep the network's `person` boxes with a confidence of at least `minConfidence`.
2. The bearing is the box centre, from the color camera's field of view.
3. The range is the median of the valid depth (0.2 to 20 m) in the middle 30 percent of the box. Without valid depth there the detection has no range.

The source passes on every second depth frame (`depthEvery`), live and in a recording alike. In between, the detector uses the last depth image for up to `maxDepthAgeS`.

Two things in this rest on assumptions: how the network's input image sits in the color image, and how exactly the depth image lines up with the color image. Both were checked once on the camera, on a target 2 m away with last year's model: the box sat on the target and the range was within 1 cm of a tape measure. Neither is checked at longer range or with the model from the zoo. A recording keeps the raw boxes and depth, so both can be corrected afterwards by replaying.

### OAK 4 recordings

5.7 MB per second in the first recording from the camera (indoors, 62 percent of the depth pixels valid). The limit aimed for is 6 MB per second; the run tool prints the actual rate at the end.

| File | Content |
| --- | --- |
| `color.mjpeg` | every color frame as a JPEG, back to back |
| `depth.pngs` | the depth frames as 16-bit PNGs (lossless, mm), back to back |
| `frames.csv` | one row per color frame: `seq`, `tHost`, `tDevice`, where its JPEG and PNG start and how long they are, the device times of the matched depth frame and network result, and the network's boxes as JSON |
| `markers.csv` | `tHost` and the note for each marker |
| `meta.json` | sensor, image sizes, counts, what the camera reported about itself, and the config used |
| `detections.jsonl` | what the detector found, rewritten on every replay |

The images are written by a thread of their own, so a slow disk can't hold up the camera. If the disk falls behind, frames are left out of the recording and counted (`left out by the recorder` in the last line).

## Preflight

One command before touching a sensor:

```powershell
python tools/preflight.py              # everything
python tools/preflight.py --oak4       # the PC checks and one sensor (--oakt, --oak4, --mid40)
python tools/preflight.py --noSensors  # the PC checks only
```

It prints one `PASS`, `WARN` or `FAIL` line per check and never stops on an error: Python and package versions, the venv, the config, whether the recordings folder is writable, has space and is outside OneDrive, the PC's addresses, and whether each sensor can be seen. It looks for the sensors without connecting to them. A missing sensor is a `FAIL` line with the likely cause.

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

A mistake in this file (a missing comma) stops every tool. `python tools/preflight.py --noSensors` says so.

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

Lidar source (`mid40`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `sensorIp`, `hostIp` | see above | The sensor, and the PC Ethernet port it is plugged into. |
| `sliceS` | 0.1 | Length of the slices the point stream is cut into, in seconds. |

Lidar detector (`lidar`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `windowS` | 1.0 | The detector works on the returns of the last this many seconds. |
| `minRangeM` | 1.0 | Ignore returns nearer than this, such as the boat's own structure. |
| `maxRangeM` | 120.0 | Ignore returns farther than this. |
| `zMinM`, `zMaxM` | `null` | Ignore returns below / above these heights in the sensor frame. Off by default. |
| `cellM` | 0.2 | Cell size of the top-down grid the returns are grouped on. |
| `closeCells` | 1 | Gaps of this many cells inside a group are closed. 0 turns it off. |
| `minPoints` | 3 | Fewest returns a group needs. |
| `maxSizeM` | 1.5 | Largest footprint (forward or sideways) of a group that is kept. |
| `scorePoints` | 20 | Score reaches 1.0 at this many returns. |
| `retroReflectivity` | 150 | Returns brighter than this count as retroreflective (`nRetro`). |

OAK 4 source (`oak4`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `ip` | `null` | `null` finds the camera by discovery. An address that does not answer also falls back to discovery. |
| `depthEvery` | 2 | The source passes on every this-many-th depth frame. 1 keeps them all and roughly doubles the depth part of a recording. |
| `nnConfidence` | 0.2 | The network on the camera reports boxes above this confidence. Kept low so a recording holds weak detections too. |
| `modelPath` | `null` | A model archive (`.rvc4.tar.xz`) to use instead of the ones found automatically. |
| `jpegQuality` | 85 | JPEG quality of the recorded color frames. |

OAK 4 detector (`stereo`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `labels` | `["person"]` | Which of the network's classes become detections. |
| `minConfidence` | 0.35 | Lowest confidence that is kept. Last year's value. |
| `centerFraction` | 0.3 | The middle part of the box, in each direction, that the range is taken from. |
| `minDepthM`, `maxDepthM` | 0.2, 20.0 | Depth values outside this band are ignored. |
| `maxDepthAgeS` | 0.25 | How long the last depth image may be used for frames that came without one. |

Tracker (`tracker`), shared by all three detectors:

| Setting | Default | Meaning |
| --- | --- | --- |
| `gateDeg` | 3.0 | A detection joins the nearest track within this angle. |
| `confirmHits` | 3 | Hits needed to confirm a track ... |
| `confirmWindowS` | 0.5 | ... within this many seconds. |
| `dropAfterS` | 1.0 | A track is dropped after this long without a hit. |
| `rangeGateM` | 2.0 | A detection with a range only joins a track within this many metres of it. Thermal detections have no range, so it does nothing for them. `null` turns it off. |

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
  recorder.py        writes a recording folder for any of the three sensors
  tracker.py         turns detections into tracks with ids
  detectors/
    thermal.py       OAK-T thermal person detector
    lidar.py         Mid-40 detector for small things sticking out of the water
    stereo.py        OAK 4 detector: person boxes from the camera, range from stereo depth
  sources/           frame sources: ThermalFrame, LidarFrame and Oak4Frame
    oakt.py          live thermal camera
    mid40.py         live lidar
    oak4.py          live OAK 4: color, depth, and the person network on the camera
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
  run_mid40.py       the same for the lidar detector
  run_oak4.py        the same for the OAK 4 detector
  preflight.py       checks to run before touching a sensor
  surveys/           sensor survey scripts and the two thermal viewers
  report/            numbers and figures for the final report, from the 2026-11-17 recordings
docs/
  TEST_DAY.md        runbook for a hardware test day
  test_reports/      what each hardware test ran and found
data/
  surveys/           survey results (reports, csv, json); samples/ folders stay local
  recordings/        sensor recordings, local only (default recordingsDir)
tests/               pytest
```

Bearing convention used everywhere: `azDeg` positive means the target is to the right, `elDeg` positive means up, and (0, 0) is straight ahead of the sensor.

## Credits

The Year 1 MOB-SEA code was written by [Taba6704](https://github.com/Taba6704): [usv_ws](https://github.com/Taba6704/usv_ws) and [mobseap_ws](https://github.com/Taba6704/mobseap_ws). It is used here as reference only and is not part of this repo.

## License

No license has been chosen yet, so the code is all rights reserved: you can read it here, but ask before reusing it.
