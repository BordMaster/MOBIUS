# MOBIUS

MOBIUS (MOB Identification & Unified Sensing) is the perception system for MOB-SEA, an Embry-Riddle senior capstone USV that finds a person in the water and brings them a flotation device. The requirement is to detect a person at 50 m.

Three sensors each get their own person detector, and the detections are then fused by bearing:

- Luxonis OAK-T: thermal (256x192) + color. Finds the target at range.
- Livox Mid-40 lidar (a Livox HAP replaces it later). Finds the target at range and gives its range.
- Luxonis OAK 4 D Pro: color + stereo depth, runs a neural net on the camera. Confirms the target and ranges it up close.

Roadmap: foundation (done), OAK-T detector + recorder/replay (done), desktop app with the Thermal tab (done), Mid-40 detector + recorder/replay (done headless; its app tab is next), OAK 4 detector, fusion. Build only the stage that was asked for.

## Rules

- Development is on a Windows 11 laptop in plain Python. The final target is a LattePanda running Ubuntu 22.04 with ROS 2 Humble (Python 3.10). The desktop app in `app/` is for development and is left off the final system.
- Everything under `mobius/` must run headless: no ROS, GUI, or `cv2.imshow` imports. cv2 image processing (resize, medianBlur, connectedComponents) is fine. Keep it Python 3.10 compatible. ROS wrappers come later and live outside `mobius/`, like the desktop app in `app/`.
- There is no sensor hardware in a Claude session. Anything that touches a sensor can't be run, so never claim it was tested. Say what was checked instead (compiles, imports, `--help`, ran on samples).
- Something is recorded as hardware-verified in README.md or CLAUDE.md only when Luke pastes the real output of the run into the session. "It worked" without output is not enough. The list is in Hardware status below.
- The repo is public and shared with teammates. Never commit anything under a `samples/` folder (the photos show people's faces) or `data/recordings/`. Recordings are about 1.6 MB per second and the dev laptop's repo is in a synced folder, so `recordingsDir` in `config/local.json` can point outside the repo. Keep personal paths out of tracked files.
- `Year_1_Code/` is last year's ROS workspace by another student (github.com/Taba6704). It is gitignored reference material. Read it if useful, never modify or commit it.
- All detector and tracker thresholds live in `config/default.json`. No magic numbers in the detectors.

## Hardware status

- Run on real hardware: `tools/surveys/oakt_survey.py`, `tools/surveys/oak4_survey.py`, `tools/surveys/mid40_survey.py`. Their reports are in `data/surveys/`. Nothing else.
- Never run on hardware: `mobius/sources/oakt.py`, `mobius/sources/mid40.py`, `tools/run_oakt.py` and `tools/run_mid40.py` on a live sensor, their `--show` windows and `m` key, and the desktop app with a camera or by hand on a real display.
- Earlier versions of these docs said the live OAK-T source and the desktop app had been checked on hardware. That was wrong: the answers were given before anything was tested. Commits 8c716a7 and 9df36a2 carry that mistake in their messages.

## Code style

Match the survey scripts in `tools/surveys/`.

- camelCase for functions and variables, UPPER_CASE constants at the top of the file
- small plain functions and simple classes; no abstract base classes, no framework layers
- minimal comments, no docstring blocks, no type-annotation clutter
- argparse for scripts, pathlib for paths

## Environment

- `.venv` is Python 3.13 (`py -3.13 -m venv .venv`). Run everything with `.venv\Scripts\python.exe`.
- `requirements-app.txt` adds PySide6-Essentials 6.12.0 (Qt widgets without the add-on modules) for the desktop app. `requirements.txt` stays the headless install.
- depthai 3.12.0 installs on every Python on the dev laptop. 3.13 was chosen because fresh venvs from the laptop's 3.10.0 and 3.11.0 installs can't reach PyPI (their bundled pip fails certificate checks), and pytest 9.2 crashes on 3.10.0.
- requirements.txt currently resolves to OpenCV 5.0. Ubuntu 22.04 has OpenCV 4.x. The detector gave identical output on the survey samples under OpenCV 5.0 and 4.14. In OpenCV 5, `cv2.putText` thickness changes glyph width, so don't draw outlined text by overlaying two thicknesses.

## Commands

```
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m compileall -q tools mobius app
.venv\Scripts\python.exe -m app --samples data/surveys/oakt_survey_20261105_152715
.venv\Scripts\python.exe tools/run_oakt.py --samples data/surveys/oakt_survey_20261105_152715 --noShow
.venv\Scripts\python.exe tools/run_oakt.py --replay <folder path, or folder name in recordingsDir> --noShow
.venv\Scripts\python.exe tools/run_mid40.py --samples data/surveys/mid40_survey_20261110_152650 --noShow
```

## Layout

- `mobius/detection.py`: the `Detection` record all three detectors output. `toDict`/`fromDict` for JSON lines.
- `mobius/geometry.py`: `pixelToBearing` (pinhole) and `xyzToBearing` (Livox frame).
- `mobius/specs.py`: measured sensor constants from the surveys.
- `mobius/config.py`: `loadConfig()` reads `config/default.json`, overridden by the gitignored `config/local.json`. OAK 4 address `null` means auto-discover. `recordingsDir(config)` returns the recordings folder: the `recordingsDir` setting, default `data/recordings`, relative paths taken from the repo root.
- `mobius/sources/`: frame sources. The thermal ones are generators of `ThermalFrame` (`seq`, `tHost`, `tDevice`, `temps` as float32 deg C, 192 rows x 256 columns), the lidar ones of `LidarFrame` (see Lidar pipeline). Both classes are in `frame.py`.
  - `oakt.py`: `oaktFrames(ip, yieldIdle=False)`, live. The only module that imports depthai, so import it lazily.
  - `mid40.py`: `mid40Frames(sensorIp, hostIp, sliceS, yieldIdle=False, ports=None)`, live lidar. Plain sockets, no vendor SDK.
  - `replay.py`: `replayFrames(folder)` (either sensor), `Recording(folder)` and `LidarRecording(folder)` (random access: `len()`, `[i]`, `close()`), `openRecording(folder)`, `recordingSensor(folder)`, `paceFrames(frames)`, `readMarkers(folder)`, `findRecording(name, root)` (a path, or a folder name inside the recordings folder).
  - `samples.py`: `sampleFrames(folder)` for `data/surveys/oakt_survey_*/samples/*_thermal.npy`, and `lidarSampleFrames(folder)` for `data/surveys/mid40_survey_*/samples/*_cloud.npy` (float32 N x 4 in metres, the returns of one second, saved once a second, no shot count).
- `mobius/recorder.py`: `Recorder(name, config, sensor="oakt" or "mid40")` writes `<recordingsDir>/<name>_<timestamp>/`. The folder is created on the first frame, never before, so a failed connection leaves no empty folder.
- `mobius/detectors/thermal.py`: `ThermalDetector(settings).detect(frame)` returns a list of `Detection`. `detector.info` holds `valid`, `medianC`, `noiseC`, `thresholdC` for the last frame.
- `mobius/detectors/lidar.py`: `LidarDetector(settings).detect(frame)` takes one slice and returns a list of `Detection` with `rangeM`.
- `mobius/tracker.py`: `Tracker(settings).update(detections, tHost)` sets `trackId` on confirmed detections. Works for any sensor. Optional `rangeGateM`.
- `tools/run_oakt.py` and `tools/run_mid40.py`: run a detector + tracker on live, replay, or samples. The only places `cv2.imshow` is used.
- `app/`: the desktop app, see Desktop app below.
- `tools/surveys/`: survey scripts and thermal viewers. They write to `data/surveys/<name>_<timestamp>/`.
- `data/surveys/`: survey outputs. Reports, csv, and json are tracked; `samples/` is not.
- `tests/`: pytest. The survey-samples tests skip when the samples are not on the machine. `fake_mid40.py` is the fake lidar the tests talk to.

## Conventions

- Bearings: `azDeg` positive = target to the right, `elDeg` positive = up, (0, 0) = straight ahead along the sensor's optical axis.
- `pixelToBearing` takes x, y with (0, 0) at the top-left corner of the image and (width, height) at the bottom-right, so the middle of pixel column i is i + 0.5.
- `pixelToBearing` and `xyzToBearing` give the same az/el for the same ray (el is measured from the horizontal plane, not as a separate vertical tangent). Both accept numbers or numpy arrays.
- Livox frame: x forward, y left, z up. Pass meters to get `rangeM` in meters (the raw packets are mm).
- `Detection.tHost` is `time.monotonic()` seconds when the frame reached the computer. It is only comparable within one run.
- `Detection.rangeM` is None when the sensor can't measure range. `trackId` is None until a tracker sets it.
- OAK 4 color: the camera reports VFOV 53.24 for its full 4:3 sensor. The 1920x1080 output is 16:9, and its VFOV is 41.18, calculated from the calibrated fx (1437.5 px). Use `OAK4_COLOR_VFOV_DEG` with 1080p frames. This has not been checked against a real target.

## Thermal pipeline

- The detector must behave the same on live frames and on a recording. Frames are float16 on the camera, float32 in memory, float16 on disk, so the round trip is exact. Keep anything that changes detector output out of the sources.
- Recording folder: `thermal.f16` (raw little-endian float16, frames back to back, readable with `numpy.memmap`), `frames.csv` (`seq`, `tHost`, `tDevice`), `markers.csv` (`tHost`, `note`), `meta.json`, and `detections.jsonl` from the run tool. Files are flushed every frame so a crash keeps what was recorded.
- Detector steps: reject frames with median below `minValidMedianC`; background = shrink 4x, 5x5 median, scale back up; contrast = frame minus background; threshold = max(`kSigma` x 1.4826 x MAD of the contrast, `minDeltaC`); connected components with area limits; one Detection per blob.
- `extra` on a thermal detection: `peakDeltaC` (signed, negative for cold blobs), `peakTempC`, `areaPx`, `boxPx` as [x, y, w, h].
- The background step absorbs anything wider than about 20 px in both directions, so a close person shows up as several edge and hot-spot blobs, not one. Something thinner than about 10 px in one direction keeps its contrast however long it is. That is expected: the detector is built for small targets at range.
- The tracker uses `tHost`, never frame counts. Track ids are handed out when a track is confirmed. The survey samples are 1 frame per second, so nothing gets confirmed on them.
- The defaults (`kSigma` 4, `minDeltaC` 2.0, `maxAreaPx` 400, `scoreSpanC` 4.0, `gateDeg` 3.0, `dropAfterS` 1.0) come from indoor frames or are first guesses. They will change once there is water data.
- The live source (`mobius/sources/oakt.py`) has never been run on the camera. Its pipeline lines (Thermal node, `temperature` output, float16 frames) follow `tools/surveys/oakt_survey.py`, which has.

## Lidar pipeline

- The Mid-40 has no frames. 100,000 shots per second arrive as 1000 UDP packets of 100 points (x, y, z in mm, reflectivity 0-255, single return; a shot with no return is 0, 0, 0). The source cuts the stream into `LidarFrame` slices of `mid40.sliceS` (0.1 s) by host time.
- `LidarFrame`: `seq`, `tHost` (`time.monotonic()` when the slice closed), `tDevice` (first packet of the slice, seconds since sensor power-on), `points` float32 N x 4 (x, y, z in metres, reflectivity) holding real returns only, `nShots`, `nReturns`, `status` (the status code from the packet header). `nShots` is None when the source does not know it (survey samples).
- `mobius/sources/mid40.py`: `mid40Frames(sensorIp, hostIp, sliceS, yieldIdle, ports)`. One reader thread sends the 1 Hz heartbeat, reads packets and builds slices. `sensorIp` None means discover by broadcast. Stopping sends stop sampling and disconnect, then closes the sockets. Errors (ports, handshake, sensor state, no point packets for 5 s) are raised to the caller as RuntimeError.
- The protocol code in `mid40.py` (framing, CRC16 seed 0x4C49, CRC32 seed 0x564F580A, discovery, handshake, heartbeat, start/stop sampling, point packets) is a copy of `tools/surveys/mid40_survey.py`, which ran on the real sensor. `tests/test_mid40_source.py` checks the two agree. Do not rewrite it from memory, and do not change the survey script.
- Ports: broadcast 55000, sensor 65000, host cmd 56001, data 57001, imu 58001 (`mid40.PORTS`). `ports=` overrides them; the tests use free localhost ports.
- `tests/fake_mid40.py` is a fake sensor for the tests, built from the survey script's framing code. It answers the handshake and heartbeat and sends point packets. It proves the source's logic, not that the real sensor accepts it.
- The detector must behave the same live and on a recording. Points are float32 metres made from the sensor's integer mm by `lidarPoints`; a recording stores the mm (`lidarRaw`) and replay runs them through `lidarPoints` again, so the values are identical. Points that were never on the 1 mm grid do not round-trip exactly.
- Lidar recording folder: `points.bin` (13-byte records: x, y, z int32 mm, reflectivity uint8, returns only), `frames.csv` (`seq`, `tHost`, `tDevice`, `nShots`, `nReturns`, `status`, `pointStart` = index of the slice's first point), `markers.csv`, `meta.json` (`sensor` is `mid40`), `detections.jsonl` from the run tool. `meta.json`'s `sensor` decides how a folder is read: `openRecording` and `replayFrames` handle both, `Recording` is thermal only, `LidarRecording` is lidar only, and each raises ValueError on the other kind.
- Detector steps (`mobius/detectors/lidar.py`): keep the slices of the last `windowS`; range gate and optional height band; top-down grid of `cellM` cells (x forward, y left); close `closeCells`-cell gaps; connected cells are a group; drop groups under `minPoints` or with a footprint over `maxSizeM`; one Detection per group, sorted by point count.
- `extra` on a lidar detection: `nPoints`, `minM` and `extentM` as [x, y, z] (the group's box), `meanRefl`, `maxRefl`, `nRetro`. az, el and `rangeM` come from the centroid, `widthDeg`/`heightDeg` from the spread of the points' bearings.
- `detector.info`: `windowPoints`, `gatedPoints`, `shots`, `returns`, `returnFraction`, `groups`, `droppedSmall`, `droppedSize`. `detector.cloud` is the gated window (for drawing). The window restarts when `tHost` goes backwards; `reset()` clears it.
- Known limit: collecting points for a second assumes the sensor is not turning. On the boat a yaw of 10 degrees per second smears a target at 50 m across almost 9 m, more than `maxSizeM`, so it would be dropped. This needs motion compensation from the GPS compass heading before it works under way. Bench and pool tests are static, so it is fine for now.
- Grouping is top-down, so anything standing on a surface that returns (floor, pool deck) joins that surface and is dropped with it. Indoors the whole room is one group: the survey samples give 0 detections with the defaults, and about one per sample with `zMinM` 0.0, `zMaxM` 1.0. Do not tune the defaults to indoor data.
- The lidar defaults (`windowS` 1.0, `cellM` 0.2, `minPoints` 3, `maxSizeM` 1.5, `scorePoints` 20, `closeCells` 1, tracker `rangeGateM` 2.0) are first guesses. The survey estimated about 26 shots per second on a 0.25 m target at 25 m and about 7 at 50 m.
- The tracker's `rangeGateM` applies only when both the track and the detection have a range, so thermal tracking is unchanged.
- Not yet run on the sensor: all of `mobius/sources/mid40.py` against the real Mid-40 (connection, heartbeat, slices, stopping), `tools/run_mid40.py` live, and its `--show` window and `m` key.

## Desktop app

- `app/` is the development UI (PySide6 widgets, no web views). It is not for the boat. `mobius/` must never import from `app/` or from PySide6; `tests/test_session.py` checks that in a subprocess.
- `app/session.py`: `ThermalSession(config)`, plain Python, no Qt. It owns the source, detector, tracker and recorder. `step()` handles one frame and returns a `Result` (`frame`, `detections`, `info`, `stats`) or None. A source is a stream (live camera, frames come when they come) or a clip (recording or samples, any frame by number). `startLive`, `startReplay`, `startSamples`; `startStream` and `startClip` take any iterator or sequence of frames, which is what the tests use.
- `app/worker.py`: `SessionWorker` runs any session with `step()`, `wantsStep()`, `delayS()`, `status()`, `close()` on a QThread. The window reaches the session only through the queued `call(name, args)` signal, so the session is touched by one thread. Never call a session method from the window.
- `app/thermal_panel.py` (controls and wiring) and `app/thermal_view.py` (QImage + QPainter drawing; cv2 only makes the colormap). `app/window.py` has one tab per sensor: a new sensor is a new panel class with its own session, added with `addPanel`. A panel is a QWidget with `shutdown()`.
- `app/settings.py`: `saveLocal(config)` writes the thermal and tracker values that differ from `default.json` into `local.json` and keeps its other keys.
- Replay pacing is done by the worker's timer from `session.delayS()`; the session never sleeps. Seeking and looping reset the tracker. When a clip is paused, `setSettings` re-runs the frame on screen from a copy of the tracker taken before that frame, so repeats don't add hits.
- The app passes `yieldIdle=True` to `oaktFrames`, which then yields None every 0.2 s while no frame arrives. That keeps the worker free during the connection. Stopping or closing during a connection attempt waits for the reader thread (up to `JOIN_TIMEOUT`, 5 s).
- App recordings have no `detections.jsonl`. Only `tools/run_oakt.py` writes that file.
- `tests/test_app_window.py` runs the real window with `QT_QPA_PLATFORM=offscreen` and skips without PySide6. On Windows the offscreen platform has no fonts (text is drawn as boxes), so it tests wiring, not looks. To look at the window from a script, use the normal platform with `window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)`, then `window.grab().save(path)`.
- The app has never been used by hand on a real display or with the camera. It has been run on the survey samples from scripts, and screenshots of it were looked at.

## Sensor gotchas

- OAK-T thermal reads about -30 C for roughly the first 5 s after start (80 of 435 frames in the survey). Frame spacing is uneven (58 ms median, up to 650 ms).
- OAK cameras accept one connection at a time. OAK Viewer must be closed.
- Mid-40 setup: the laptop's Ethernet adapter needs a static address on the sensor's subnet (config has sensor 192.168.1.67 and host 192.168.1.230). Livox Viewer must be closed because it holds UDP 55000, the discovery broadcast port. Norton firewall blocks the sensor on the dev laptop until python is allowed.
- Mid-40: no IMU. Timestamps count from power-on, with no shared clock with the OAKs. In the survey the device timestamp jumped by about 298 s a few packets after sampling started, so do not difference `tDevice` across the start.
- Water: thermal only sees what is above the surface. The lidar gets almost no return from water, so over water the cloud is mostly empty and returns are the signal.
- Existing recorded samples are all indoors. No over-water data exists yet.
