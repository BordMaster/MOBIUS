# MOBIUS

MOBIUS (MOB Identification & Unified Sensing) is the perception system for MOB-SEA, an Embry-Riddle senior capstone USV that finds a person in the water and brings them a flotation device. The requirement is to detect a person at 50 m.

Three sensors each get their own person detector, and the detections are then fused by bearing:

- Luxonis OAK-T: thermal (256x192) + color. Finds the target at range.
- Livox Mid-40 lidar (a Livox HAP replaces it later). Finds the target at range.
- Luxonis OAK 4 D Pro: color + stereo depth, runs a neural net on the camera. Confirms the target and ranges it up close.

Roadmap: foundation (done), OAK-T detector + recorder/replay (done), desktop app with the Thermal tab (done, not yet run on the camera), Mid-40 detector, OAK 4 detector, fusion. Build only the stage that was asked for.

## Rules

- Development is on a Windows 11 laptop in plain Python. The final target is a LattePanda running Ubuntu 22.04 with ROS 2 Humble (Python 3.10). The desktop app in `app/` is for development and is left off the final system.
- Everything under `mobius/` must run headless: no ROS, GUI, or `cv2.imshow` imports. cv2 image processing (resize, medianBlur, connectedComponents) is fine. Keep it Python 3.10 compatible. ROS wrappers come later and live outside `mobius/`, like the desktop app in `app/`.
- There is no sensor hardware in a Claude session. Anything that touches a sensor can't be run, so never claim it was tested. Say what was checked instead (compiles, imports, `--help`, ran on samples).
- The repo is public and shared with teammates. Never commit anything under a `samples/` folder (the photos show people's faces) or `data/recordings/`. Recordings are about 1.6 MB per second and the dev laptop's repo is in a synced folder, so `recordingsDir` in `config/local.json` can point outside the repo. Keep personal paths out of tracked files.
- `Year_1_Code/` is last year's ROS workspace by another student (github.com/Taba6704). It is gitignored reference material. Read it if useful, never modify or commit it.
- All detector and tracker thresholds live in `config/default.json`. No magic numbers in the detector.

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
```

## Layout

- `mobius/detection.py`: the `Detection` record all three detectors output. `toDict`/`fromDict` for JSON lines.
- `mobius/geometry.py`: `pixelToBearing` (pinhole) and `xyzToBearing` (Livox frame).
- `mobius/specs.py`: measured sensor constants from the surveys.
- `mobius/config.py`: `loadConfig()` reads `config/default.json`, overridden by the gitignored `config/local.json`. OAK 4 address `null` means auto-discover. `recordingsDir(config)` returns the recordings folder: the `recordingsDir` setting, default `data/recordings`, relative paths taken from the repo root.
- `mobius/sources/`: frame sources. Each is a generator of `ThermalFrame` (`seq`, `tHost`, `tDevice`, `temps` as float32 deg C, 192 rows x 256 columns).
  - `oakt.py`: `oaktFrames(ip, yieldIdle=False)`, live. The only module that imports depthai, so import it lazily.
  - `replay.py`: `replayFrames(folder)`, `Recording(folder)` (random access: `len()`, `[i]`, `close()`), `paceFrames(frames)`, `readMarkers(folder)`, `findRecording(name, root)` (a path, or a folder name inside the recordings folder).
  - `samples.py`: `sampleFrames(folder)` for `data/surveys/oakt_survey_*/samples/*_thermal.npy`.
- `mobius/recorder.py`: `Recorder` writes `<recordingsDir>/<name>_<timestamp>/`. The folder is created on the first frame, never before, so a failed connection leaves no empty folder.
- `mobius/detectors/thermal.py`: `ThermalDetector(settings).detect(frame)` returns a list of `Detection`. `detector.info` holds `valid`, `medianC`, `noiseC`, `thresholdC` for the last frame.
- `mobius/tracker.py`: `Tracker(settings).update(detections, tHost)` sets `trackId` on confirmed detections. Works for any sensor.
- `tools/run_oakt.py`: runs detector + tracker on live, replay, or samples. The only place `cv2.imshow` is used.
- `app/`: the desktop app, see Desktop app below.
- `tools/surveys/`: survey scripts and thermal viewers. They write to `data/surveys/<name>_<timestamp>/`.
- `data/surveys/`: survey outputs. Reports, csv, and json are tracked; `samples/` is not.
- `tests/`: pytest. The survey-samples test skips when the samples are not on the machine.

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
- The live source (`mobius/sources/oakt.py`) was run on the camera in three indoor bench runs in November 2026, reported as working with no changes needed. Nothing has been run over water.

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
- Not yet run on the camera: the app's live source (`startLive`, `yieldIdle`), Record and Marker on real frames. They were run on fake streams. The app has not been used on a real display by a person.

## Sensor gotchas

- OAK-T thermal reads about -30 C for roughly the first 5 s after start (80 of 435 frames in the survey). Frame spacing is uneven (58 ms median, up to 650 ms).
- OAK cameras accept one connection at a time. OAK Viewer must be closed.
- Mid-40: discovery broadcast is on UDP 55000, so Livox Viewer must be closed. Norton firewall blocks it on the dev laptop. No IMU. Timestamps count from power-on, with no shared clock with the OAKs.
- Water: thermal only sees what is above the surface. The lidar gets almost no return from water, so over water the cloud is mostly empty and returns are the signal.
- Existing recorded samples are all indoors. No over-water data exists yet.
