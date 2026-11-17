# Test day runbook

For the first hardware test with all three sensors. Follow it top to bottom.

**Read this first.** Only the three survey scripts in `tools/surveys/` have ever run on the sensors. The run tools (`tools/run_oakt.py`, `tools/run_mid40.py`, `tools/run_oak4.py`) and `tools/preflight.py` have only run against test data and fake sensors. Expect the first live run of each to be the real test of that tool. That is why every sensor starts with its survey script: if the survey works and the run tool does not, the problem is in the run tool, and the survey script still collects data.

All commands are typed in PowerShell, in the repo folder, with the venv active:

```powershell
.venv\Scripts\Activate.ps1
```

## 1. The night before

### 1.1 Put recordings outside OneDrive

A recording is 1.3 to 3.5 MB per second, and the repo folder is synced by OneDrive. Create `config/local.json` with a folder that is not synced:

```json
{
  "recordingsDir": "C:/mobius_recordings"
}
```

Use forward slashes. The folder is created for you by the preflight step.

### 1.2 Fetch the OAK 4 model

Needs the internet, so do it at home:

```powershell
python tools/run_oak4.py --fetchModel
```

It should end with two `loads:` lines and `the OAK 4 will try them in this order`. One model is the copy from last year's code, the other is downloaded from the Luxonis model zoo into `.depthai_cached_models/`. With neither, the OAK 4 still records color and depth but has no person boxes.

### 1.3 Give the Ethernet port both addresses

The two OAK cameras need the PC at `169.254.x.x` (mask `255.255.0.0`). The Mid-40 needs it at `192.168.1.230` (mask `255.255.255.0`). One port can hold both, so nothing has to be changed between sensors. In a PowerShell window opened with **Run as administrator**:

```powershell
netsh interface ipv4 set address name="Ethernet" source=static address=169.254.1.10 mask=255.255.0.0
netsh interface ipv4 add address name="Ethernet" address=192.168.1.230 mask=255.255.255.0
```

`Ethernet` is the adapter's name on the dev laptop; `ipconfig` shows the name on another PC. Check what is set:

```powershell
netsh interface ipv4 show addresses "Ethernet"
```

While no cable is plugged in, `ipconfig` shows the port as `Media disconnected` and without addresses. That is normal. They appear when a powered sensor is connected.

To go back to normal after the test (administrator again):

```powershell
netsh interface ipv4 set address name="Ethernet" source=dhcp
```

The surveys were run with the port on that normal setting for the two OAK cameras (Windows then gives the port a 169.254 address by itself, about a minute after a camera is plugged in), and with 192.168.1.230 set by hand for the Mid-40. If the two-address setup gives trouble on the day, go back to what the surveys used.

### 1.4 Close the vendor programs

- **OAK Viewer** must be closed. An OAK camera accepts one connection at a time.
- **Livox Viewer** must be closed. It holds UDP port 55000, which the Mid-40 announces itself on.

### 1.5 Firewall

Norton has to let Python receive from the sensors. If it asks when a script first runs, allow it. The Python that needs the permission is the one the venv points to:

```powershell
python -c "import sys; print(sys.base_prefix)"
```

### 1.6 Check the PC

```powershell
python -m pytest
python tools/preflight.py --noSensors
```

pytest should end with `194 passed`. Preflight should show `PASS` on every line, including `OneDrive: recordingsDir is not in a OneDrive folder`. If that line is a `WARN`, step 1.1 did not take.

## 2. Preflight, on site

Plug in and power one sensor, wait a minute, then check only that sensor:

```powershell
python tools/preflight.py --oakt
python tools/preflight.py --oak4
python tools/preflight.py --mid40
```

Without a flag it checks all three. Every line starts with `PASS`, `WARN` or `FAIL`, and a `FAIL` says what to check. It makes no connection to a camera, it only looks for it, so it is safe to run at any time.

| Line | What a FAIL usually means |
| --- | --- |
| `OAK network` | No `169.254.x.x` address: cable not plugged in, sensor not powered, or step 1.3 not done. |
| `Mid-40 network` | No `192.168.1.x` address: same causes. |
| `OAK-T` | Camera not powered or still booting (wait, then run it again), or OAK Viewer is open. |
| `OAK 4` | Same. Give it a full minute after power-on before deciding it is missing. |
| `Mid-40` | `could not listen for the sensor on UDP 55000`: Livox Viewer is open. `no broadcast heard`: power, cable, address, or the firewall. |

Do not start a sensor before its preflight line is `PASS`.

## 3. Each sensor, one at a time

The order for every sensor is the same:

1. the survey script, which is known to work
2. the run tool with a window
3. the recorded captures from the list in section 4

### 3.1 OAK-T (thermal)

```powershell
python tools/preflight.py --oakt
python tools/surveys/oakt_survey.py --seconds 30
```

The survey opens preview windows, runs 30 s, prints a report and saves it under `data/surveys/oakt_survey_<time>/`. If it fails, fix that before going on: the run tool will not do better.

```powershell
python tools/run_oakt.py --show --seconds 20
```

A window with the thermal image, boxes on warm spots, and a green track number on anything followed for a few frames. It closes by itself after 20 s; `q` closes it sooner. The first 5 s or so are a blank or wrong image: the sensor reads about -30 C while it warms up, and the tool counts those frames as `invalid`.

Then the captures (section 4), for example:

```powershell
python tools/run_oakt.py --record oakt_empty --seconds 35 --note "empty scene"
python tools/run_oakt.py --record oakt_10m --seconds 35 --note "person at 10 m"
```

35 s, not 30, to make up for the warm-up. Without `--show` the tool prints one line per second and a `done:` line at the end. A good run ends with something like `done: 500 frames, 80 invalid, 0 dropped, ... detections`: around 15 frames per second, with `invalid` only from the first few seconds.

If the camera is not at the address in the config: `--ip <address>`.

### 3.2 Mid-40 (lidar)

```powershell
python tools/preflight.py --mid40
python tools/surveys/mid40_survey.py --seconds 30
```

```powershell
python tools/run_mid40.py --show --seconds 20
```

One window, two views: left is the view out of the sensor, right is from above with range rings. Boxes are groups small enough to be a person. Pointed at open water or sky it is nearly empty, and that is right.

```powershell
python tools/run_mid40.py --record mid40_empty --seconds 30 --note "empty scene"
python tools/run_mid40.py --record mid40_10m --seconds 30 --note "person at 10 m"
```

A good run ends with `done: 300 slices, ... returns, ... % of shots returned, ... detections`: 10 slices per second.

Expect **no detections on land**. The detector drops anything that touches a large surface, so a person standing on the ground is dropped together with the ground. That is a limit of the detector, not a broken run. The recording still holds every return, and that is what matters today.

If the sensor is not at the address in the config, let the tool find it:

```powershell
python tools/run_mid40.py --discover --show --seconds 20
```

### 3.3 OAK 4 D Pro (color, depth, person boxes)

```powershell
python tools/preflight.py --oak4
python tools/surveys/oak4_survey.py --seconds 30
```

```powershell
python tools/run_oak4.py --show --seconds 20
```

Starting takes longer than the other two sensors: the tool has to find the camera, connect and load the model. The window shows the color image. A person gets a white box with `person`, the confidence and the range, and a green box with a track number once followed. Grey boxes are other things the camera's network found. The bar on top shows `nn boxes` and `depth`; either one saying `off` means that stream is not running.

```powershell
python tools/run_oak4.py --record oak4_empty --seconds 30 --note "empty scene"
python tools/run_oak4.py --record oak4_10m --seconds 30 --note "person at 10 m"
```

A good run ends with:

```
done: 300 frames, 0 dropped, 150 with depth, 300 with nn results, ... detections, ... with a range
recorded 300 frames (150 with depth), ... MB, ... MB/s, 0 left out by the recorder
```

Depth on half the frames is intended. Range only shows up to 20 m.

**This tool tries to keep going with less.** These lines are not crashes:

| Line | Meaning | What to do |
| --- | --- | --- |
| `the camera did not start with color + depth + nn (...)` then `trying again with ...` | The camera refused that combination. The tool reconnects and tries the next one. A try can take half a minute. | Wait. Copy the lines for Claude. |
| `nn off: ...` | No person boxes this run. Color and depth are still recorded. | Carry on recording. |
| `depth off: ...` or `depth: nothing received ...` | No depth this run, so no range. | Carry on recording. |
| `color: camera says ... <-- DIFFERENT` at the end | The camera's field of view is not what the bearing maths assumes. Recordings are fine. | Copy the line for Claude. |

To skip a stream on purpose, which also starts faster:

```powershell
python tools/run_oak4.py --noNn --show --seconds 20
python tools/run_oak4.py --noDepth --show --seconds 20
python tools/run_oak4.py --noNn --noDepth --record oak4_color_only --seconds 30 --note "color only"
```

Use `--note` for markers with this tool. The `m` key works too, but typing a note for more than 3 s makes it drop frames.

## 4. Capture list

Repeat for each sensor. Replace `<tool>` with `run_oakt`, `run_mid40` or `run_oak4`, `<sensor>` with `oakt`, `mid40` or `oak4`, and use the distances you measured out.

| # | Scene | Command |
| --- | --- | --- |
| 1 | Nobody in view | `python tools/<tool>.py --record <sensor>_empty --seconds 30 --note "empty scene"` |
| 2 | Person at 5 m | `python tools/<tool>.py --record <sensor>_5m --seconds 30 --note "person at 5 m"` |
| 3 | Person at 10 m | `python tools/<tool>.py --record <sensor>_10m --seconds 30 --note "person at 10 m"` |
| 4 | Person at 20 m | `python tools/<tool>.py --record <sensor>_20m --seconds 30 --note "person at 20 m"` |
| 5 | Person at 30 m | `python tools/<tool>.py --record <sensor>_30m --seconds 30 --note "person at 30 m"` |
| 6 | Person at 50 m | `python tools/<tool>.py --record <sensor>_50m --seconds 30 --note "person at 50 m"` |

Rules that make the data usable later:

- Start the command first, then have the person hold still at the mark. `--seconds` counts from the first frame, not from when you press Enter.
- Put what is true in the note: the distance, and anything unusual (`person at 20 m, sitting`, `sun behind target`).
- For the OAK-T use `--seconds 35`.
- After each capture, look for `recording to ...` at the top and a `done:` line with a sensible frame count at the bottom. No `done:` line or zero frames means that capture is missing: repeat it.
- Add `--show` to a capture to watch while it records, once the `--show` step for that sensor has worked.

Each capture makes one folder, `<name>_<date>_<time>`, in the recordings folder. A capture that never got a frame makes no folder.

## 5. When a run tool fails

1. **Copy everything** from the command you typed down to the last line, including the whole traceback if there is one. Paste it into a text file or straight into Claude Code. Do this before retrying, the next command scrolls it away.
2. **Run that sensor's preflight line again.** If it is now `FAIL`, it is power, cable, address or a viewer, not the tool.
3. **Try the tool once more without the window** (drop `--show`). If that works, record that way.
4. **OAK 4 only:** try `--noNn`, then `--noDepth`, then both.
5. **If it still fails, collect data with the survey script.** It is the code that is known to work:

```powershell
python tools/surveys/oakt_survey.py --seconds 30
python tools/surveys/oak4_survey.py --seconds 30
python tools/surveys/mid40_survey.py --seconds 30
```

Run it once per scene in the capture list. A survey has no `--note`, so write down which folder (`data/surveys/<sensor>_survey_<time>`) was which distance. It saves about one frame per second, not every frame, plus a report. That is less than a recording, but it is real data from the day.

Add `--noShow` to a survey script if its preview windows are the problem.

## 6. After the test

**Where the data is.** Recordings are in the folder from step 1.1, one folder per capture. Survey runs are in `data/surveys/` inside the repo. Do not move or rename either before the next Claude Code session.

**Look at a recording.** Use the folder name printed by the capture:

```powershell
python tools/run_oakt.py --replay <folder name> --show --paced
python tools/run_mid40.py --replay <folder name> --show --paced
python tools/run_oak4.py --replay <folder name> --show --paced
```

`--paced` plays at the recorded speed. Each tool only opens its own sensor's recordings and says so otherwise. The note you gave is printed as `marker: ...` when the replay starts.

**Put the network back** with the last command in step 1.3.

**What to bring back to Claude Code.** Nothing is recorded as working on hardware until its real output has been pasted in, so for each sensor paste:

1. the output of its `preflight` line
2. the full output of the first `--show` run and of one capture, even if they worked
3. every traceback and every `off:`, `did not start` or `DIFFERENT` line
4. which capture folders exist and anything about them the notes do not say
5. if you fell back to a survey script: which survey folder was which scene

The recordings themselves stay on the laptop. They are large and they show people. Claude Code reads them from the recordings folder.
