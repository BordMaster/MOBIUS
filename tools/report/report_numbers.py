import argparse
import io
import json
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from mobius.config import loadConfig, recordingsDir
from mobius.geometry import xyzToBearing
from mobius.sources.replay import LidarRecording

THERMAL = "oakt_dummy_chair_20261117_143914"
THERMAL_QUICK = "oakt_quicktest_20261117_142012"
OAK4 = "oak4_dummy_chair_20261117_144538"
MID40 = "mid40_dummy_chair_20261117_150103"
POSTER_THERMAL_FRAME = 600
HEAT_PACK_GATE_DEG = 3.0
# lidar boxes picked by hand on 2026-11-17 (the same ones make_poster_images.py used):
# az min, az max, el min, el max, range min, range max
DUMMY_AND_CHAIR = (-10.5, 8.5, -13.0, 6.5, 1.65, 2.2)
DUMMY_BACK = (-5.0, 0.0, -6.0, -1.0, 1.65, 2.2)
CODE_FOLDERS = ["mobius", "app", "tools", "tests"]
NOT_CODE = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENCODING, tokenize.ENDMARKER}
MB = 1e6


def readJsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def spread(values, digits=2):
    v = np.asarray(values, float)
    p5, p50, p95 = np.percentile(v, [5, 50, 95])
    return (f"median {p50:.{digits}f}, min {v.min():.{digits}f}, max {v.max():.{digits}f}, "
            f"p5 {p5:.{digits}f}, p95 {p95:.{digits}f} (n {len(v)})")


def duration(t):
    return (t[-1] - t[0]) * len(t) / (len(t) - 1)


def folderBytes(folder):
    return sum(p.stat().st_size for p in folder.iterdir() if p.is_file())


def sizeLines(folder, files, seconds):
    out = []
    for name in files + ["(whole folder)"]:
        size = folderBytes(folder) if name.startswith("(") else (folder / name).stat().st_size
        out.append(f"  {name}: {size / MB:.1f} MB, {size / MB / seconds:.2f} MB/s, {size / MB / seconds * 60:.0f} MB/min")
    return out


def timing(t):
    gaps = np.diff(t)
    return (f"  frames {len(t)}, tHost span {t[-1] - t[0]:.2f} s, duration (span x n/(n-1)) {duration(t):.2f} s, "
            f"rate {(len(t) - 1) / (t[-1] - t[0]):.2f} per s, spacing median {np.median(gaps) * 1000:.0f} ms, "
            f"max {gaps.max() * 1000:.0f} ms")


def codeLines(text):
    lines = set()
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type not in NOT_CODE:
            lines.update(range(tok.start[0], tok.end[0] + 1))
    return len(lines)


def code(ref):
    print(f"[code] python files at {ref} (git show), lines that hold code: no blank lines, no comment lines")
    head = subprocess.run(["git", "log", "-1", "--format=%h %ad", "--date=iso", ref], cwd=REPO,
                          capture_output=True, text=True, check=True).stdout.strip()
    print(f"  {ref} is {head}")
    total = [0, 0, 0]
    for folder in CODE_FOLDERS:
        names = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref, "--", folder], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout.split()
        names = [n for n in names if n.endswith(".py")]
        count, physical = 0, 0
        for name in names:
            text = subprocess.run(["git", "show", f"{ref}:{name}"], cwd=REPO, capture_output=True,
                                  text=True, encoding="utf-8", check=True).stdout
            count += codeLines(text)
            physical += len(text.splitlines())
        inits = sum(1 for n in names if n.endswith("__init__.py"))
        print(f"  {folder}/: {len(names)} files ({inits} __init__.py), {count} code lines, {physical} lines in all")
        total = [total[0] + len(names), total[1] + count, total[2] + physical]
    print(f"  total: {total[0]} files, {total[1]} code lines, {total[2]} lines in all")


def thermal(root):
    folder = root / THERMAL
    rows = readJsonl(folder / "detections.jsonl")
    t = np.array([r["tHost"] for r in rows])
    seconds = duration(t)
    valid = [r for r in rows if r["valid"]]
    invalid = [r["seq"] for r in rows if not r["valid"]]
    print(f"[thermal] {THERMAL}")
    print(timing(t))
    print(f"  valid {len(valid)}, invalid {len(invalid)} (seq {invalid[0]} to {invalid[-1]})")
    print(f"  scene median C: {spread([r['medianC'] for r in valid])}")
    print(f"  noise C: {spread([r['noiseC'] for r in valid], 3)}")
    print(f"  threshold C: {spread([r['thresholdC'] for r in valid])}")
    print(f"  detections per valid frame: {spread([len(r['detections']) for r in valid], 0)}")
    poster = rows[POSTER_THERMAL_FRAME]
    main = max(poster["detections"], key=lambda d: d["extra"]["peakDeltaC"])
    print(f"  heat pack: track {main['trackId']}, centre az {main['azDeg']:.2f} el {main['elDeg']:.2f} in frame {POSTER_THERMAL_FRAME}")
    hits, tracked = [], 0
    for r in valid:
        near = [d for d in r["detections"]
                if np.hypot(d["azDeg"] - main["azDeg"], d["elDeg"] - main["elDeg"]) <= HEAT_PACK_GATE_DEG]
        if near:
            hits.append(max(near, key=lambda d: d["extra"]["peakDeltaC"]))
        tracked += any(d["trackId"] == main["trackId"] for d in r["detections"])
    print(f"  heat pack detected (within {HEAT_PACK_GATE_DEG} deg) in {len(hits)} of {len(valid)} valid frames, "
          f"tracked as track {main['trackId']} in {tracked} of {len(valid)} valid ({len(rows)} frames recorded)")
    untracked = [r["seq"] for r in valid if not any(d["trackId"] == main["trackId"] for d in r["detections"])]
    print(f"  valid frames without the track: seq {untracked}")
    print(f"  heat pack peak temp C: {spread([d['extra']['peakTempC'] for d in hits])}")
    print(f"  heat pack contrast C (peakDeltaC): {spread([d['extra']['peakDeltaC'] for d in hits])}")
    print(f"  heat pack az deg: {spread([d['azDeg'] for d in hits])}")
    print(f"  heat pack el deg: {spread([d['elDeg'] for d in hits])}")
    print(f"  heat pack area px: {spread([d['extra']['areaPx'] for d in hits], 0)}")
    e = main["extra"]
    print(f"  poster frame {POSTER_THERMAL_FRAME}: peakTempC {e['peakTempC']}, peakDeltaC {e['peakDeltaC']}, "
          f"az {main['azDeg']:.2f}, el {main['elDeg']:.2f}, areaPx {e['areaPx']}, boxPx {e['boxPx']}")
    others = {}
    for r in valid:
        for d in r["detections"]:
            if d["trackId"] is not None and d["trackId"] != main["trackId"]:
                others.setdefault(d["trackId"], []).append(d)
    for tid, ds in sorted(others.items(), key=lambda kv: -len(kv[1]))[:3]:
        print(f"  track {tid}: {len(ds)} frames, az {np.median([d['azDeg'] for d in ds]):.1f}, "
              f"el {np.median([d['elDeg'] for d in ds]):.1f}, contrast {np.median([d['extra']['peakDeltaC'] for d in ds]):.1f} C")
    for line in sizeLines(folder, ["thermal.f16"], seconds):
        print(line)
    quick = readJsonl(root / THERMAL_QUICK / "detections.jsonl")
    tq = np.array([r["tHost"] for r in quick])
    print(f"[thermal] {THERMAL_QUICK}")
    print(timing(tq))
    for line in sizeLines(root / THERMAL_QUICK, ["thermal.f16"], duration(tq)):
        print(line)


def oak4(root, settings):
    folder = root / OAK4
    rows = readJsonl(folder / "detections.jsonl")
    t = np.array([r["tHost"] for r in rows])
    seconds = duration(t)
    print(f"[oak4] {OAK4}")
    print(timing(t))
    withDepth = sum(1 for r in rows if r["tDepth"] is not None)
    withNn = sum(1 for r in rows if r["camera"] is not None)
    print(f"  frames with a depth frame matched {withDepth}, with a network result {withNn}")
    withDet = [r for r in rows if r["detections"]]
    print(f"  frames with a person detection {len(withDet)} of {len(rows)} "
          f"(minConfidence {settings['minConfidence']}); first {withDet[0]['seq']}")
    first = [r["detections"][0] for r in withDet]
    print(f"  confidence: {spread([d['extra']['confidence'] for d in first])}")
    ranged = [d for d in first if d["rangeM"] is not None]
    print(f"  with a range {len(ranged)}")
    print(f"  rangeM: {spread([d['rangeM'] for d in ranged], 3)}")
    print(f"  depthM (along the axis): {spread([d['extra']['depthM'] for d in ranged], 3)}")
    print(f"  depth pixels used: {spread([d['extra']['depthPx'] for d in ranged], 0)}")
    print(f"  az deg: {spread([d['azDeg'] for d in first])}")
    print(f"  el deg: {spread([d['elDeg'] for d in first])}")
    print(f"  box w px: {spread([d['extra']['boxPx'][2] for d in first], 0)}, h px: {spread([d['extra']['boxPx'][3] for d in first], 0)}")
    tracks = {}
    for d in first:
        tracks[d["trackId"]] = tracks.get(d["trackId"], 0) + 1
    print(f"  track ids on the person: {tracks}")
    # the frame make_poster_images.py picked: newest depth, confidence within 0.01 of the best, range nearest the median
    conf = np.array([d["extra"]["confidence"] for d in first])
    medRange = float(np.median([d["rangeM"] for d in ranged]))
    cands = [i for i, r in enumerate(rows) if r["detections"] and r["detections"][0]["extra"]["depthAgeS"] == 0.0
             and r["detections"][0]["extra"]["confidence"] >= conf.max() - 0.01]
    index = min(cands, key=lambda i: abs(rows[i]["detections"][0]["rangeM"] - medRange))
    d = rows[index]["detections"][0]
    print(f"  poster frame {index}: confidence {d['extra']['confidence']}, rangeM {d['rangeM']:.3f}, "
          f"az {d['azDeg']:.2f}, el {d['elDeg']:.2f}, boxPx {d['extra']['boxPx']} "
          f"({len(cands)} candidate frames)")
    for line in sizeLines(folder, ["color.mjpeg", "depth.pngs"], seconds):
        print(line)
    print(f"  per color frame {(folder / 'color.mjpeg').stat().st_size / len(rows) / 1000:.0f} kB, "
          f"per depth frame {(folder / 'depth.pngs').stat().st_size / withDepth / 1000:.0f} kB")


def inBox(az, el, rng, box):
    a0, a1, e0, e1, r0, r1 = box
    return (az >= a0) & (az <= a1) & (el >= e0) & (el <= e1) & (rng >= r0) & (rng <= r1)


def mid40(root):
    folder = root / MID40
    rec = LidarRecording(folder)
    frames = [rec[i] for i in range(len(rec))]
    rec.close()
    t = np.array([f.tHost for f in frames])
    seconds = duration(t)
    shots = sum(f.nShots for f in frames)
    returns = sum(f.nReturns for f in frames)
    print(f"[mid40] {MID40}")
    print(timing(t))
    print(f"  shots {shots}, returns {returns}, returned {returns / shots * 100:.1f} %, "
          f"shots per s {shots / seconds:.0f}, returns per s {returns / seconds:.0f}")
    print(f"  status codes {sorted({f.status for f in frames})}")
    points = np.concatenate([f.points for f in frames])
    x, y, z, _ = points.T
    rng = np.sqrt(x * x + y * y + z * z)
    az, el = xyzToBearing(x, y, z)[:2]
    print(f"  all returns: range {spread(rng)}")
    box = inBox(az, el, rng, DUMMY_AND_CHAIR)
    back = inBox(az, el, rng, DUMMY_BACK)
    print(f"  dummy and chair box {DUMMY_AND_CHAIR}: {box.sum()} returns, {box.sum() / seconds:.0f} per s over "
          f"{seconds:.2f} s, {box.sum() / (len(frames) * 0.1):.0f} per s over {len(frames) * 0.1:.1f} s (294 x 0.1 s, the poster's divisor)")
    print(f"  back patch {DUMMY_BACK}: {back.sum()} returns, range {spread(rng[back], 3)}")
    print(f"  back patch centre: az {np.median(az[back]):.2f}, el {np.median(el[back]):.2f}")
    print(f"  dummy and chair centre: az {np.median(az[box]):.2f}, el {np.median(el[box]):.2f}")
    tDevice = np.array([f.tDevice for f in frames])
    print(f"  device time jump between slice 0 and 1: {tDevice[1] - tDevice[0]:.2f} s; "
          f"device span slices 1 to {len(frames) - 1}: {tDevice[-1] - tDevice[1]:.2f} s, host {t[-1] - t[1]:.2f} s")
    rows = readJsonl(folder / "detections.jsonl")
    print(f"  slices with a detection {sum(1 for r in rows if r['detections'])} of {len(rows)}")
    for line in sizeLines(folder, ["points.bin"], seconds):
        print(line)


parser = argparse.ArgumentParser(description="Print the numbers for the final report from the 2026-11-17 recordings")
parser.add_argument("--ref", default="main", help="git ref to count code lines at")
parser.add_argument("--only", default="code,thermal,oak4,mid40")
args = parser.parse_args()

config = loadConfig()
root = recordingsDir(config)
print(f"recordings folder: recordingsDir from the config")
jobs = {"code": lambda: code(args.ref), "thermal": lambda: thermal(root),
        "oak4": lambda: oak4(root, config["stereo"]), "mid40": lambda: mid40(root)}
for name in args.only.split(","):
    jobs[name]()
