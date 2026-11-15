import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import depthai as dai
import numpy as np

IP = "169.254.1.222"
SECONDS = 30
SAVE_EVERY = 1.0
RGB_SIZE = (1280, 720)
RGB_FPS = 10
IMU_HZ = 100
SCALE = 3
HIST_BINS = np.arange(-20.0, 160.5, 0.5)
OUT_ROOT = Path(__file__).resolve().parents[2] / "data" / "surveys"

WHAT = {
    "thermal_temperature": "per-pixel temperature in deg C (float16), the real measurement",
    "thermal_color": "8-bit grayscale preview of the same thermal frame, no new information",
    "rgb": "visible-light color camera (IMX462)",
    "imu": "accelerometer (m/s^2) and gyroscope (rad/s)",
    "system": "camera health: chip temperature, CPU and memory use",
}

FRAME_GETTERS = ["getType", "getWidth", "getHeight", "getStride", "getBytesPerPixel",
                 "getInstanceNum", "getCategory", "getSourceWidth", "getSourceHeight",
                 "getSourceHFov", "getSourceVFov", "getSourceDFov", "getExposureTime",
                 "getSensitivity", "getColorTemperature", "getLensPosition",
                 "getSensorTemperature", "getFps", "getSensorMode"]


def safe(fn, default=None):
    try:
        return fn()
    except Exception as e:
        return default if default is not None else f"unavailable ({e})"


def secs(td):
    try:
        return round(td.total_seconds(), 6)
    except Exception:
        return None


def latencyMs(msg):
    try:
        return (dai.Clock.now() - msg.getTimestamp()).total_seconds() * 1000
    except Exception:
        return None


def plainFields(obj):
    out = {}
    for n in dir(obj):
        if n.startswith("_"):
            continue
        try:
            v = getattr(obj, n)
        except Exception:
            continue
        if not callable(v):
            out[n] = str(v)
    return out


def getInventory(device, outDir):
    inv = {
        "deviceName": safe(device.getDeviceName),
        "productName": safe(device.getProductName),
        "deviceId": safe(device.getDeviceId),
        "platform": safe(device.getPlatformAsString),
        "bootloader": safe(device.getBootloaderVersion),
        "connection": safe(device.getConnectionInterfaces),
        "imuType": safe(device.getConnectedIMU),
        "calibrationAvailable": safe(device.isCalibrationAvailable),
        "eepromAvailable": safe(device.isEepromAvailable),
        "depthaiVersion": dai.__version__,
        "cameras": [],
    }
    try:
        for f in device.getConnectedCameraFeatures():
            cam = plainFields(f)
            cam["configs"] = [plainFields(c) for c in safe(lambda: list(f.configs), [])]
            inv["cameras"].append(cam)
    except Exception as e:
        inv["cameras"] = f"unavailable ({e})"
    try:
        calib = device.readCalibration().eepromToJson()
        (outDir / "calibration_eeprom.json").write_text(json.dumps(calib, indent=2, default=str))
        inv["calibrationFile"] = "calibration_eeprom.json"
    except Exception as e:
        inv["calibrationFile"] = f"unavailable ({e})"
    return inv


class StreamLog:
    def __init__(self, name):
        self.name = name
        self.count = 0
        self.bytes = 0
        self.tFirst = None
        self.tLast = None
        self.seqFirst = None
        self.seqLast = None
        self.latencies = []
        self.meta = {}
        self.notes = []

    def add(self, msg, nBytes=0, n=1):
        now = time.monotonic()
        if self.tFirst is None:
            self.tFirst = now
        self.tLast = now
        self.count += n
        self.bytes += nBytes
        seq = safe(msg.getSequenceNum, -1)
        if isinstance(seq, int) and seq >= 0:
            if self.seqFirst is None:
                self.seqFirst = seq
            self.seqLast = seq
        lat = latencyMs(msg)
        if lat is not None:
            self.latencies.append(lat)

    def summary(self):
        span = (self.tLast - self.tFirst) if self.count > 1 else 0
        s = {"messages": self.count}
        if span > 0:
            s["ratePerSec"] = round((self.count - 1) / span, 2)
            if self.bytes:
                s["mbitPerSec"] = round(self.bytes * 8 / span / 1e6, 2)
        if self.count and self.bytes:
            s["bytesEach"] = int(self.bytes / self.count)
        if self.seqFirst is not None and self.name != "imu":
            s["dropped"] = max((self.seqLast - self.seqFirst + 1) - self.count, 0)
        if self.latencies:
            s["latencyMsMedian"] = round(float(np.median(self.latencies)), 1)
        return s


def frameMeta(msg):
    meta = {}
    for g in FRAME_GETTERS:
        try:
            v = getattr(msg, g)()
        except Exception:
            continue
        meta[g[3:]] = str(v)
    return meta


def toTemps(msg):
    h, w = msg.getHeight(), msg.getWidth()
    data = msg.getData()
    if data.size != h * w * 2:
        return None
    return data.view(np.float16).reshape((h, w)).astype(np.float32)


def colorize(temps):
    norm = cv2.normalize(temps, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)


def buildPipeline(pipeline, inv, args):
    queues = {}
    thermal = pipeline.create(dai.node.Thermal)
    queues["thermal_temperature"] = thermal.temperature.createOutputQueue(maxSize=30, blocking=False)
    queues["thermal_color"] = thermal.color.createOutputQueue(maxSize=30, blocking=False)

    if not args.noRgb:
        cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        rgbOut = cam.requestOutput(args.rgbSize, dai.ImgFrame.Type.NV12, fps=RGB_FPS)
        queues["rgb"] = rgbOut.createOutputQueue(maxSize=8, blocking=False)

    imuType = str(inv.get("imuType", ""))
    if not args.noImu and imuType and imuType.upper() != "NONE" and not imuType.startswith("unavailable"):
        imu = pipeline.create(dai.node.IMU)
        imu.enableIMUSensor([dai.IMUSensor.ACCELEROMETER_RAW, dai.IMUSensor.GYROSCOPE_RAW], IMU_HZ)
        imu.setBatchReportThreshold(1)
        imu.setMaxBatchReports(10)
        queues["imu"] = imu.out.createOutputQueue(maxSize=50, blocking=False)

    if not args.noSys:
        sysLog = pipeline.create(dai.node.SystemLogger)
        sysLog.setRate(1)
        queues["system"] = sysLog.out.createOutputQueue(maxSize=8, blocking=False)
    return queues


def record(queues, isRunning, outDir, args):
    logs = {name: StreamLog(name) for name in queues}
    sampleDir = outDir / "samples"
    sampleDir.mkdir(parents=True, exist_ok=True)

    files = {}
    writers = {}

    def openCsv(name, header):
        files[name] = open(outDir / f"{name}.csv", "w", newline="")
        writers[name] = csv.writer(files[name])
        writers[name].writerow(header)

    openCsv("thermal_frames", ["seq", "tDevice", "tHostSynced", "latencyMs", "minC", "maxC", "meanC",
                               "medianC", "stdC", "p01C", "p99C", "hotX", "hotY", "sensorTempC"])
    if "rgb" in queues:
        openCsv("rgb_frames", ["seq", "tDevice", "tHostSynced", "latencyMs", "exposureUs", "iso",
                               "colorTempK", "meanBrightness"])
    if "imu" in queues:
        openCsv("imu", ["tDevice", "ax", "ay", "az", "gx", "gy", "gz"])
    if "system" in queues:
        openCsv("system", ["tHost", "chipTempAvgC", "chipTempCssC", "chipTempMssC", "chipTempUpaC",
                           "chipTempDssC", "ddrUsedMB", "ddrTotalMB", "cmxUsedMB", "cmxTotalMB",
                           "cssCpuPct", "mssCpuPct"])

    hist = np.zeros(len(HIST_BINS) - 1, dtype=np.int64)
    scene = {"min": None, "max": None}
    imuRows = []
    latest = {"temps": None, "rgb": None}
    sampleIdx = 0
    tStart = time.monotonic()
    tLastSave = -1e9

    try:
        while isRunning() and time.monotonic() - tStart < args.seconds:
            gotAny = False
            for name, q in queues.items():
                for msg in (q.tryGetAll() or []):
                    if msg is None:
                        continue
                    gotAny = True
                    log = logs[name]

                    if name == "thermal_temperature":
                        log.add(msg, msg.getData().size)
                        if not log.meta:
                            log.meta = frameMeta(msg)
                        temps = toTemps(msg)
                        if temps is None:
                            if not log.notes:
                                log.notes.append("frame size did not match width*height*2, stats skipped")
                            continue
                        latest["temps"] = temps
                        hist += np.histogram(temps, HIST_BINS)[0]
                        tMin, tMax = float(temps.min()), float(temps.max())
                        scene["min"] = tMin if scene["min"] is None else min(scene["min"], tMin)
                        scene["max"] = tMax if scene["max"] is None else max(scene["max"], tMax)
                        hotY, hotX = np.unravel_index(int(temps.argmax()), temps.shape)
                        p01, med, p99 = np.percentile(temps, [1, 50, 99])
                        writers["thermal_frames"].writerow([
                            msg.getSequenceNum(), secs(msg.getTimestampDevice()), secs(msg.getTimestamp()),
                            latencyMs(msg), round(tMin, 2), round(tMax, 2), round(float(temps.mean()), 2),
                            round(float(med), 2), round(float(temps.std()), 3), round(float(p01), 2),
                            round(float(p99), 2), int(hotX), int(hotY), safe(msg.getSensorTemperature, "")])

                    elif name == "thermal_color":
                        log.add(msg, msg.getData().size)
                        if not log.meta:
                            log.meta = frameMeta(msg)

                    elif name == "rgb":
                        log.add(msg, msg.getData().size)
                        if not log.meta:
                            log.meta = frameMeta(msg)
                        frame = msg.getCvFrame()
                        latest["rgb"] = frame
                        writers["rgb_frames"].writerow([
                            msg.getSequenceNum(), secs(msg.getTimestampDevice()), secs(msg.getTimestamp()),
                            latencyMs(msg), int(secs(msg.getExposureTime()) * 1e6), msg.getSensitivity(),
                            msg.getColorTemperature(), round(float(frame.mean()), 1)])

                    elif name == "imu":
                        packets = list(msg.packets)
                        log.add(msg, 0, n=len(packets))
                        for p in packets:
                            a, g = p.acceleroMeter, p.gyroscope
                            row = [secs(a.getTimestampDevice()), a.x, a.y, a.z, g.x, g.y, g.z]
                            imuRows.append(row)
                            writers["imu"].writerow(row)

                    elif name == "system":
                        log.add(msg, 0)
                        t, mb = msg.chipTemperature, 1024 * 1024
                        writers["system"].writerow([
                            round(time.monotonic() - tStart, 2), t.average, t.css, t.mss, t.upa, t.dss,
                            round(msg.ddrMemoryUsage.used / mb, 1), round(msg.ddrMemoryUsage.total / mb, 1),
                            round(msg.cmxMemoryUsage.used / mb, 1), round(msg.cmxMemoryUsage.total / mb, 1),
                            round(msg.leonCssCpuUsage.average * 100, 1),
                            round(msg.leonMssCpuUsage.average * 100, 1)])
                        log.meta = {"chipTempAvgC": round(t.average, 1),
                                    "cssCpuPct": round(msg.leonCssCpuUsage.average * 100, 1)}

            now = time.monotonic()
            if latest["temps"] is not None and now - tLastSave >= SAVE_EVERY:
                tLastSave = now
                tag = f"{sampleIdx:04d}"
                np.save(sampleDir / f"{tag}_thermal.npy", latest["temps"].astype(np.float16))
                cv2.imwrite(str(sampleDir / f"{tag}_thermal.png"), colorize(latest["temps"]))
                if latest["rgb"] is not None:
                    cv2.imwrite(str(sampleDir / f"{tag}_rgb.jpg"), latest["rgb"])
                sampleIdx += 1

            if not args.noShow:
                if latest["temps"] is not None:
                    temps = latest["temps"]
                    view = cv2.resize(colorize(temps), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
                    left = max(args.seconds - (now - tStart), 0)
                    cv2.putText(view, f"min {temps.min():.1f} C  max {temps.max():.1f} C  {left:.0f} s left",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.imshow("thermal", view)
                if latest["rgb"] is not None:
                    cv2.imshow("rgb", cv2.resize(latest["rgb"], (640, 360)))
                if cv2.waitKey(1) == ord("q"):
                    break
            elif not gotAny:
                time.sleep(0.002)
    except KeyboardInterrupt:
        pass
    finally:
        for f in files.values():
            f.close()
        if not args.noShow:
            cv2.destroyAllWindows()

    with open(outDir / "thermal_histogram.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["binStartC", "pixelCount"])
        for b, c in zip(HIST_BINS[:-1], hist):
            if c:
                w.writerow([b, int(c)])

    result = {"seconds": round(time.monotonic() - tStart, 1), "samplesSaved": sampleIdx,
              "streams": {}, "thermalScene": {}, "imu": {}}
    for name, log in logs.items():
        result["streams"][name] = {"what": WHAT[name], **log.summary(), "fields": log.meta, "notes": log.notes}

    if hist.sum() > 0:
        cdf = np.cumsum(hist) / hist.sum()
        pct = {p: float(HIST_BINS[int(np.searchsorted(cdf, p / 100))]) for p in (1, 50, 99)}
        result["thermalScene"] = {"coldestC": round(scene["min"], 1), "hottestC": round(scene["max"], 1),
                                  "p01C": pct[1], "medianC": pct[50], "p99C": pct[99]}
    if imuRows:
        arr = np.array(imuRows, dtype=np.float64)
        span = arr[-1, 0] - arr[0, 0]
        result["imu"] = {
            "samples": len(imuRows),
            "ratePerSec": round((len(imuRows) - 1) / span, 1) if span > 0 else None,
            "accelMean": [round(float(v), 3) for v in arr[:, 1:4].mean(axis=0)],
            "accelMagnitude": round(float(np.linalg.norm(arr[:, 1:4], axis=1).mean()), 3),
            "gyroStd": [round(float(v), 4) for v in arr[:, 4:7].std(axis=0)]}
    return result


def writeReport(outDir, inv, result):
    L = [f"OAK-T DATA SURVEY   {datetime.now():%Y-%m-%d %H:%M:%S}",
         f"recorded {result['seconds']} s, {result['samplesSaved']} sample sets saved", "", "DEVICE"]
    for k, v in inv.items():
        if k != "cameras":
            L.append(f"  {k}: {v}")
    L += ["", "SENSORS ON BOARD"]
    if isinstance(inv["cameras"], list):
        for c in inv["cameras"]:
            L.append(f"  {c.get('socket')}  {c.get('sensorName')}  {c.get('width')}x{c.get('height')}  "
                     f"{c.get('supportedTypes')}")
            for cfg in c.get("configs", []):
                L.append(f"      mode: {cfg}")
    else:
        L.append(f"  {inv['cameras']}")
    L.append(f"  IMU: {inv.get('imuType')}")

    L += ["", "STREAMS RECEIVED"]
    for name, s in result["streams"].items():
        L.append(f"  {name}")
        for k, v in s.items():
            if k == "fields":
                for fk, fv in v.items():
                    L.append(f"      {fk}: {fv}")
            elif k == "notes":
                for n in v:
                    L.append(f"    note: {n}")
            else:
                L.append(f"    {k}: {v}")
        if not s.get("messages"):
            L.append("    NOTHING RECEIVED on this stream")
        L.append("")

    L.append("THERMAL SCENE (all frames, deg C)")
    for k, v in result["thermalScene"].items():
        L.append(f"  {k}: {v}")
    L += ["", "IMU"]
    for k, v in result["imu"].items():
        L.append(f"  {k}: {v}")
    names = sorted({p.name for p in outDir.iterdir()} | {"report.txt", "report.json"})
    L += ["", "FILES"] + [f"  {n}" for n in names]

    text = "\n".join(L)
    (outDir / "report.txt").write_text(text)
    (outDir / "report.json").write_text(json.dumps({"device": inv, **result}, indent=2, default=str))
    return text


def parseSize(s):
    w, h = s.lower().split("x")
    return (int(w), int(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default=IP)
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--rgbSize", type=parseSize, default=RGB_SIZE)
    ap.add_argument("--noRgb", action="store_true")
    ap.add_argument("--noImu", action="store_true")
    ap.add_argument("--noSys", action="store_true")
    ap.add_argument("--noShow", action="store_true")
    args = ap.parse_args()

    outDir = OUT_ROOT / f"oakt_survey_{datetime.now():%Y%m%d_%H%M%S}"
    outDir.mkdir(parents=True)

    print(f"connecting to {args.ip} ...")
    device = dai.Device(dai.DeviceInfo(args.ip))
    inv = getInventory(device, outDir)
    (outDir / "device_info.json").write_text(json.dumps(inv, indent=2, default=str))

    with dai.Pipeline(device) as pipeline:
        try:
            queues = buildPipeline(pipeline, inv, args)
            pipeline.start()
        except Exception as e:
            print(f"\npipeline failed to start: {e}")
            print("try again with one stream turned off: --noImu, --noSys or --noRgb")
            return
        print(f"recording {', '.join(queues)} for {args.seconds:.0f} s (press q in the window to stop early)")
        result = record(queues, pipeline.isRunning, outDir, args)

    print()
    print(writeReport(outDir, inv, result))
    print(f"\nsaved to {outDir}")


if __name__ == "__main__":
    main()
