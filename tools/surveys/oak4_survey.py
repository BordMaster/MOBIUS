import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import depthai as dai
import numpy as np

IP = None
SECONDS = 30
SAVE_EVERY = 1.0
RGB_SIZE = (1920, 1080)
RGB_FPS = 10
MONO_FPS = 10
IMU_HZ = 100
MAG_HZ = 100
VIEW_W = 640
MAX_VIEW_M = 30.0
HIST_BINS = np.arange(0.0, 60.25, 0.25)
OUT_ROOT = Path(__file__).resolve().parents[2] / "data" / "surveys"

WHAT = {
    "rgb": "visible-light color camera (IMX586), what the person detector would run on",
    "left": "left mono camera (OV9282, global shutter), rectified, sees the IR dots",
    "right": "right mono camera (OV9282, global shutter), rectified, sees the IR dots",
    "depth": "per-pixel distance in mm (uint16) from stereo, 0 = no value, the real measurement",
    "disparity": "stereo pixel shift that depth is computed from, no new information",
    "confidence": "per-pixel stereo match confidence (0-255), could mask bad depth on water",
    "imu": "accelerometer (m/s^2), gyroscope (rad/s), magnetometer (uT)",
    "system": "camera health: chip temperatures, CPU and memory use",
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
        "osVersion": safe(device.getOSVersion),
        "connection": safe(device.getConnectionInterfaces),
        "imuType": safe(device.getConnectedIMU),
        "irDrivers": safe(device.getIrDrivers),
        "neuralDepthSupported": safe(device.isNeuralDepthSupported),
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
        calib = device.readCalibration()
        (outDir / "calibration_eeprom.json").write_text(json.dumps(calib.eepromToJson(), indent=2, default=str))
        inv["calibrationFile"] = "calibration_eeprom.json"
        inv["baselineCm"] = round(calib.getBaselineDistance(), 3)
        inv["fxMonoPx"] = round(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_B, 1280, 800)[0][0], 1)
        inv["fxRgbPx"] = round(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, *RGB_SIZE)[0][0], 1)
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
        if self.seqFirst is not None and self.name not in ("imu", "system"):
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


def imgStats(img):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = gray[::2, ::2]
    return round(float(gray.mean()), 1), round(float((gray >= 250).mean()), 4)


def depthStats(depth):
    d = depth[::2, ::2]
    valid = d[d > 0]
    if valid.size == 0:
        return round(0.0, 4), None, None, None, None, None
    z = valid.astype(np.float32) / 1000.0
    p05, med, p95 = np.percentile(z, [5, 50, 95])
    return (round(valid.size / d.size, 4), round(float(z.min()), 2), round(float(p05), 2),
            round(float(med), 2), round(float(p95), 2), round(float(z.max()), 2))


def colorize(depth):
    d = np.clip(depth, 0, MAX_VIEW_M * 1000).astype(np.float32) / (MAX_VIEW_M * 1000)
    vis = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_JET)
    vis[depth == 0] = 0
    return vis


def buildPipeline(pipeline, inv, args):
    queues = {}

    if not args.noRgb:
        cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        rgbOut = cam.requestOutput(args.rgbSize, dai.ImgFrame.Type.NV12, fps=RGB_FPS)
        queues["rgb"] = rgbOut.createOutputQueue(maxSize=8, blocking=False)

    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = pipeline.create(dai.node.StereoDepth)
    left.requestFullResolutionOutput(fps=MONO_FPS).link(stereo.left)
    right.requestFullResolutionOutput(fps=MONO_FPS).link(stereo.right)
    stereo.setRectification(True)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    queues["left"] = stereo.rectifiedLeft.createOutputQueue(maxSize=8, blocking=False)
    queues["right"] = stereo.rectifiedRight.createOutputQueue(maxSize=8, blocking=False)
    queues["depth"] = stereo.depth.createOutputQueue(maxSize=8, blocking=False)
    queues["disparity"] = stereo.disparity.createOutputQueue(maxSize=8, blocking=False)
    if not args.noConf:
        queues["confidence"] = stereo.confidenceMap.createOutputQueue(maxSize=8, blocking=False)

    imuType = str(inv.get("imuType", ""))
    if not args.noImu and imuType and imuType.upper() != "NONE" and not imuType.startswith("unavailable"):
        imu = pipeline.create(dai.node.IMU)
        imu.enableIMUSensor([dai.IMUSensor.ACCELEROMETER_UNCALIBRATED, dai.IMUSensor.GYROSCOPE_UNCALIBRATED], IMU_HZ)
        if not args.noMag:
            imu.enableIMUSensor(dai.IMUSensor.MAGNETOMETER_CALIBRATED, MAG_HZ)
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

    openCsv("depth_frames", ["seq", "tDevice", "tHostSynced", "latencyMs", "validFrac", "minM", "p05M",
                             "medianM", "p95M", "maxM", "centerM"])
    openCsv("mono_frames", ["cam", "seq", "tDevice", "tHostSynced", "latencyMs", "exposureUs", "iso",
                            "meanBrightness", "glareFrac"])
    if "rgb" in queues:
        openCsv("rgb_frames", ["seq", "tDevice", "tHostSynced", "latencyMs", "exposureUs", "iso",
                               "colorTempK", "lensPos", "sensorTempC", "meanBrightness", "glareFrac"])
    if "confidence" in queues:
        openCsv("confidence_frames", ["seq", "tDevice", "latencyMs", "meanConf"])
    if "imu" in queues:
        openCsv("imu", ["tDevice", "ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz"])
    if "system" in queues:
        openCsv("system", ["tHost", "chipTempAvgC", "chipTempCpuC", "chipTempGpuC", "chipTempDdrC",
                           "chipTempCameraC", "chipTempVideoC", "ddrUsedMB", "ddrTotalMB",
                           "cpuAvgRaw", "processCpuAvgRaw", "processMemRaw"])

    hist = np.zeros(len(HIST_BINS) - 1, dtype=np.int64)
    scene = {"min": None, "max": None, "validFracs": []}
    imuRows = []
    latest = {"depth": None, "rgb": None, "left": None, "right": None}
    sampleIdx = 0
    tStart = time.monotonic()
    tLastSave = -1e9

    if not args.noShow:
        print("press q in a window to stop early")

    try:
        while isRunning() and time.monotonic() - tStart < args.seconds:
            gotAny = False
            for name, q in queues.items():
                for msg in (q.tryGetAll() or []):
                    if msg is None:
                        continue
                    gotAny = True
                    log = logs[name]

                    if name == "depth":
                        log.add(msg, msg.getData().size)
                        if not log.meta:
                            log.meta = frameMeta(msg)
                        depth = msg.getFrame()
                        latest["depth"] = depth
                        valid = depth[depth > 0]
                        if valid.size:
                            hist += np.histogram(valid.astype(np.float32) / 1000.0, HIST_BINS)[0]
                            zMin, zMax = float(valid.min()) / 1000, float(valid.max()) / 1000
                            scene["min"] = zMin if scene["min"] is None else min(scene["min"], zMin)
                            scene["max"] = zMax if scene["max"] is None else max(scene["max"], zMax)
                        vf, mn, p05, med, p95, mx = depthStats(depth)
                        scene["validFracs"].append(vf)
                        h, w = depth.shape
                        c = depth[h // 2 - 3:h // 2 + 4, w // 2 - 3:w // 2 + 4]
                        c = c[c > 0]
                        centerM = round(float(np.median(c)) / 1000, 3) if c.size else ""
                        writers["depth_frames"].writerow([
                            msg.getSequenceNum(), secs(msg.getTimestampDevice()), secs(msg.getTimestamp()),
                            latencyMs(msg), vf, mn, p05, med, p95, mx, centerM])

                    elif name in ("left", "right"):
                        log.add(msg, msg.getData().size)
                        if not log.meta:
                            log.meta = frameMeta(msg)
                        frame = msg.getCvFrame()
                        latest[name] = frame
                        mean, glare = imgStats(frame)
                        writers["mono_frames"].writerow([
                            name, msg.getSequenceNum(), secs(msg.getTimestampDevice()), secs(msg.getTimestamp()),
                            latencyMs(msg), safe(lambda: int(secs(msg.getExposureTime()) * 1e6), ""),
                            safe(msg.getSensitivity, ""), mean, glare])

                    elif name == "rgb":
                        log.add(msg, msg.getData().size)
                        if not log.meta:
                            log.meta = frameMeta(msg)
                        frame = msg.getCvFrame()
                        latest["rgb"] = frame
                        mean, glare = imgStats(frame)
                        writers["rgb_frames"].writerow([
                            msg.getSequenceNum(), secs(msg.getTimestampDevice()), secs(msg.getTimestamp()),
                            latencyMs(msg), safe(lambda: int(secs(msg.getExposureTime()) * 1e6), ""),
                            safe(msg.getSensitivity, ""), safe(msg.getColorTemperature, ""),
                            safe(msg.getLensPosition, ""), safe(msg.getSensorTemperature, ""), mean, glare])

                    elif name == "disparity":
                        log.add(msg, msg.getData().size)
                        if not log.meta:
                            log.meta = frameMeta(msg)

                    elif name == "confidence":
                        log.add(msg, msg.getData().size)
                        if not log.meta:
                            log.meta = frameMeta(msg)
                        writers["confidence_frames"].writerow([
                            msg.getSequenceNum(), secs(msg.getTimestampDevice()), latencyMs(msg),
                            round(float(msg.getFrame().mean()), 2)])

                    elif name == "imu":
                        packets = list(msg.packets)
                        log.add(msg, 0, n=len(packets))
                        for p in packets:
                            a, g, m = p.acceleroMeter, p.gyroscope, p.magneticField
                            row = [secs(a.getTimestampDevice()), a.x, a.y, a.z, g.x, g.y, g.z, m.x, m.y, m.z]
                            imuRows.append(row)
                            writers["imu"].writerow(row)

                    elif name == "system":
                        log.add(msg, 0)
                        mb = 1024 * 1024
                        if hasattr(msg, "cpuAvgUsage"):
                            t = msg.chipTemperature
                            writers["system"].writerow([
                                round(time.monotonic() - tStart, 2), round(t.average, 1), round(t.cpuss, 1),
                                round(t.gpuss, 1), round(t.ddr, 1), round(t.camera, 1), round(t.video, 1),
                                round(msg.ddrMemoryUsage.used / mb, 1), round(msg.ddrMemoryUsage.total / mb, 1),
                                round(msg.cpuAvgUsage.average, 3), round(msg.processCpuAvgUsage.average, 3),
                                msg.processMemoryUsage])
                            log.meta = {"chipTempAvgC": round(t.average, 1), "cpuAvgRaw": round(msg.cpuAvgUsage.average, 3)}
                        elif not log.notes:
                            log.notes.append(f"unexpected system message type {type(msg).__name__}, not logged")

            now = time.monotonic()
            if latest["depth"] is not None and now - tLastSave >= SAVE_EVERY:
                tLastSave = now
                tag = f"{sampleIdx:04d}"
                np.save(sampleDir / f"{tag}_depth_mm.npy", latest["depth"])
                cv2.imwrite(str(sampleDir / f"{tag}_depth.png"), colorize(latest["depth"]))
                if latest["rgb"] is not None:
                    cv2.imwrite(str(sampleDir / f"{tag}_rgb.jpg"), latest["rgb"])
                for cam in ("left", "right"):
                    if latest[cam] is not None:
                        cv2.imwrite(str(sampleDir / f"{tag}_{cam}.png"), latest[cam])
                sampleIdx += 1

            if not args.noShow:
                if latest["depth"] is not None:
                    depth = latest["depth"]
                    view = colorize(depth)
                    view = cv2.resize(view, (VIEW_W, int(VIEW_W * view.shape[0] / view.shape[1])))
                    hh, ww = view.shape[:2]
                    cv2.drawMarker(view, (ww // 2, hh // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
                    h, w = depth.shape
                    c = depth[h // 2 - 3:h // 2 + 4, w // 2 - 3:w // 2 + 4]
                    c = c[c > 0]
                    cTxt = f"{np.median(c) / 1000:.2f} m" if c.size else "--"
                    left = max(args.seconds - (now - tStart), 0)
                    cv2.putText(view, f"center {cTxt}  valid {(depth > 0).mean() * 100:.0f}%  {left:.0f} s left",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.imshow("depth", view)
                if latest["rgb"] is not None:
                    rgb = latest["rgb"]
                    cv2.imshow("rgb", cv2.resize(rgb, (VIEW_W, int(VIEW_W * rgb.shape[0] / rgb.shape[1]))))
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

    with open(outDir / "depth_histogram.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["binStartM", "pixelCount"])
        for b, c in zip(HIST_BINS[:-1], hist):
            if c:
                w.writerow([round(float(b), 2), int(c)])

    result = {"seconds": round(time.monotonic() - tStart, 1), "samplesSaved": sampleIdx,
              "streams": {}, "depthScene": {}, "imu": {}}
    for name, log in logs.items():
        result["streams"][name] = {"what": WHAT[name], **log.summary(), "fields": log.meta, "notes": log.notes}

    if hist.sum() > 0:
        cdf = np.cumsum(hist) / hist.sum()
        pct = {p: float(HIST_BINS[int(np.searchsorted(cdf, p / 100))]) for p in (1, 50, 99)}
        result["depthScene"] = {"closestM": round(scene["min"], 2), "farthestM": round(scene["max"], 2),
                                "p01M": pct[1], "medianM": pct[50], "p99M": pct[99],
                                "avgValidFrac": round(float(np.mean(scene["validFracs"])), 3)}
    if imuRows:
        arr = np.array(imuRows, dtype=np.float64)
        span = arr[-1, 0] - arr[0, 0]
        result["imu"] = {
            "samples": len(imuRows),
            "ratePerSec": round((len(imuRows) - 1) / span, 1) if span > 0 else None,
            "accelMean": [round(float(v), 3) for v in arr[:, 1:4].mean(axis=0)],
            "accelMagnitude": round(float(np.linalg.norm(arr[:, 1:4], axis=1).mean()), 3),
            "gyroStd": [round(float(v), 4) for v in arr[:, 4:7].std(axis=0)],
            "magMean": [round(float(v), 2) for v in arr[:, 7:10].mean(axis=0)]}
    return result


def writeReport(outDir, inv, result):
    L = [f"OAK 4 D PRO DATA SURVEY   {datetime.now():%Y-%m-%d %H:%M:%S}",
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

    L.append("DEPTH SCENE (all frames, meters)")
    for k, v in result["depthScene"].items():
        L.append(f"  {k}: {v}")
    if isinstance(inv.get("fxMonoPx"), float) and isinstance(inv.get("baselineCm"), float):
        k = inv["fxMonoPx"] * inv["baselineCm"] / 100
        L.append(f"  max stereo range (1 px disparity): {k:.1f} m")
        for r in (5, 10, 20, 30):
            L.append(f"  depth step at {r} m: {r * r / k:.2f} m per px, {r * r / k / 8:.2f} m per subpixel")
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
    ap.add_argument("--dot", type=float, default=0.0, help="IR dot projector 0-1")
    ap.add_argument("--flood", type=float, default=0.0, help="IR flood LED 0-1")
    ap.add_argument("--noRgb", action="store_true")
    ap.add_argument("--noConf", action="store_true")
    ap.add_argument("--noImu", action="store_true")
    ap.add_argument("--noMag", action="store_true")
    ap.add_argument("--noSys", action="store_true")
    ap.add_argument("--noShow", action="store_true")
    args = ap.parse_args()

    outDir = OUT_ROOT / f"oak4_survey_{datetime.now():%Y%m%d_%H%M%S}"
    outDir.mkdir(parents=True)

    found = dai.Device.getAllAvailableDevices()
    print("depthai sees:")
    for d in found:
        print(f"  {d.name}  {d.deviceId}  {str(d.platform).split('.')[-1]}  {str(d.state).split('.')[-1]}")
    if not found:
        print("  nothing - check power (solid blue LED), PC IP 169.254.x.x / 255.255.0.0,")
        print("  firewall (UDP 11491, TCP 11490), and that peripheral mode is on")

    ip = args.ip
    if not ip:
        rvc4 = [d for d in found if d.platform == dai.XLinkPlatform.X_LINK_RVC4]
        if not rvc4:
            print("no OAK 4 (RVC4) found, run 'oakctl list' to get its IP and pass --ip")
            return
        ip = rvc4[0].name

    print(f"connecting to {ip} ...")
    try:
        device = dai.Device(dai.DeviceInfo(ip))
    except RuntimeError as e:
        print(f"\ncould not connect to {ip}: {e}")
        print("if 'oakctl list' shows this IP but depthai doesn't, peripheral mode is off on the camera")
        return
    inv = getInventory(device, outDir)
    (outDir / "device_info.json").write_text(json.dumps(inv, indent=2, default=str))

    with dai.Pipeline(device) as pipeline:
        try:
            queues = buildPipeline(pipeline, inv, args)
            pipeline.start()
        except Exception as e:
            print(f"\npipeline failed to start: {e}")
            print("try again with one stream turned off: --noConf, --noMag, --noImu, --noSys or --noRgb")
            return
        device.setIrLaserDotProjectorIntensity(args.dot)
        device.setIrFloodLightIntensity(args.flood)
        print(f"recording {', '.join(queues)} for {args.seconds:.0f} s (dot {args.dot}, flood {args.flood})")
        result = record(queues, pipeline.isRunning, outDir, args)

    print()
    print(writeReport(outDir, inv, result))
    print(f"\nsaved to {outDir}")


if __name__ == "__main__":
    main()
