import queue
import threading
import time

import depthai as dai
import numpy as np

from mobius.sources.frame import ThermalFrame

QUEUE_SIZE = 30
POLL_SLEEP = 0.002
WAIT_STEP = 0.2
JOIN_TIMEOUT = 5.0


def toTemps(msg):
    h, w = msg.getHeight(), msg.getWidth()
    data = msg.getData()
    if data.size != h * w * 2:
        return None
    return data.view(np.float16).reshape((h, w)).astype(np.float32)


def secs(td):
    try:
        return round(td.total_seconds(), 6)
    except Exception:
        return None


def depthaiVersion():
    return dai.__version__


# The camera is read on its own thread so a slow consumer (detector, window, typing a
# marker note) can't make the camera queue overflow and drop frames.
def readLoop(ip, out, stop):
    try:
        device = dai.Device(dai.DeviceInfo(ip))
        with dai.Pipeline(device) as pipeline:
            thermal = pipeline.create(dai.node.Thermal)
            q = thermal.temperature.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            pipeline.start()
            while pipeline.isRunning() and not stop.is_set():
                msgs = q.tryGetAll() or []
                tHost = time.monotonic()
                for msg in msgs:
                    if msg is None:
                        continue
                    temps = toTemps(msg)
                    if temps is None:
                        continue
                    out.put(ThermalFrame(msg.getSequenceNum(), tHost, secs(msg.getTimestampDevice()), temps))
                if not msgs:
                    time.sleep(POLL_SLEEP)
    except Exception as e:
        out.put(e)
    finally:
        out.put(None)


# With yieldIdle the generator yields None whenever WAIT_STEP passes without a frame, so a
# caller that has other work (the desktop app) is never stuck waiting on the camera.
def oaktFrames(ip, yieldIdle=False):
    out = queue.Queue()
    stop = threading.Event()
    thread = threading.Thread(target=readLoop, args=(ip, out, stop), daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = out.get(timeout=WAIT_STEP)
            except queue.Empty:
                if yieldIdle:
                    yield None
                continue
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        thread.join(JOIN_TIMEOUT)
