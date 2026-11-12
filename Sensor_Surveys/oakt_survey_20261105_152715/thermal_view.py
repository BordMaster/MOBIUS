import depthai as dai
import cv2
import numpy as np

SCALE = 4
mouseX, mouseY = 0, 0


def onMouse(event, x, y, *args):
    global mouseX, mouseY
    mouseX, mouseY = x, y


device = dai.Device(dai.DeviceInfo("169.254.1.222"))

with dai.Pipeline(device) as pipeline:
    thermal = pipeline.create(dai.node.Thermal)
    qTemp = thermal.temperature.createOutputQueue()
    pipeline.start()

    cv2.namedWindow("thermal", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("thermal", onMouse)

    while pipeline.isRunning():
        inTemp = qTemp.get()
        temps = inTemp.getData().view(np.float16).reshape(
            (inTemp.getHeight(), inTemp.getWidth())).astype(np.float32)

        norm = cv2.normalize(temps, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        big = cv2.resize(norm, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        frame = cv2.applyColorMap(big, cv2.COLORMAP_INFERNO)

        x = min(max(mouseX, 0), frame.shape[1] - 1)
        y = min(max(mouseY, 0), frame.shape[0] - 1)
        spotTemp = temps[y // SCALE, x // SCALE]

        cv2.drawMarker(frame, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
        cv2.putText(frame, f"{spotTemp:.1f} C", (x + 12, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"min {temps.min():.1f} C   max {temps.max():.1f} C", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("thermal", frame)
        if cv2.waitKey(1) == ord("q"):
            break
