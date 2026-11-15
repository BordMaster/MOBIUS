import depthai as dai
import cv2
import numpy as np

device = dai.Device(dai.DeviceInfo("169.254.1.222"))

with dai.Pipeline(device) as pipeline:
    thermal = pipeline.create(dai.node.Thermal)
    qTemp = thermal.temperature.createOutputQueue()
    qColor = thermal.color.createOutputQueue()
    pipeline.start()

    cv2.namedWindow("thermal", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("thermal", 768, 576)

    while pipeline.isRunning():
        inTemp = qTemp.get()
        inColor = qColor.get()

        temps = inTemp.getData().view(np.float16).reshape(
            (inTemp.getHeight(), inTemp.getWidth())).astype(np.float32)
        print(f"min {temps.min():.1f} C  max {temps.max():.1f} C", end="\r")

        cv2.imshow("thermal", inColor.getCvFrame())
        if cv2.waitKey(1) == ord("q"):
            break
