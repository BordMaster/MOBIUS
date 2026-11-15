import numpy as np

# azDeg positive = target to the right, elDeg positive = up, (0, 0) = straight ahead.
# Both functions return the same angles for the same ray, and accept numbers or numpy arrays.


def pixelToBearing(x, y, width, height, hFovDeg, vFovDeg):
    # (0, 0) is the top-left corner of the image, (width, height) the bottom-right corner,
    # so the middle of pixel column i is x = i + 0.5
    right = (x - width / 2) / (width / 2) * np.tan(np.radians(hFovDeg / 2))
    up = (height / 2 - y) / (height / 2) * np.tan(np.radians(vFovDeg / 2))
    azDeg = np.degrees(np.arctan(right))
    elDeg = np.degrees(np.arctan2(up, np.hypot(1.0, right)))
    return azDeg, elDeg


def xyzToBearing(x, y, z):
    # Livox frame: x forward, y left, z up. range comes back in the units that went in
    azDeg = np.degrees(np.arctan2(-y, x))
    elDeg = np.degrees(np.arctan2(z, np.hypot(x, y)))
    rangeM = np.sqrt(x * x + y * y + z * z)
    return azDeg, elDeg, rangeM
