# Measured by the survey scripts, see data/surveys/*/report.txt

# OAK-T thermal (TINY1C): float16 deg C per pixel
OAKT_THERMAL_WIDTH = 256
OAKT_THERMAL_HEIGHT = 192
OAKT_THERMAL_HFOV_DEG = 69.23
OAKT_THERMAL_VFOV_DEG = 54.80
OAKT_THERMAL_FPS = 16

# OAK-T color (IMX462, 1920x1080 sensor): FOV holds for any 16:9 output
OAKT_COLOR_SENSOR = "IMX462"
OAKT_COLOR_HFOV_DEG = 68.94
OAKT_COLOR_VFOV_DEG = 42.26

# OAK 4 color (IMX586, 4:3 sensor) at the 1920x1080 output.
# The camera reports 53.24 VFOV for the full 4:3 sensor. The 16:9 output keeps the full
# width (fx 1437.5 px gives HFOV 67.47), so its VFOV is 2 * atan(540 / 1437.5) = 41.18.
# That value is calculated from the calibration, not measured on the 1080p stream.
OAK4_COLOR_WIDTH = 1920
OAK4_COLOR_HEIGHT = 1080
OAK4_COLOR_HFOV_DEG = 67.47
OAK4_COLOR_VFOV_DEG = 41.18
OAK4_COLOR_SENSOR_VFOV_DEG = 53.24
OAK4_COLOR_FX_PX = 1437.5

# OAK 4 mono / depth (OV9282 pair): depth is uint16 mm, 0 = no value
OAK4_MONO_WIDTH = 1280
OAK4_MONO_HEIGHT = 800
OAK4_MONO_HFOV_DEG = 77.48
OAK4_MONO_VFOV_DEG = 53.26
OAK4_MONO_FX_PX = 797.5
OAK4_BASELINE_CM = 7.5
OAK4_DEPTH_UNITS_PER_M = 1000
OAK4_DEPTH_NO_VALUE = 0

# Where a pixel of the 1920x1080 color image lands in the 1280x800 depth image (rectified
# left camera), for something far away:
#   xDepth = OAK4_DEPTH_CX_PX + OAK4_DEPTH_PER_COLOR_PX * (xColor - 960), the same for y.
# Fitted on the 28 color / rectified-left image pairs in the survey samples (1600 matched
# features, indoors, 4 to 9 m, most of them in the left third of the image; residual under
# 2 px there). Nearer things sit further right in the depth image, by about
# OAK4_DEPTH_PARALLAX_PX_M / range. Not checked on a target at a measured distance.
OAK4_DEPTH_PER_COLOR_PX = 0.5416
OAK4_DEPTH_CX_PX = 618.4
OAK4_DEPTH_CY_PX = 391.8
OAK4_DEPTH_PARALLAX_PX_M = 36.0

# Livox Mid-40: circular FOV, reflectivity 0-255
MID40_FOV_HALF_DEG = 19.2
MID40_POINTS_PER_SEC = 100000
MID40_REFL_MAX = 255
MID40_RETRO_REFL = 150
