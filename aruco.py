import cv2
import numpy as np

# desired physical size
marker_mm = 30.0              # change as needed
dpi       = 300               # printer dpi
px = int(round(marker_mm / 25.4 * dpi))

# choose dictionary small & robust
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# draw high-res marker
img = cv2.aruco.generateImageMarker(aruco_dict, id=0, sidePixels=px)

# pad white margin for printing
border = int(0.25*px)
img_w = 255*np.ones((px+2*border, px+2*border), np.uint8)
img_w[border:border+px, border:border+px] = img

cv2.imwrite("aruco_30mm_id0.png", img_w)
print("Saved marker; print at 100% scale.")
