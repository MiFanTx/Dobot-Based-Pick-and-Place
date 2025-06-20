import cv2
import numpy as np
import glob

# Termination criteria for cornerSubPix
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30, 0.001)

# Prepare object points (0,0,0), (1,0,0), ..., scaled by square_size
rows, cols = 9, 6           # inner corners
square_size = 2.35          # cm
objp = np.zeros((rows*cols,3), np.float32)
objp[:,:2] = np.mgrid[0:cols, 0:rows].T.reshape(-1,2) * square_size

objpoints = []  # 3D points in world space
imgpoints = []  # 2D points in image plane

# 1. Detect corners in all calibration images
images = glob.glob('calib_images/*.jpg')
for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(
            gray, corners, (11,11), (-1,-1), criteria
        )
        imgpoints.append(corners2)
        cv2.drawChessboardCorners(img, (cols, rows), corners2, ret)
        cv2.imshow('Corners', img)
        cv2.waitKey(100)

cv2.destroyAllWindows()

# 2. Calibrate the camera
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

# 3. Refine intrinsics
newcameramtx, roi = cv2.getOptimalNewCameraMatrix(
    mtx, dist, gray.shape[::-1], 1, gray.shape[::-1]
)

# 4. Compute reprojection error
mean_error = 0
for i in range(len(objpoints)):
    imgpoints2, _ = cv2.projectPoints(
        objpoints[i], rvecs[i], tvecs[i], mtx, dist
    )
    error = cv2.norm(
        imgpoints[i], imgpoints2, cv2.NORM_L2
    ) / len(imgpoints2)
    mean_error += error
print("Mean reprojection error:", mean_error/len(objpoints))

# 5. Save calibration
np.savez('camera_calib.npz', 
         mtx=mtx, dist=dist, 
         rvecs=rvecs, tvecs=tvecs)
