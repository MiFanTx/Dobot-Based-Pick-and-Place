import cv2
import numpy as np

# ─── 1. 加载标定结果 ────────────────────────────────────────────────
# 假设已用 np.savez('calib.npz', mtx=mtx, dist=dist, rvecs=rvecs, tvecs=tvecs) 保存
with np.load('camera_calib.npz') as X:
    K     = X['mtx']       # 相机内参矩阵 3×3 
    dist  = X['dist']      # 畸变系数向量 
    rvecs = X['rvecs']     # 旋转向量列表 
    tvecs = X['tvecs']     # 平移向量列表 

# after your calibrateCamera call you saved:
#    rvecs, tvecs = calibration output

# 1) pick the index (e.g. i=0)
rvec = rvecs[0].reshape(3,1)
tvec = tvecs[0].reshape(3,1)

# 2) build the true R and C_w
R_wc, _ = cv2.Rodrigues(rvec)      # world→camera
C_w     = -R_wc.T.dot(tvec).flatten()


# (三) 测量：图像中目标像素
u, v = 2920, 1080  # 例如动态检测所得

# 1. 去畸变并计算相机系射线
pts     = np.array([[[u, v]]], dtype=np.float32)
und     = cv2.undistortPoints(pts, K, dist, P=K)[0,0]
ray_cam = np.array([und[0], und[1], 1.0], dtype=float)
ray_cam /= np.linalg.norm(ray_cam)

# 2. 旋转到世界系
d_w = R_wc.T @ ray_cam

# 3. 与 Z = –80 cm 平面求交
Z_plane = -80.0
s       = (Z_plane - C_w[2]) / d_w[2]
P_w     = C_w + s * d_w

print("Pixel ({},{}) → World 3D {}".format(u, v, np.round(P_w,3)))
