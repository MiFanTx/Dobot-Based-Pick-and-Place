import numpy as np

# 1. Convert angles to radians
yaw = np.deg2rad(-90)    # camera facing +X from world frame (-90° around world Z)
pitch = np.deg2rad(45)   # pitched down by 45°

# 2. Define rotation matrices
Rz = np.array([         # yaw rotation around world Z
    [np.cos(yaw), -np.sin(yaw), 0],
    [np.sin(yaw),  np.cos(yaw), 0],
    [0,            0,           1]
])

Rx = np.array([         # pitch rotation around local X (camera frame)
    [1, 0,              0],
    [0, np.cos(pitch), -np.sin(pitch)],
    [0, np.sin(pitch),  np.cos(pitch)]
])

# 3. Compose rotations: first yaw, then pitch
R_wc = Rx @ Rz

print("Rotation R_wc =\n", np.round(R_wc, 4))
