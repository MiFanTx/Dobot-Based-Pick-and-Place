import cv2
import numpy as np

px, py = 0, 0

# Load the image
image = cv2.imread("test_images/200 0 -80 1048 387.jpg")
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Define the pink color range in HSV
lower_pink = np.array([160, 100, 100])
upper_pink = np.array([180, 255, 255])

# Threshold the pink color
mask = cv2.inRange(hsv, lower_pink, upper_pink)

# Morphological operations to clean noise
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Find contours
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Find largest contour by area
if contours:
    largest_contour = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest_contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        # Draw contour and center
        cv2.drawContours(image, [largest_contour], -1, (0, 255, 0), 2)
        cv2.circle(image, (cx, cy), 5, (255, 0, 0), -1)
        print(f"Center of pink box: ({cx}, {cy})")
        px = cx
        py = cy
    else:
        print("Contour area is zero.")
else:
    print("No pink contour detected.")

# Display result
cv2.imshow("Detected Contour", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# # — 1. Intrinsics (your calibrated values) —
# K = np.array([
#     [1384,    0,  962],   # fx,  0, cx
#     [   0, 1384,  527],   #  0, fy, cy
#     [   0,    0,    1]
# ])

# # — 2. Correct world→camera rotation —
# yaw   = np.deg2rad(-90)   # yaw so camera +Z aligns with world +X
# pitch = np.deg2rad(45)    # pitch down 45° about camera's X

# Rz = np.array([
#     [ np.cos(yaw), -np.sin(yaw), 0],
#     [ np.sin(yaw),  np.cos(yaw), 0],
#     [            0,             0, 1]
# ])
# Rx = np.array([
#     [1,             0,              0],
#     [0, np.cos(pitch), -np.sin(pitch)],
#     [0, np.sin(pitch),  np.cos(pitch)]
# ])

# R_wc = Rx @ Rz

# # — 3. Camera center in world (cm) —
# C_w = np.array([190.0, -300.0, 160.0])

# # — 4. Detected pixel in image —
# u, v = px, py

# # — 5. Back‐project pixel into a unit ray in camera frame —
# pixel = np.array([u, v, 1.0])
# x_c = np.linalg.inv(K) @ pixel
# x_c /= np.linalg.norm(x_c)

# # — 6. Convert ray to world frame —
# d_w = R_wc.T @ x_c  # direction of ray in world

# # — 7. Intersect with plane Z = –60 cm —
# Z_plane = -80.0
# s = (Z_plane - C_w[2]) / d_w[2]
# P_w = C_w + s * d_w

# print("Projected world coords:", np.round(P_w, 4))
# # Should output: [200.   0.  -60.]