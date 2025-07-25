#!/usr/bin/env python3
"""
Live RealSense viewer + Depth-Anything (metric) depth
HSV mask tuned for pale-blue objects.
Left-click  → capture  → depth + bbox
Press  s    → save PNGs  + bbox.json
Press  q or ESC to quit
"""

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pyrealsense2 as rs

from DepthController import DepthController  # your helper

# 0 ▸ Depth-Anything metric model ------------------------------------------------
depth_model = DepthController(encoder="vitl",
                              model_type="metric",
                              dataset="hypersim",
                              checkpoint_dir="checkpoints",
                              precision="auto")

# 1 ▸ RealSense ------------------------------------------------------------------
pipe = rs.pipeline(); cfg = rs.config()
cfg.enable_stream(rs.stream.color, 1280,720, rs.format.bgr8,  30)
cfg.enable_stream(rs.stream.depth, 1280,720, rs.format.z16, 30)
profile = pipe.start(cfg); align = rs.align(rs.stream.color)

# 2 ▸ GUI state ------------------------------------------------------------------
last_rgb = last_depth_vis = last_mask_vis = None
last_bbox = None
WIN = "RealSense - click to capture"   # use ASCII dash
cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

# guard: bail out gracefully if window couldn’t be created
if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 0:
    raise RuntimeError(
        "HighGUI window could not be opened – "
        "are you running in a head-less session or missing GTK/Qt?")

click = False                           # initialise BEFORE the loop

def on_mouse(e, x, y, *_):
    global click
    if e == cv2.EVENT_LBUTTONDOWN:
        click = True

cv2.setMouseCallback(WIN, on_mouse)

# 3 ▸ main loop ------------------------------------------------------------------
while True:
    frames = align.process(pipe.wait_for_frames())
    rgb    = np.asanyarray(frames.get_color_frame().get_data())
    depth16= np.asanyarray(frames.get_depth_frame().get_data())

    draw = rgb.copy()
    if last_bbox is not None:
        cv2.rectangle(draw, (last_bbox[0],last_bbox[1]),
                             (last_bbox[2],last_bbox[3]), (0,255,0), 2)
    cv2.imshow(WIN, draw)
    k = cv2.waitKey(1) & 0xFF
    if k in (27, ord('q')):
        break

    # ---------- capture ---------------------------------------------------------
    if click:
        click = False
        last_rgb = rgb.copy()             # <-- unmodified RGB for depth model

        # --- HSV segmentation tuned for pale blue ------------------------------
        hsv = cv2.cvtColor(last_rgb, cv2.COLOR_BGR2HSV)
        lo  = np.array([ 90,  20,  80])   # H 90-110°, S ≥20, V ≥80
        hi  = np.array([110, 255, 255])
        mask = cv2.inRange(hsv, lo, hi)

        # bbox from largest blob
        n, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n > 1:
            i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            x,y,w,h,_ = stats[i]
            last_bbox = [int(x),int(y),int(x+w),int(y+h)]
            print("bbox:", last_bbox)
        else:
            last_bbox = None
            print("no object detected")

        # --- depth prediction on raw RGB ---------------------------------------
        depth_m   = depth_model.estimate_depth(last_rgb)        # metres (float32)
        depth_vis = depth_model.get_color_map(last_rgb)         # 0-1 colormap
        last_depth_vis = (depth_vis*255).astype(np.uint8)

        # visualise -------------------------------------------------------------
        H,W = last_rgb.shape[:2]
        last_mask_vis  = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        panel = np.hstack((last_rgb,
                           cv2.resize(last_depth_vis,(W,H)),
                           cv2.resize(last_mask_vis, (W,H))))
        cv2.imshow("capture", panel)

    # ---------- save ------------------------------------------------------------
    if k == ord('s') and last_rgb is not None:
        Path("captures").mkdir(exist_ok=True)
        cv2.imwrite("captures/rgb.png",        last_rgb)
        cv2.imwrite("captures/depth_vis.png",  last_depth_vis)
        cv2.imwrite("captures/mask.png",       last_mask_vis)
        if last_bbox:
            with open("captures/bbox.json","w") as f:
                json.dump({"bbox": last_bbox}, f)
        print("saved to ./captures")

cv2.destroyAllWindows()
pipe.stop()
print("done")
