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
import requests

from DepthController import DepthController  # your helper
from FoundationPoseClient import FoundationPoseClient
client = FoundationPoseClient()

# 0 ▸ Depth-Anything metric model ------------------------------------------------
depth_model = DepthController(encoder="vitl",
                              model_type="metric",
                              dataset="hypersim",
                              checkpoint_dir="checkpoints",
                              precision="auto")

# 1 ▸ RealSense ------------------------------------------------------------------
pipe = rs.pipeline(); cfg = rs.config()
cfg.enable_stream(rs.stream.color, 1280,720, rs.format.bgr8,  30)
profile = pipe.start(cfg)
intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
K = [intrinsics.fx,0,intrinsics.ppx, 0,intrinsics.fy,intrinsics.ppy, 0,0,1]

sent_reference = False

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

def expand_bbox(b, w, h, pad=15):
    x0,y0,x1,y1 = b
    return [max(0,x0-pad), max(0,y0-pad),
            min(w, x1+pad), min(h, y1+pad)]

def find_bbox(rgb_bgr, hsv_low, hsv_high, margin_px=4):
    """
    Returns an axis-aligned [x0,y0,x1,y1] bbox padded by `margin_px`
    so the rectangle fully encloses even a rotated object.
    """
    hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)

    # 1) simple colour threshold
    mask = cv2.inRange(hsv, hsv_low, hsv_high)

    # 2) morphology: close→open to remove speckles / holes
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)

    # 3) dilate once so the bbox margin is guaranteed
    if margin_px > 0:
        dil_k = np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
        mask = cv2.dilate(mask, dil_k, iterations=1)

    # 4) connected components → largest blob
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num < 2:
        return None, mask                    # nothing found
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, w, h, _ = stats[largest]

    bbox = [x, y, x + w, y + h]
    return bbox, mask


cv2.setMouseCallback(WIN, on_mouse)

# 3 ▸ main loop ------------------------------------------------------------------
try:
    while True:
        frames = pipe.wait_for_frames()
        rgb    = np.asanyarray(frames.get_color_frame().get_data())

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
            last_bbox, mask = find_bbox(rgb,
                                hsv_low=np.array((80,  30,  30)),  # tweak to your stick
                                hsv_high=np.array((100,255,255)),
                                margin_px=4)
            if last_bbox is None:
                print("No blob detected – skipping")
                continue
            
            # Preview
            cv2.rectangle(rgb, (last_bbox[0], last_bbox[1]), (last_bbox[2], last_bbox[3]), (0,255,0), 2)
            cv2.imshow("RGB/Mask", np.hstack([rgb, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))

            # --- depth prediction on raw RGB ---------------------------------------
            depth_m   = depth_model.estimate_depth(last_rgb)        # metres (float32)
            depth_vis = depth_model.get_color_map(last_rgb)         # 0-1 colormap
            last_depth_vis = (depth_vis*255).astype(np.uint8)
            depth16 = (depth_m * 1000).astype(np.uint16)    # <-- use *raw* depth
            assert depth16.dtype == np.uint16, depth16.dtype

            if not sent_reference and last_bbox:
                assert depth16.dtype == np.uint16, f"depth16 must be uint16, got {depth16.dtype}"
                assert len(K) == 9, f"K must have 9 elements, got {len(K)}"
                xmin, ymin, xmax, ymax = last_bbox
                assert xmax > xmin and ymax > ymin, f"bbox malformed: {last_bbox}"
                cv2.imshow("depth16", (depth16 > 0).astype(np.uint8)*255)



                crop = depth16[last_bbox[1]:last_bbox[3], last_bbox[0]:last_bbox[2]]
                nz   = np.count_nonzero(crop)
                if np.count_nonzero(crop) < 30:          # <── instead of assert
                    last_bbox = expand_bbox(last_bbox, depth16.shape[1], depth16.shape[0])
                    crop = depth16[last_bbox[1]:last_bbox[3], last_bbox[0]:last_bbox[2]]
                if np.count_nonzero(crop) < 30:
                    print("Skipping frame – still empty")
                    continue
                try:
                    client.set_reference(last_rgb, depth16, last_bbox, K)
                except requests.HTTPError:
                    pipe.stop()                    # <-- stop the C++ pipeline first
                    cv2.destroyAllWindows()
                    raise                           # keep the stack-trace

                
                sent_reference = True
                print("reference sent ✔︎")
            elif sent_reference:
                R, t = client.estimate(last_rgb, depth16, last_bbox)
                print("pose:", t, "m", "\n", R)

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

except Exception as exc:
    print("Fatal error:", exc)
    raise                     # still see full traceback
finally:
    pipe.stop()               # ALWAYS executed – 0 seg-faults
    cv2.destroyAllWindows()
    print("done")
