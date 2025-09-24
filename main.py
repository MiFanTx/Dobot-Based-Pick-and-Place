#!/usr/bin/env python3

import os
import warnings

# Suppress warnings for clean startup
warnings.filterwarnings("ignore", message="xFormers not available")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")

from collections import deque

import cv2
import numpy as np

from CameraController import CameraController, make_dashboard
from DoBotController import DoBotController

# ------------------------------------------------------------------
# USER CONFIG
# ------------------------------------------------------------------
MARKER_ID_A       = 0        # Primary Aruco marker ID
MARKER_ID_B       = 1        # Secondary Aruco marker ID (for orientation)
MARKER_SIZE       = 0.014    # Actual length of marker in m
DISPLAY_SCALE     = 1        # Scale dashboard for display
STABLE_COUNT      = 50       # n consecutive good frames before auto-pick
Z_SAFETY_HEIGHT   = 45       # mm above detected surface before moves
R_GRIPPER_OFFSET  = 25       # degree of gripper offset

USE_DUAL_MARKERS  = True     # Try dual marker detection first
USE_DEPTH_ANYTHING = True    # Use DA-V2 for metric depth
USE_WORKSPACE_GATING = True  # Reject picks outside workspace

# ------------------------------------------------------------------
# Detection Helper Function
# ------------------------------------------------------------------

def robust_median_xyz(coords, mad_thresh=3.5):
    """
    coords: list of [x, y, z, r]
    Returns median x/y/z after per-axis MAD outlier rejection.
    If all points get rejected, falls back to simple median (no rejection).
    """
    arr = np.asarray(coords, dtype=float)  # shape (N,4)
    xyz = arr[:, :3]

    # Coordinate-wise medians
    med = np.median(xyz, axis=0)  # (3,)

    # Coordinate-wise MAD (median absolute deviation)
    abs_dev = np.abs(xyz - med)
    mad = np.median(abs_dev, axis=0)  # (3,)

    # Avoid division by zero: where MAD=0, treat as all inliers on that axis
    mad_safe = np.where(mad == 0, 1.0, mad)

    # Robust z-score per axis (0.6745 makes it ~std if data were normal)
    rzs = 0.6745 * abs_dev / mad_safe  # (N,3)

    # Keep samples that are inliers on *all* three axes
    inlier_mask = np.all(rzs <= mad_thresh, axis=1)

    if not np.any(inlier_mask):
        # If everything was rejected, fall back to plain medians
        inlier_xyz = xyz
    else:
        inlier_xyz = xyz[inlier_mask]

    # Return coordinate-wise medians of inliers
    med_inliers = np.median(inlier_xyz, axis=0)  # (3,)
    return float(med_inliers[0]), float(med_inliers[1]), float(med_inliers[2])

# ------------------------------------------------------------------
# Main Program
# ------------------------------------------------------------------

def main():
    print("[SYSTEM]     Starting main.py")
    
    # 1) Camera init
    try:
        detector = CameraController()
        detector.marker_length = MARKER_SIZE
        print("[CAMERA]     Camera initialized successfully")
    except Exception as e:
        print(f"[CAMERA]     Camera initialization failed: {e}")
        return
    
    # 2) Wait for start
    try:
        print("[READY]      Press 's' to start or Ctrl+C to skip...")
        detector.wait_for_start()
    except KeyboardInterrupt:
        print("[READY]     Start screen skipped")
    except Exception as e:
        print(f"[READY]      Start screen error: {e}")
    
    cv2.destroyAllWindows()  # clear any splash windows
    
    # 3) Connect robot
    robot = None
    robot_connected = False
    try:
        robot = DoBotController(homeX=200, homeY=0, homeZ=75, homeR=0 + R_GRIPPER_OFFSET) # Home Coordinate
        robot_connected = True
    except Exception as e:
        print(f"Robot connection failed: {e}")
        print(" Running in simulation mode")
        robot_connected = False
    
    # 4) Dashboard window once
    window_name = "Warehouse Pick-and-Place Dashboard"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1600, 900)
    
    print("\n[SEQUENCE]   Controls:")
    print("[SEQUENCE]   'q' - Quit")
    print("[SEQUENCE]   'p' - Manual pick trigger")
    print("[SEQUENCE]   's' - Test detection")
    print("[SEQUENCE]   'd' - Toggle debug")
    print("[SEQUENCE]   'h' - HSV tuning")
    print("-----------------------------------Waiting for User Input-----------------------")


    def run_detection_cycle():
            good_frames = 0
            frame_count = 0
            stable_coords = deque(maxlen=STABLE_COUNT)  # holds consecutive good frames

            while True:
                frame = detector.get_frame_color()
                if frame is None:
                    cv2.waitKey(5)
                    continue

                frame_count += 1

                # Depth fetch (best-effort)
                try:
                    depth_cam = detector.get_frame_depth()
                    if depth_cam is not None:
                        depth_display = detector.depth_to_gray(depth_cam)
                        depth_display = cv2.cvtColor(depth_display, cv2.COLOR_GRAY2BGR)
                    else:
                        depth_display = None

                    depth_vis = None
                    if hasattr(detector, 'depth_model') and detector.depth_model is not None:
                        if hasattr(detector.depth_model, 'get_color_map'):
                            try:
                                depth_vis = detector.depth_model.get_color_map(frame)
                            except Exception as e:
                                if detector.debug:
                                    print(f"[DEPTH]      Depth visualization error: {e}")
                                depth_vis = None
                except Exception as e:
                    if detector.debug:
                        print(f"[DEPTH]      Error getting depth: {e}")
                    depth_cam = None
                    depth_display = None
                    depth_vis = None

                # Detection
                center = None
                coordinate = None
                dbg = frame.copy()
                try:
                    if USE_DUAL_MARKERS:
                        center, coordinate, dbg = detector.detect_fused_object(
                            frame,
                            marker_id_a=MARKER_ID_A,
                            marker_id_b=MARKER_ID_B,
                            enable_dual_markers=USE_DUAL_MARKERS,
                            enable_depth_anything=USE_DEPTH_ANYTHING,
                            enable_workspace_gating=USE_WORKSPACE_GATING
                        )
                    else:
                        center, coordinate, dbg = detector.detect_single_marker(
                            frame, desired_id=MARKER_ID_A
                        )
                except Exception as e:
                    print(f"[DETECTION] Error: {e}")
                    dbg = frame.copy()
                    cv2.putText(dbg, f"Detection Error: {str(e)[:40]}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # Dashboard compose
                try:
                    tl = frame if frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
                    tr = dbg if dbg is not None else tl.copy()
                    bl = depth_vis if depth_vis is not None else tl.copy()
                    br = depth_display if depth_display is not None else tl.copy()

                    dash = make_dashboard(tl=tl, tr=tr, bl=bl, br=br, overall_scale=DISPLAY_SCALE)
                    if dash is not None:
                        status_text = f"Frame: {frame_count} | Good: {good_frames}/{STABLE_COUNT}"
                        status_text += " | Robot: Connected" if robot_connected else " | Robot: Simulation"
                        cv2.putText(dash, status_text, (10, dash.shape[0] - 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                        if center is not None and coordinate is not None:
                            cv2.putText(dash,
                                        f"DETECTED: ({coordinate[0]:.0f}, {coordinate[1]:.0f}, {coordinate[2]:.0f})",
                                        (10, dash.shape[0] - 50),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.imshow(window_name, dash)
                    else:
                        cv2.imshow(window_name, frame)
                except Exception as e:
                    print(f"[DASHBOARD] Error: {e}")
                    if frame is not None:
                        cv2.imshow(window_name, frame)

                # Key handling
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    print("[SYSTEM] Quitting...")
                    return None, True
                elif key == ord('p') and coordinate is not None:
                    print("[MANUAL] Manual pick triggered")
                    # Manual pick uses the current detection (unchanged)
                    return coordinate, False
                elif key == ord('s'):
                    if center is not None and coordinate is not None:
                        print(f"Detection: {coordinate}")
                        if robot_connected:
                            print("Would execute pick-and-place")
                        else:
                            print("Simulation mode - no robot action")
                    else:
                        print("No detection")
                elif key == ord('d'):
                    detector.debug = not detector.debug
                    print(f"Debug: {'ON' if detector.debug else 'OFF'}")
                elif key == ord('h'):
                    print("Starting HSV tuning...")
                    try:
                        detector.tune_workspace_hsv(frame)
                        print("HSV tuning completed")
                    except Exception as e:
                        print(f"HSV tuning failed: {e}")

                # Stability / auto-pick logic — average XYZ only, keep last angle R
                if coordinate is not None:
                    stable_coords.append(coordinate)
                    good_frames = len(stable_coords)

                    detection_type = "FUSED" if USE_DUAL_MARKERS else "SINGLE"
                    cv2.setWindowTitle(window_name,
                                    f"Dashboard ({detection_type} detected {good_frames}/{STABLE_COUNT})")
                    if good_frames >= STABLE_COUNT:
                        # Robust median with MAD outlier rejection on XYZ
                        rx, ry, rz = robust_median_xyz(list(stable_coords), mad_thresh=3.5)
                        lastR = stable_coords[-1][3]  # keep the latest angle (no averaging)

                        robust_coord = [rx, ry, rz, lastR]
                        print(f"[SEQUENCE]   {STABLE_COUNT} stable detections - auto pick (robust median XYZ, last R).")
                        return robust_coord, False
                else:
                    # lost target: reset buffer & counter
                    stable_coords.clear()
                    good_frames = 0
                    cv2.setWindowTitle(window_name, "Dashboard (no detection)")


    try:
        while True:
            coord, quit_flag = run_detection_cycle()
            if quit_flag:
                break  # leave outer loop; proceed to shutdown
            
            if coord is None:
                # No stable target this cycle; keep scanning
                continue
            
            # Execute pick & place
            pickX, pickY, pickZ, pickR = coord
            print(f"[PICK]       Target: x={pickX:.1f} y={pickY:.1f} z={pickZ:.1f} r={pickR:.1f}")
            safePickZ = pickZ + Z_SAFETY_HEIGHT
            targetX, targetY, targetZ, targetR = 150, 150, -75 + Z_SAFETY_HEIGHT, 0 + R_GRIPPER_OFFSET
            
            if robot_connected and robot is not None:
                try:
                    robot.pickAndPlace(pickX, pickY, targetZ, pickR + R_GRIPPER_OFFSET,
                                       targetX, targetY, targetZ, targetR)
                    print("-----------------------------------Pick and Place Done--------------------------")
                except Exception as e:
                    print(f"Robot error: {e}")
            else:
                print(" Simulation pick-and-place:")
                print(f"   Pick: ({pickX:.1f}, {pickY:.1f}, {safePickZ:.1f}, {pickR:.1f})")
                print(f"   Place: ({targetX:.1f}, {targetY:.1f}, {targetZ:.1f}, {targetR:.1f})")
            
            cv2.waitKey(300)  # 300 ms pause; adjust if needed and if pickAndPlace is non-blocking
            # Loop back to run_detection_cycle() for the next object
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback; traceback.print_exc()
    
    # Shutdown
    try:
        detector.shutdown()
    except Exception as e:
        print(f"[ERROR]     Camera shutdown error: {e}")
    
    if robot_connected and robot is not None:
        try:
            robot.dobotDisconnect()
        except Exception as e:
            print(f"[ERROR]     Robot disconnect error: {e}")
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()