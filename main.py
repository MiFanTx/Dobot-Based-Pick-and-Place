#!/usr/bin/env python3
"""
Final Corrected Main.py - Uses EXACT method names from your CameraController
==========================================================================

This version:
1. Uses only methods that actually exist in your CameraController
2. Fixes dashboard display properly
3. Handles missing attributes gracefully
4. Provides proper error handling
"""

import os
import warnings

# Suppress warnings for clean startup
warnings.filterwarnings("ignore", message="xFormers not available")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")

import cv2
import numpy as np

from CameraController import (CameraController, make_dashboard,
                              resize_for_display)
from DoBotController import DoBotController

# ------------------------------------------------------------------
# USER CONFIG  (EDIT THESE)
# ------------------------------------------------------------------
MARKER_ID_A       = 0        # Primary Aruco marker ID
MARKER_ID_B       = 1        # Secondary Aruco marker ID (for orientation)
MARKER_SIZE       = 0.014    # Actual length of marker in m
DISPLAY_SCALE     = 1        # Scale dashboard for display
STABLE_COUNT      = 5        # n consecutive good frames before auto-pick
Z_SAFETY_HEIGHT   = 45       # mm above detected surface before moves
R_GRIPPER_OFFSET  = 25       # degree of gripper offset

USE_DUAL_MARKERS  = True     # Try dual marker detection first
USE_DEPTH_ANYTHING = True    # Use DA-V2 for metric depth
USE_WORKSPACE_GATING = True  # Reject picks outside workspace


def main():
    print("[SYSTEM] Starting Final Corrected Main.py")
    print("=" * 50)
    
    # 1. Camera initialization with error handling
    try:
        detector = CameraController()
        detector.marker_length = MARKER_SIZE
        print("✅ Camera initialized successfully")
    except Exception as e:
        print(f"❌ Camera initialization failed: {e}")
        return
    
    # 2. Wait for start (handle gracefully)
    try:
        print("[READY] Press 's' to start or Ctrl+C to skip...")
        detector.wait_for_start()
    except KeyboardInterrupt:
        print("[READY] Start screen skipped")
    except Exception as e:
        print(f"[READY] Start screen error: {e}")
    
    cv2.destroyAllWindows()  # Clear any existing windows
    
    # 3. Connect robot with error handling
    robot = None
    robot_connected = False
    try:
        robot = DoBotController(homeX=200, homeY=0, homeZ=75, homeR=25)
        robot_connected = True
        print("✅ Robot connected successfully")
    except Exception as e:
        print(f"⚠️  Robot connection failed: {e}")
        print("🤖 Running in simulation mode")
        robot_connected = False
    
    print("[SEQUENCE] Starting automatic pick-and-place…")
    
    # 4. Create dashboard window with proper settings
    window_name = "Warehouse Pick-and-Place Dashboard"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1600, 900)
    
    print("\n Controls:")
    print("  'q' - Quit")
    print("  'p' - Manual pick trigger")
    print("  's' - Test detection")
    print("  'd' - Toggle debug")
    print("  'h' - HSV tuning")
    print("=" * 50)
    
    good_frames = 0
    last_coord = None
    frame_count = 0
    
    try:
        while True:
            # Get frames using CORRECT method names from your CameraController
            frame = detector.get_frame_color()  # ✅ This method exists
            if frame is None:
                print("  No camera frame")
                continue
            
            frame_count += 1
            
            # Get depth frames using CORRECT method names
            try:
                depth_cam = detector.get_frame_depth()  # ✅ This method exists
                
                # Convert depth to displayable format
                if depth_cam is not None:
                    depth_display = detector.depth_to_gray(depth_cam)  # ✅ This method exists
                    depth_display = cv2.cvtColor(depth_display, cv2.COLOR_GRAY2BGR)
                else:
                    depth_display = None
                
                # Try to get depth visualization if available
                depth_vis = None
                if hasattr(detector, 'depth_model') and detector.depth_model is not None:
                    try:
                        # Check if get_color_map method exists
                        if hasattr(detector.depth_model, 'get_color_map'):
                            depth_vis = detector.depth_model.get_color_map(frame)
                    except Exception as e:
                        if detector.debug:
                            print(f"[DEPTH] Depth visualization error: {e}")
                        depth_vis = None
                
            except Exception as e:
                if detector.debug:
                    print(f"[DEPTH] Error getting depth: {e}")
                depth_cam = None
                depth_display = None
                depth_vis = None
            
            # MAIN DETECTION using CORRECT method signature
            center = None
            coordinate = None
            dbg = frame.copy()
            
            try:
                if USE_DUAL_MARKERS:
                    # Use detect_fused_object with CORRECT parameters
                    center, coordinate, dbg = detector.detect_fused_object(
                        frame, 
                        marker_id_a=MARKER_ID_A,
                        marker_id_b=MARKER_ID_B,
                        enable_dual_markers=USE_DUAL_MARKERS,
                        enable_depth_anything=USE_DEPTH_ANYTHING,
                        enable_workspace_gating=USE_WORKSPACE_GATING
                    )
                else:
                    # Fallback to single marker detection
                    center, coordinate, dbg = detector.detect_single_marker(frame, desired_id=MARKER_ID_A)
                    
            except Exception as e:
                print(f"[DETECTION] Error: {e}")
                center, coordinate = None, None
                dbg = frame.copy()
                cv2.putText(dbg, f"Detection Error: {str(e)[:40]}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Build dashboard using CORRECT function (make_dashboard exists)
            try:
                # Prepare all panels with fallbacks
                tl = frame if frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
                tr = dbg if dbg is not None else tl.copy()
                bl = depth_vis if depth_vis is not None else (depth_display if depth_display is not None else tl.copy())
                br = depth_display if depth_display is not None else tl.copy()
                
                # Create dashboard using the EXISTING make_dashboard function
                dash = make_dashboard(tl=tl, tr=tr, bl=bl, br=br, overall_scale=DISPLAY_SCALE)
                
                if dash is not None:
                    # Add status information
                    status_text = f"Frame: {frame_count} | Good: {good_frames}/{STABLE_COUNT}"
                    if robot_connected:
                        status_text += " | Robot: Connected"
                    else:
                        status_text += " | Robot: Simulation"
                    
                    cv2.putText(dash, status_text, (10, dash.shape[0] - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    
                    # Show detection status
                    if center is not None and coordinate is not None:
                        detection_text = f"DETECTED: ({coordinate[0]:.0f}, {coordinate[1]:.0f}, {coordinate[2]:.0f})"
                        cv2.putText(dash, detection_text, (10, dash.shape[0] - 50),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    else:
                        cv2.putText(dash, "NO DETECTION", (10, dash.shape[0] - 50),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    cv2.imshow(window_name, dash)
                else:
                    # Fallback display
                    cv2.imshow(window_name, frame)
                    
            except Exception as e:
                print(f"[DASHBOARD] Error: {e}")
                # Emergency fallback
                if frame is not None:
                    cv2.imshow(window_name, frame)
            
            # Handle user input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # ESC
                print("[SYSTEM] Quitting...")
                last_coord = None
                break
                
            elif key == ord('p') and coordinate:  # Manual pick
                print("[MANUAL] Manual pick triggered")
                last_coord = coordinate
                break
                
            elif key == ord('s'):  # Test detection
                if center is not None and coordinate is not None:
                    print(f"✅ Detection: {coordinate}")
                    if robot_connected:
                        print("🤖 Would execute pick-and-place")
                    else:
                        print("🤖 Simulation mode - no robot action")
                else:
                    print("❌ No detection")
                    
            elif key == ord('d'):  # Toggle debug
                detector.debug = not detector.debug
                print(f"🐛 Debug: {'ON' if detector.debug else 'OFF'}")
                
            elif key == ord('h'):  # HSV tuning
                print("🎨 Starting HSV tuning...")
                try:
                    detector.tune_workspace_hsv(frame)  # ✅ This method exists
                    print("✅ HSV tuning completed")
                except Exception as e:
                    print(f"❌ HSV tuning failed: {e}")
            
            # Auto-pick logic
            if coordinate:
                good_frames += 1
                last_coord = coordinate
                detection_type = "FUSED" if USE_DUAL_MARKERS else "SINGLE"
                cv2.setWindowTitle(window_name, f"Dashboard ({detection_type} detected {good_frames}/{STABLE_COUNT})")
                
                if good_frames >= STABLE_COUNT:
                    print(f"🎯 {STABLE_COUNT} stable detections - auto pick!")
                    break
            else:
                good_frames = 0
                cv2.setWindowTitle(window_name, "Dashboard (no detection)")
    
    except KeyboardInterrupt:
        print("\n⏹️  Interrupted by user")
        last_coord = None
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        last_coord = None
    
    # Execute pick and place if we have coordinates
    if last_coord:
        pickX, pickY, pickZ, pickR = last_coord
        print(f"[PICK] Target: x={pickX:.1f} y={pickY:.1f} z={pickZ:.1f} r={pickR:.1f}")
        
        pickZ += Z_SAFETY_HEIGHT
        targetX, targetY, targetZ, targetR = 150, 150, -75 + Z_SAFETY_HEIGHT, 0
        
        if robot_connected and robot is not None:
            try:
                robot.pickAndPlace(pickX, pickY, pickZ, pickR,
                                   targetX, targetY, targetZ, targetR)
                print("✅ Pick-and-place completed (simulation)")
                print("-----------------------------------Pick and Place Done-----------------------------")
            except Exception as e:
                print(f"❌ Robot error: {e}")
        else:
            print("🤖 Simulation pick-and-place:")
            print(f"   Pick: ({pickX:.1f}, {pickY:.1f}, {pickZ:.1f}, {pickR:.1f})")
            print(f"   Place: ({targetX:.1f}, {targetY:.1f}, {targetZ:.1f}, {targetR:.1f})")
    else:
        print("[SEQUENCE] No valid detection; aborting pick.")
    
    # Cleanup using CORRECT method names
    try:
        detector.shutdown()  # ✅ This method exists
        print("✅ Camera shutdown")
    except Exception as e:
        print(f"⚠️  Camera shutdown error: {e}")
    
    if robot_connected and robot is not None:
        try:
            robot.dobotDisconnect()  # ✅ This method exists
            print("✅ Robot disconnected")
        except Exception as e:
            print(f"⚠️  Robot disconnect error: {e}")
    
    cv2.destroyAllWindows()
    print("✅ Program terminated successfully")

if __name__ == "__main__":
    main()

