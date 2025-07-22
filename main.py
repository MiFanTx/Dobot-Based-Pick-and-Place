import cv2
import numpy as np

from CameraController import (CameraController, make_dashboard,
                              resize_for_display)
from DoBotController import DoBotController

# ------------------------------------------------------------------
# USER CONFIG  (EDIT THESE)
# ------------------------------------------------------------------
MARKER_ID         = 0        # Aruco marker ID
MARKER_SIZE       = 0.014     # Actual length of marker in m
DISPLAY_SCALE     = 1        # shrink dashboard to 50% of full size
STABLE_COUNT      = 5        # n consecutive good frames before auto-pick
# USE_PINK_FALLBACK = False    # fallback to pink detection if marker missing
Z_SAFETY_HEIGHT   = 45       # mm above detected surface before moves
R_GRIPPER_OFFSET  = 25       # degree of gripper offset


def main():
    # 1. Camera calibration (press 'c' when chessboard detected)
    detector = CameraController()

    # update marker size
    detector.marker_length = MARKER_SIZE

    # 2. Wait for start
    detector.wait_for_start()
    cv2.destroyAllWindows()

    # 3. Connect robot
    robot = DoBotController(homeX=200, homeY=0, homeZ=75, homeR=25)

    print("[SEQUENCE]   Starting automatic pick-and-place…")

    # create dashboard window
    cv2.namedWindow("Dashboard", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Dashboard", 1600, 900)

    good_frames = 0
    last_coord  = None

    while True:
        frame = detector.get_frame_color()
        depth_vis = detector.depth_model.get_depth_map(frame)
        depth_cam = detector.get_frame_depth()

        # detect ArUco marker
        center, coordinate, dbg = detector.detect_single_marker(frame, desired_id=MARKER_ID)

        # # optional fallback to pink segmentation
        # if center is None and USE_PINK_FALLBACK:
        #     center, coordinate, mask = detector.detect_pink_object(frame)
        #     dbg = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if mask is not None else frame

        # build dashboard
        dash = make_dashboard(tl=frame, tr=dbg, bl=depth_vis, br=depth_cam, overall_scale=DISPLAY_SCALE)
        # dash = resize_for_display(dash_full, DISPLAY_SCALE) if dash_full is not None else None

        if dash is not None:
            cv2.imshow("Dashboard", dash)

        # user input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # ESC
            last_coord = None
            break
        if key == ord('p') and coordinate: # Manual start
            last_coord = coordinate
            break

        # auto-pick after N good frames
        if coordinate:
            good_frames += 1
            last_coord = coordinate
            cv2.setWindowTitle("Dashboard", f"Dashboard (detected {good_frames}/{STABLE_COUNT})")
            if good_frames >= STABLE_COUNT:
                break
        else:
            good_frames = 0
            cv2.setWindowTitle("Dashboard", "Dashboard (no marker)")

    if last_coord:
        pickX, pickY, pickZ, pickR = last_coord
        print(f"[PICK]       Detected (mm): x={pickX:.1f} y={pickY:.1f} z={pickZ:.1f} r={pickR:.1f}")

        # raise to safe height above surface
        pickZ += Z_SAFETY_HEIGHT
        # pickR += R_GRIPPER_OFFSET

        # example drop target
        targetX, targetY, targetZ, targetR = 150, 150, -75 + Z_SAFETY_HEIGHT, 0


        # robot.pickAndPlace(pickX, pickY, -20, pickR,
        #                    targetX, targetY, targetZ, targetR)
        print("[SEQUENCE]   Pick-and-place complete.")
        print("-----------------------------------Pick and Place Done-----------------------------")
    else:
        print("[SEQUENCE]   No valid detection; aborting pick.")

    detector.shutdown()
    robot.dobotDisconnect()
    cv2.destroyAllWindows()
    print("[SEQUENCE]   Program terminated")


if __name__ == "__main__":
    main()
