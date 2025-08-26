import time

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
DISPLAY_SCALE     = 0.5        # shrink dashboard to 50% of full size
STABLE_COUNT      = 5        # n consecutive good frames before auto-pick
# USE_PINK_FALLBACK = False    # fallback to pink detection if marker missing
Z_SAFETY_HEIGHT   = 45       # mm above detected surface before moves
R_GRIPPER_OFFSET  = 25       # degree of gripper offset


def main():
    detector = CameraController()

    # update marker size
    detector.marker_length = MARKER_SIZE

    # 2. Wait for start
    detector.wait_for_start()
    cv2.destroyAllWindows()

    # 3. Connect robot
    # robot = DoBotController(homeX=200, homeY=0, homeZ=75, homeR=25)

    # robot.moveLinear(219, 26, -20, 25)
    # time.sleep(10)

    cv2.namedWindow("Dashboard", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Dashboard", 1600, 900)

    print("[SEQUENCE]   Starting automatic pick-and-place…")

    while True:
        try:
            # frame = detector.get_frame_color()
            rgb, depth16 = detector.get_aligned_frames()

            # depth_vis = detector.depth_model.get_depth_map(rgb)
            # frame_depth = detector.get_frame_depth()
            depth_cam = detector.depth_to_gray(depth16)

            center_marker, coordinate_marker, view_marker = detector.detect_single_marker(rgb, desired_id=MARKER_ID)
            # center_object, coordinate_object, view_object = detector.detect_object_pose(rgb, detector.get_frame_depth(), bbox=None)
            # print(f"object center:{center_object}, object coordinate:{coordinate_object}")
            
            
            dash = make_dashboard(tl=view_marker, tr=None, bl=None, br=None, overall_scale=DISPLAY_SCALE)
            if dash is not None:
                cv2.imshow("Dashboard", view_marker)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # ESC
                break
            time.sleep(0.1)
            
        except KeyboardInterrupt:
            break

    detector.shutdown()
    # robot.dobotDisconnect()
    cv2.destroyAllWindows()
    print("[SEQUENCE]   Program terminated")




    # create dashboard window


    # while True:
    #     try:
    #         frame = detector.get_frame()
    #         depth_vis = detector.depth_model.get_depth_map(frame)

    #         # detect ArUco marker
    #         center, coordinate, dbg = detector.detect_single_marker(frame, desired_id=MARKER_ID)

    #         dash = make_dashboard(tl=frame, tr=dbg, bl=depth_vis, br=None, overall_scale=DISPLAY_SCALE)
    #         # dash = resize_for_display(dash_full, DISPLAY_SCALE) if dash_full is not None else None

    #         if dash is not None:
    #             cv2.imshow("Dashboard", dash)


    #         pickX, pickY, pickZ, pickR = last_coord
    #         print(f"[PICK]       Detected (mm): x={pickX:.1f} y={pickY:.1f} z={pickZ:.1f} r={pickR:.1f}")

    #         # raise to safe height above surface
    #         pickZ += Z_SAFETY_HEIGHT
    #         # pickR += R_GRIPPER_OFFSET

    #         # example drop target
    #         targetX, targetY, targetZ, targetR = 150, 150, -75 + Z_SAFETY_HEIGHT, 0


    #         # robot.pickAndPlace(pickX, pickY, -20, pickR,
    #         #                    targetX, targetY, targetZ, targetR)
    #         print("[SEQUENCE]   Pick-and-place complete.")
    #         print("-----------------------------------Pick and Place Done-----------------------------")
    #     except KeyboardInterrupt:
    #         break

    # detector.shutdown()
    # # robot.dobotDisconnect()
    # cv2.destroyAllWindows()
    # print("[SEQUENCE]   Program terminated")


if __name__ == "__main__":
    main()
