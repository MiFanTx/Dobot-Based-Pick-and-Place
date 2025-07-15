import cv2

from CameraController import CameraController
from DoBotController import DoBotController

z_safety_height = 45 # Z axis upward

def main():
    # 1. Camera calibration (board + offset): press 'c' during prompts
    detector = CameraController(7, 5, 0.03)

    # 2. Wait for user to signal start ('s') with the actual workpiece in view
    detector.wait_for_start()
    cv2.destroyAllWindows()  # remove calibration windows

    # 3. Connect and home the Dobot after 's'
    robot = DoBotController(homeX=200, homeY=0, homeZ=75, homeR = 25)

    print("[SEQUENCE]   Starting automatic pick-and-place…")

    # 4. Perform detection-and-pick loop
    # cv2.namedWindow("Detection Debug", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("Pink Mask",       cv2.WINDOW_AUTOSIZE)

    while True:
        # fetch a frame and detect the pink object
        frame = detector.get_frame()
        center, coordinate, mask = detector.detect_pink_object(frame)

        # show feedback
        # debug = frame.copy()
        if center:
            cv2.circle(mask, center, 8, (0,255,0), 2)
            cv2.putText(mask,
                        f"Center: {center}",
                        (10, mask.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

        # cv2.imshow("Detection Debug", debug)
        cv2.imshow("Pink Mask",       mask)

        # once the object is detected, perform pick-and-place
        if center:
            # u, v = center
            # Xb, Yb, Zb = detector.backproject(u, v)
            print(f"[PICK]       Coordinates (mm): x = {coordinate[0]:.1f}, y = {coordinate[1]:.1f}, z = {coordinate[2]:.1f}, r = {coordinate[3]:.1f}")
            # fixed target place coordinates
            targetX, targetY, targetZ, targetR = 150, 150, -75 + z_safety_height, -90
            coordinate[2] += z_safety_height # safety height
            coordinate[3] += 40              # r offset
            targetR += 40                    # r offset
            robot.pickAndPlace(coordinate[0], coordinate[1], coordinate[2], coordinate[3], targetX, targetY, targetZ, targetR)
            print("[SEQUENCE]   Pick-and-place complete")
            print("-----------------------------------Pick and Place Done-----------------------------")

            break

    # cleanup
    detector.shutdown()
    robot.dobotDisconnect()
    cv2.destroyAllWindows()
    print("[SEQUENCE]   Program terminated")

if __name__ == "__main__":
    main()
