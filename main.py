import cv2

from CameraController import CameraController
from DoBotController import DoBotController


def main():
    # 1. Camera calibration (board + offset): press 'c' during prompts
    detector = CameraController(7, 5, 0.03)

    # 2. Wait for user to signal start ('s') with the actual workpiece in view
    detector.wait_for_start()
    cv2.destroyAllWindows()  # remove calibration windows

    # 3. Connect and home the Dobot after 's'
    robot = DoBotController(homeX=200, homeY=0, homeZ=75)

    print("Starting automatic pick-and-place sequence...")

    # 4. Perform detection-and-pick loop
    cv2.namedWindow("Detection Debug", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("Pink Mask",       cv2.WINDOW_AUTOSIZE)

    while True:
        # fetch a frame and detect the pink object
        frame = detector.get_frame()
        center, mask = detector.detect_pink_center(frame)

        # show feedback
        debug = frame.copy()
        if center:
            cv2.circle(debug, center, 8, (0,255,0), 2)
            cv2.putText(debug,
                        f"Center: {center}",
                        (10, debug.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

        cv2.imshow("Detection Debug", debug)
        cv2.imshow("Pink Mask",       mask)

        # once the object is detected, perform pick-and-place
        if center:
            u, v = center
            Xb, Yb, Zb = detector.backproject(u, v)
            print(f"→ pick coords (mm): x={Xb:.1f}, y={Yb:.1f}, z={Zb:.1f}")
            # fixed target place coordinates
            targetX, targetY, targetZ = 200, 100, -75
            robot.pickAndPlace(Xb, Yb, Zb, targetX, targetY, targetZ)
            print("Pick-and-place complete.")
            break

    # cleanup
    detector.shutdown()
    robot.dobotDisconnect()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
