import cv2

from DoBotController import DoBotController
from video_chessboard import VideoChessboard


def main():
    detector = VideoChessboard(7, 5, 0.03)
    robot    = DoBotController(homeX=200, homeY=0, homeZ=75)

    detector.wait_for_start()

    print("** DEBUG MODE: 'q' to quit, 'p' to pick-and-place **")
    while True:
        img = detector.get_frame()
        center, mask = detector.detect_pink_center(img)

        debug = img.copy()
        if center:
            cv2.circle(debug, center, 8, (0,255,0), 2)
            cv2.putText(debug,
                        f"Center: {center}",
                        (10, debug.shape[0]-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

        cv2.imshow("Detection Debug", debug)
        cv2.imshow("Pink Mask", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p') and center:
            u, v = center
            Xb, Yb, Zb = detector.backproject(u, v)
            print(f"-> pick coords (mm): x={Xb:.1f}, y={Yb:.1f}, z={Zb:.1f}")

            test_height = 0
            Zb += test_height
            targetX, targetY, targetZ = 200, 100, test_height - 75
            robot.pickAndPlace(Xb, Yb, Zb, targetX, targetY, targetZ)
            break

    detector.shutdown()
    robot.dobotDisconnect()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()