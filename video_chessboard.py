import cv2
import numpy as np
import pyrealsense2 as rs


class VideoChessboard:
    def __init__(self,
                 squares_x: int = 7,
                 squares_y: int = 5,
                 square_length: float = 0.03,
                 camera_resolution=(1280, 720),
                 framerate: int = 30):
        # board pattern
        self.pat_size   = (squares_x - 1, squares_y - 1)
        self.square_len = square_length

        # start RealSense pipeline & grab intrinsics
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color,
                          camera_resolution[0],
                          camera_resolution[1],
                          rs.format.bgr8,
                          framerate)
        profile = self.pipeline.start(cfg)
        intr = profile.get_stream(rs.stream.color) \
                      .as_video_stream_profile() \
                      .get_intrinsics()
        self.K = np.array([[intr.fx, 0,      intr.ppx],
                           [0,      intr.fy, intr.ppy],
                           [0,      0,      1        ]], dtype=np.float64)
        self.D = np.array(intr.coeffs, dtype=np.float64)

        # 1) one-time board pose (confirm with 'c')
        self.rvec0, self.tvec0 = self._board_calibration()
        self.R, _  = cv2.Rodrigues(self.rvec0)  # board→camera
        self.Rt     = self.R.T                  # camera→board
        self.t      = self.tvec0.ravel()        # board origin in camera frame

        # 2) compute offsets from test logic
        self.offset    = self._offset_calibration()
        self.calibrated = True

    def _board_calibration(self):
        win = "Board Calibration — press 'c' when ready"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

        objp = np.zeros((self.pat_size[0]*self.pat_size[1], 3), np.float32)
        objp[:, :2] = (np.indices(self.pat_size).T.reshape(-1, 2) * self.square_len)

        print("Align the board in view. Press 'c' to capture calibration.")
        while True:
            img = self.get_frame()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            found, corners = cv2.findChessboardCorners(
                gray, self.pat_size,
                cv2.CALIB_CB_ADAPTIVE_THRESH |
                cv2.CALIB_CB_NORMALIZE_IMAGE
            )

            display = img.copy()
            if found:
                cv2.drawChessboardCorners(display,
                                          self.pat_size,
                                          corners, found)
                cv2.putText(display,
                            "Press 'c' to confirm",
                            (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0,255,0), 2)
            else:
                cv2.putText(display,
                            "Detecting board...",
                            (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0,0,255), 2)

            cv2.imshow(win, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                cv2.destroyWindow(win)
                raise RuntimeError("Board calibration aborted by user")

            if key == ord('c') and found:
                cv2.destroyWindow(win)
                cv2.cornerSubPix(gray, corners, (5,5), (-1,-1),
                                 (cv2.TERM_CRITERIA_EPS |
                                  cv2.TERM_CRITERIA_MAX_ITER,
                                  30, 0.1))
                success, rvec, tvec = cv2.solvePnP(objp, corners,
                                                   self.K, self.D)
                if not success:
                    raise RuntimeError("PnP solve failed on board")
                print("Board calibrated.")
                return rvec, tvec

    def _offset_calibration(self):
        print("Place pink object at desired board-frame origin...")
        while True:
            img = self.get_frame()
            center, mask = self.detect_pink_center(img)
            if not center:
                cv2.imshow("Offset Calibration Mask", mask)
                if cv2.waitKey(1) == ord('q'):
                    raise RuntimeError("Pink marker not found")
                continue

            cv2.circle(img, center, 6, (255,255,255), -1)
            cv2.putText(img,
                        "Press 'c' to confirm",
                        (30,30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0,255,0), 2)
            cv2.imshow("Offset Calibration", img)
            if cv2.waitKey(1) != ord('c'):
                continue

            u, v = center
            # unproject to camera
            m = np.linalg.inv(self.K) @ np.array([u, v, 1.], dtype=np.float64)
            s = (self.Rt @ self.t)[2] / (self.Rt @ m)[2]
            Xc = s * m
            # board-frame raw
            Xb_raw = self.Rt @ (Xc - self.t)

            # desired origin in board frame
            origin_x = 0.2
            origin_y = -0.075
            origin_z = -0.075
            # compute offset
            x_off = origin_x - Xb_raw[0]
            y_off = origin_y + Xb_raw[1]
            z_off = origin_z - Xb_raw[2]
            cv2.destroyAllWindows()
            print(f"Offset calibrated: x={x_off}, y={y_off}, z={z_off}")
            return np.array([x_off, y_off, z_off], dtype=np.float64)

    def wait_for_start(self):
        win = "Ready? Press 's' to start"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        print("Place your object in front of the robot, then press 's' to begin.")
        while True:
            img = self.get_frame()
            cv2.putText(img,
                        "Press 's' to start",
                        (50,50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0,255,0), 2)
            cv2.imshow(win, img)
            if cv2.waitKey(1) == ord('s'):
                break
        cv2.destroyWindow(win)
        print("Starting detection...")

    def get_frame(self):
        frames = self.pipeline.wait_for_frames()
        return np.asanyarray(frames.get_color_frame().get_data())

    def detect_pink_center(self, img):
        hsv   = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower = np.array([160,100,100])
        upper = np.array([180,255,255])
        mask  = cv2.inRange(hsv, lower, upper)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None, mask
        c = max(cnts, key=cv2.contourArea)
        M = cv2.moments(c)
        if M["m00"] == 0:
            return None, mask
        cx = int(M["m10"]/M["m00"])
        cy = int(M["m01"]/M["m00"])
        return (cx, cy), mask

    def backproject(self, u: int, v: int):
        m = np.linalg.inv(self.K) @ np.array([u, v, 1.], dtype=np.float64)
        s = (self.Rt @ self.t)[2] / (self.Rt @ m)[2]
        Xc = s * m
        Xb_raw = self.Rt @ (Xc - self.t)
        # apply offset
        x = Xb_raw[0] + self.offset[0]
        y = -Xb_raw[1] + self.offset[1]
        z = Xb_raw[2] + self.offset[2]
        # mm conversion
        return x*1000, y*1000, z*1000

    def shutdown(self):
        self.pipeline.stop()