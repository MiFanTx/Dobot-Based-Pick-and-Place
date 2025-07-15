import cv2
import numpy as np
import pyrealsense2 as rs

from DepthController import DepthController


class CameraController:
    def __init__(self,
                 squares_x: int = 7,
                 squares_y: int = 5,
                 square_length: float = 0.03,
                 camera_resolution=(1280, 720),
                 framerate: int = 30):
            
        # board pattern (number of inner corners)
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
        intr = (profile.get_stream(rs.stream.color)
                        .as_video_stream_profile()
                        .get_intrinsics())
        self.K = np.array([[intr.fx, 0,      intr.ppx],
                           [0,      intr.fy, intr.ppy],
                           [0,      0,      1       ]], dtype=np.float64)
        self.D = np.array(intr.coeffs, dtype=np.float64)

        self.depth_model = DepthController(encoder='vitl', 
                                        checkpoint_dir='checkpoints',
                                        grayscale=False)

        # get back project parameter from calibration
        self.rvec0, self.tvec0, self.offset = self._calibration()

        

    def _calibration(self):
        """
        1) Press 'c' to capture chessboard pose (solvePnP).
        2) Compute pixel center of inner corners.
        3) Build self.R, self.Rt, self.t so backproject() works.
        4) Back project that center → (Xc,Yc,Zc).
        5) Compute model_center and offset = model_center - observed.
        """
        win = "Board Calibration — press 'c' when aligned"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        

        # prepare 3D model points of chessboard corners
        objp = np.zeros((self.pat_size[0]*self.pat_size[1], 3), np.float32)
        objp[:, :2] = (np.indices(self.pat_size)
                         .T.reshape(-1, 2)
                         * self.square_len)

        print("[CALIB]      Align the board in view. Press 'c' to capture calibration.")
        while True:
            img = self.get_frame()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            found, corners = cv2.findChessboardCorners(
                gray, self.pat_size,
                cv2.CALIB_CB_ADAPTIVE_THRESH |
                cv2.CALIB_CB_NORMALIZE_IMAGE
            )

            disp = img.copy()
            if found:
                cv2.drawChessboardCorners(disp, self.pat_size, corners, True)
                cv2.putText(disp, "Press 'c' to confirm",
                            (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0,255,0), 2)
            else:
                cv2.putText(disp, "Detecting board...",
                            (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0,0,255), 2)

            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c') and found:
                print("[CALIB]      Chessboard found, refining corners…")
                cv2.destroyWindow(win)
                # refine corner positions
                term = (cv2.TERM_CRITERIA_EPS |
                        cv2.TERM_CRITERIA_MAX_ITER,
                        30, 0.1)
                cv2.cornerSubPix(gray, corners, (5,5), (-1,-1), term)
                _, rvec, tvec = cv2.solvePnP(objp, corners,
                                             self.K, self.D)
                break
            elif key == ord('q'):
                cv2.destroyWindow(win)
                raise RuntimeError("Board calibration aborted")

        # 1) Pixel‐center of all detected corners
        pts = corners.reshape(-1, 2)
        u, v = np.mean(pts, axis=0).astype(int)

        # 2) Build camera←→board transforms so backproject() can run
        R, _        = cv2.Rodrigues(rvec)
        self.R      = R
        self.Rt     = R.T
        self.t      = tvec.ravel()

        # unproject to camera
        m = np.linalg.inv(self.K) @ np.array([u, v, 1.], dtype=np.float64)
        s = (self.Rt @ self.t)[2] / (self.Rt @ m)[2]
        Xc = s * m
        # board-frame raw
        Xb_raw = self.Rt @ (Xc - self.t)

        origin = np.array([0.225, 0.025, -0.075], dtype=np.float64)
        # x_origin = 0.222
        # y_origin = 0.030
        # z_origin = -0.075

        # compute offset
        offset = origin.copy()
        offset[0] = origin[0] - Xb_raw[0]
        offset[1] = origin[1] + Xb_raw[1]
        offset[2] = origin[2] - Xb_raw[2]

        print("[CALIB]      Calibration complete")
        print(f"[CALIB]      Model center       : {origin[0]:.3f}, {origin[1]:.3f}, {origin[2]:.3f}")
        print(f"[CALIB]      Observed center    : {Xb_raw[0]:.3f}, {Xb_raw[1]:.3f}, {Xb_raw[2]:.3f}")
        print(f"[CALIB]      Computed offset    : {offset[0]:.3f}, {offset[1]:.3f}, {offset[2]:.3f}")
        
        win = "Calibration result"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        img = self.get_frame()
        cv2.circle(img, (u, v), 3, (0,0,255), -1)
        cv2.imshow(win, img.copy())

        win = "Depth result"
        result = self.depth_model.get_depth_map(img.copy())
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(win, result)
        print("-----------------------------------Calibration Done--------------------------------")

        return rvec, tvec, offset

    def wait_for_start(self):
        win = "Ready? Press 's' to start"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        print("[READY]      Place your object and press 's' to begin.")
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
        print("[READY]      Program Started")
        print("-----------------------------------Program Started---------------------------------")


    def get_frame(self):
        frames = self.pipeline.wait_for_frames()
        return np.asanyarray(frames.get_color_frame().get_data())

    def detect_pink_object(self, img):
        hsv   = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower = np.array([160,100,100])
        upper = np.array([180,255,255])
        mask  = cv2.inRange(hsv, lower, upper)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None, mask
        c = max(cnts, key=cv2.contourArea)
        # 3d coordinates
        rect = cv2.minAreaRect(c)
        box2d = cv2.boxPoints(rect).astype(int)
        p3d = np.array([self.backproject(u,v) for (u,v) in box2d])
        v3d   = p3d[1] - p3d[0] if np.linalg.norm(p3d[1]-p3d[0])>np.linalg.norm(p3d[2]-p3d[1]) else p3d[2]-p3d[1]
        yaw   = np.degrees(np.arctan2(v3d[1], v3d[0]))
        r = np.clip(yaw, -125, 175)
        x, y, z = p3d.mean(axis=0)
        # 2d center
        M = cv2.moments(c)
        if M["m00"] == 0:
            return None, mask
        cx = int(M["m10"]/M["m00"])
        cy = int(M["m01"]/M["m00"])
        return (cx, cy), [x, y, z, r], mask

    def backproject(self, u: int, v: int):
        m = np.linalg.inv(self.K) @ np.array([u, v, 1.], dtype=np.float64)
        s = (self.Rt @ self.t)[2] / (self.Rt @ m)[2]
        Xc = s * m
        Xb_raw = self.Rt @ (Xc - self.t)
        # apply offset
        x =  Xb_raw[0] + self.offset[0]
        y = -Xb_raw[1] + self.offset[1]
        z =  Xb_raw[2] + self.offset[2]
        # mm conversion
        return x*1000, y*1000, z*1000

    def get_depth(self):
        result = self.depth_model.get_depth_map()
        cv2.imshow()

    def shutdown(self):
        self.pipeline.stop()