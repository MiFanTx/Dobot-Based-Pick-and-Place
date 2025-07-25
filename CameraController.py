#!/usr/bin/env python3
import cv2
import numpy as np
import pyrealsense2 as rs

from DepthController import DepthController
from FoundationPoseClient import FoundationPoseClient


# ---------------------------------------------------------------------------
# Display utilities
# ---------------------------------------------------------------------------
def resize_for_display(img, scale=1.0, inter=cv2.INTER_AREA):
    """Return a scaled copy of img (BGR or gray)."""
    if img is None or scale == 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=inter)


def _to_bgr(img):
    if img is None:
        return None
    return img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def make_dashboard(tl=None, tr=None, bl=None, br=None, overall_scale=1.0, bgcolor=(0, 0, 0)):
    """
    Build a 2x2 mosaic image (top-left, top-right, bottom-left, bottom-right).
    Missing slots become a solid-color cell.
    Use overall_scale to shrink the whole mosaic for display.
    """
    imgs = [tl, tr, bl, br]
    # find first non-None to set reference size
    ref = next((i for i in imgs if i is not None), None)
    if ref is None:
        return None
    ref = _to_bgr(ref)
    H, W = ref.shape[:2]

    def norm(img):
        if img is None:
            return np.full((H, W, 3), bgcolor, np.uint8)
        img = _to_bgr(img)
        if img.shape[0] != H or img.shape[1] != W:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        return img

    top = np.hstack((norm(tl), norm(tr)))
    bot = np.hstack((norm(bl), norm(br)))
    dash = np.vstack((top, bot))

    if overall_scale != 1.0:
        dash = resize_for_display(dash, overall_scale)
    return dash


class CameraController:
    """
    RealSense color capture + chessboard calibration (camera→robot) + ArUco detection.
    """
    def __init__(self,
                 squares_x: int = 7,
                 squares_y: int = 5,
                 square_length: float = 0.028,    # m
                 camera_resolution=(1280, 720),
                 framerate: int = 30,
                 marker_length: float = 0.014     # m
                #  # optional tiny ChArUco
                #  charuco_squares_x: int = 5,
                #  charuco_squares_y: int = 4,
                #  charuco_square: float = 0.007,  # m
                #  charuco_marker: float = 0.005   # m
                 ):
        # chessboard (inner corners) for calibration
        self.pat_size   = (squares_x - 1, squares_y - 1)
        self.square_len = square_length

        # default physical marker size (m)
        self.marker_length = marker_length

        # start RealSense pipeline
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color,
                          camera_resolution[0],
                          camera_resolution[1],
                          rs.format.bgr8,
                          framerate)
        cfg.enable_stream(rs.stream.depth,
                          1280, 
                          720, 
                          rs.format.z16, 
                          framerate)

        profile = self.pipeline.start(cfg)
        self.colorizer = rs.colorizer()

        # camera intrinsics
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0,        intr.ppx],
                           [0,        intr.fy, intr.ppy],
                           [0,        0,        1      ]], dtype=np.float64)
        self.D = np.array(intr.coeffs, dtype=np.float64)

        # monocular depth model
        self.depth_model = DepthController(encoder='vitl',
                                           model_type='metric',
                                           dataset='hypersim',
                                           invert_near=False,
                                           checkpoint_dir='checkpoints',
                                           grayscale=False)

        self.fp = FoundationPoseClient()

        # ArUco dictionary & params
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        try:
            self.aruco_params = cv2.aruco.DetectorParameters()  # OpenCV >= 4.11
        except AttributeError:
            self.aruco_params = cv2.aruco.DetectorParameters_create()
        self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.aruco_params.cornerRefinementWinSize = 7
        self.aruco_params.relativeCornerRefinmentWinSize = 0.5
        self.aruco_params.minMarkerPerimeterRate = 0.01
        self.aruco_params.minMarkerDistanceRate  = 0.01

        # # optional ChArUco board
        # try:
        #     self.charuco_board = cv2.aruco.CharucoBoard(
        #         (charuco_squares_x, charuco_squares_y),
        #         charuco_square,
        #         charuco_marker,
        #         self.aruco_dict)
        # except AttributeError:
        #     self.charuco_board = cv2.aruco.CharucoBoard_create(
        #         charuco_squares_x, charuco_squares_y,
        #         charuco_square, charuco_marker,
        #         self.aruco_dict)

        # dedicated detector if available
        self._aruco_detector = None
        if hasattr(cv2.aruco, "ArucoDetector"):
            try:
                self._aruco_detector = cv2.aruco.ArucoDetector(self.aruco_dict,
                                                               self.aruco_params)
            except Exception:
                pass

        # perform calibration (camera to chessboard; then board to robot via offset)
        self.rvec0, self.tvec0, self.offset = self._calibration()
        self.R_board_cam, _ = cv2.Rodrigues(self.rvec0)
        self.t_board_cam    = self.tvec0.reshape(3)
        self.R_cam_board    = self.R_board_cam.T
        self.t_cam_board    = -self.R_board_cam.T @ self.t_board_cam


    # -----------------------------------------------------------------------
    # Calibration
    # -----------------------------------------------------------------------
    def _calibration(self):
        win = "Board Calibration — press 'c' when aligned"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

        # create chessboard object points coordinates
        objp = np.zeros((self.pat_size[0]*self.pat_size[1], 3), np.float32)
        objp[:, :2] = (np.indices(self.pat_size).T.reshape(-1, 2) *
                       self.square_len)

        print("[CALIB]      Align the board in view. Press 'c' to capture calibration.")
        while True:
            img = self.get_frame_color()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(
                gray, self.pat_size,
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            disp = img.copy()
            if found:
                cv2.drawChessboardCorners(disp, self.pat_size, corners, True)
                cv2.putText(disp, "Press 'c' to confirm", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
                pts = corners.reshape(-1, 2)
                u, v = np.mean(np.append(pts[8:10], pts[14:16], axis=0), axis=0).astype(int)
                cv2.line(disp, (u-10,v), (u+10,v), (0,0,255), 2)
                cv2.line(disp, (u,v-10), (u,v+10), (0,0,255), 2)

            else:
                cv2.putText(disp, "Detecting board...", (20,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
            cv2.imshow(win, disp)

            # wair for c to start calibration
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c') and found:
                print("[CALIB]      Chessboard found, refining corners…")
                cv2.destroyWindow(win)
                term = (cv2.TERM_CRITERIA_EPS |
                        cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
                cv2.cornerSubPix(gray, corners, (5,5), (-1,-1), term)
                _, rvec, tvec = cv2.solvePnP(objp, corners, self.K, self.D)
                break
            elif key == ord('q'):
                cv2.destroyWindow(win)
                raise RuntimeError("Board calibration aborted")

        # finds the center of center box of the chessboard
        pts = corners.reshape(-1, 2)
        u, v = np.mean(np.append(pts[8:10], pts[14:16], axis=0), axis=0).astype(int)

        R, _   = cv2.Rodrigues(rvec)
        self.R = R
        self.Rt= R.T
        self.t = tvec.ravel()

        # planar unprojection to board plane
        m = np.linalg.inv(self.K) @ np.array([u, v, 1.], dtype=np.float64)
        s = (self.Rt @ self.t)[2] / (self.Rt @ m)[2]
        Xc = s * m
        Xb_raw = self.Rt @ (Xc - self.t)

        # measured chessboard center coordinates in robot frame
        origin = np.array([0.219, 0.026, -0.075], dtype=np.float64)

        offset = origin.copy()
        offset[0] = origin[0] - Xb_raw[0]
        offset[1] = origin[1] + Xb_raw[1]  # Y flip matches backproject()
        offset[2] = origin[2] - Xb_raw[2]

        print("[CALIB]      Calibration complete")
        print(f"[CALIB]      Model center    : {origin}")
        print(f"[CALIB]      Observed center : {Xb_raw}")
        print(f"[CALIB]      Computed offset : {offset}")
        print("-----------------------------------Calibration Done--------------------------------")

        return rvec, tvec, offset


    def wait_for_start(self):
        win = "Ready? Press 's' to start"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        print("[READY]      Place your object and press 's' to begin.")
        while True:
            img = self.get_frame_color()
            cv2.putText(img, "Press 's' to start",
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 255, 0), 2)
            cv2.imshow(win, img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('s'), ord('q')):
                break
        cv2.destroyWindow(win)
        print("[READY]      Program Started")
        print("-----------------------------------Program Started---------------------------------")


    def get_frame_color(self):
        frames = self.pipeline.wait_for_frames()
        return np.asanyarray(frames.get_color_frame().get_data())

    def get_frame_depth(self):
        frames = self.pipeline.wait_for_frames()
        return np.asanyarray(frames.get_depth_frame().get_data())

    def depth_to_gray(self, depth16):
        # Mask invalid depth (zeros)
        valid = depth16 > 0
        vmin, vmax = np.percentile(depth16[valid], (2, 98))   # robust window
        depth_clip = np.clip(depth16, vmin, vmax)

        # Normalize to 0‑255
        depth_norm = cv2.normalize(depth_clip, None, 0, 255, cv2.NORM_MINMAX)
        depth8 = depth_norm.astype(np.uint8)
        # depth8 = cv2.bitwise_not(depth8)
        return depth8

    # -----------------------------------------------------------------------
    # ArUco detection (single marker) -- primary object pose path
    # -----------------------------------------------------------------------
    def detect_single_marker(self, img, desired_id=None):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self._aruco_detector is not None:
            corners, ids, _ = self._aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, self.aruco_dict, parameters=self.aruco_params)
        dbg = img.copy()
        if ids is None or len(ids) == 0:
            return None, None, dbg

        cv2.aruco.drawDetectedMarkers(dbg, corners, ids)

        if desired_id is not None:
            idxs = np.where(ids.ravel() == desired_id)[0]
            if len(idxs) == 0:
                return None, None, dbg
            idx = int(idxs[0])
        else:
            idx = 0

        marker_corners = np.array(corners[idx], dtype=np.float32).reshape(-1, 2)

        L = self.marker_length
        objp = np.array([[-L/2,  L/2, 0],
                         [ L/2,  L/2, 0],
                         [ L/2, -L/2, 0],
                         [-L/2, -L/2, 0]], dtype=np.float32)
        ok, rvec, tvec = cv2.solvePnP(objp, marker_corners, self.K, self.D)
        if not ok:
            return None, None, dbg

        return self._pose_to_robot(rvec, tvec, dbg)

    # -----------------------------------------------------------
    # NEW: Model-based pose from FoundationPose
    # -----------------------------------------------------------
    def detect_object_pose(self, rgb, depth16, bbox=None):
        """
        Returns:
            center_px  – 2-tuple int
            [x_mm, y_mm, z_mm, yaw_deg] in robot frame
            dbg        – BGR image with axes
        """
        R_obj_cam, t_obj_cam = self.fp.estimate(rgb, depth16, bbox)

        # draw axes for visualisation
        dbg = rgb.copy()
        cv2.drawFrameAxes(dbg, self.K, self.D,
                          cv2.Rodrigues(R_obj_cam)[0], t_obj_cam.reshape(3,1),
                          0.02)

        p_obj_robot_m = self._cam_to_robot(t_obj_cam)
        x_mm, y_mm, z_mm = (p_obj_robot_m * 1e3).tolist()

        # mimic your ArUco yaw computation
        L = 0.04  # virtual “marker” size (m); any small number works
        p2_cam = t_obj_cam + R_obj_cam[:, 0] * L            # x-axis tip
        v = self._cam_to_robot(p2_cam) - p_obj_robot_m
        yaw_deg = float(np.degrees(np.arctan2(v[1], v[0])))

        cen_px, _ = cv2.projectPoints(np.zeros((1,3), np.float32),
                                      cv2.Rodrigues(R_obj_cam)[0],
                                      t_obj_cam.reshape(3,1),
                                      self.K, self.D)
        center_px = tuple(cen_px.reshape(2).astype(int))

        return center_px, [x_mm, y_mm, z_mm, yaw_deg], dbg


    # def detect_charuco(self, img):
    #     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #     if hasattr(cv2.aruco, "CharucoDetector"):
    #         ch_params = cv2.aruco.CharucoParameters()
    #         ch_params.tryRefineMarkers = True
    #         ch_params.cameraMatrix = self.K
    #         ch_params.distCoeffs   = self.D
    #         ch_detector = cv2.aruco.CharucoDetector(self.charuco_board,
    #                                                 ch_params,
    #                                                 self.aruco_params)
    #         charuco_corners, charuco_ids, marker_corners, marker_ids = ch_detector.detectBoard(gray)
    #     else:
    #         marker_corners, marker_ids, rejected = cv2.aruco.detectMarkers(
    #             gray, self.aruco_dict, parameters=self.aruco_params)
    #         if marker_ids is None or len(marker_ids) == 0:
    #             return None, None, img
    #         cv2.aruco.refineDetectedMarkers(gray, self.charuco_board,
    #                                         marker_corners, marker_ids,
    #                                         rejected, self.K, self.D)
    #         _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
    #             marker_corners, marker_ids, gray, self.charuco_board,
    #             self.K, self.D)
    #     dbg = img.copy()
    #     if charuco_ids is None or len(charuco_ids) < 3:
    #         return None, None, dbg
    #     cv2.aruco.drawDetectedCornersCharuco(dbg, charuco_corners, charuco_ids)
    #     obj_pts, img_pts = self.charuco_board.matchImagePoints(
    #         charuco_corners, charuco_ids)
    #     obj = np.asarray(obj_pts, dtype=np.float32).reshape(-1, 3)
    #     imgp= np.asarray(img_pts, dtype=np.float32).reshape(-1, 2)
    #     ok, rvec, tvec = cv2.solvePnP(obj, imgp, self.K, self.D)
    #     if not ok:
    #         return None, None, dbg
    #     return self._pose_to_robot(rvec, tvec, dbg)


    # -----------------------------------------------------------------------
    # Shared pose → robot conversion + debug drawing
    # -----------------------------------------------------------------------
    def _pose_to_robot(self, rvec, tvec, dbg):
        cv2.drawFrameAxes(dbg, self.K, self.D, rvec, tvec, 0.02)

        # project 3d points back to 2d
        cen_px, _ = cv2.projectPoints(np.zeros((1,3), np.float32),
                                      rvec, tvec, self.K, self.D)
        center_px = tuple(cen_px.reshape(2).astype(int))

        # get the x, y, z coordiantes in robot frame
        t_obj_cam = tvec.reshape(3)
        p_obj_robot_m = self._cam_to_robot(t_obj_cam)
        x_mm, y_mm, z_mm = (p_obj_robot_m * 1000.0).tolist()

        # get the yaw in robot frame
        R_obj_cam, _ = cv2.Rodrigues(rvec)
        L = self.marker_length
        # get second marker corner point
        p2_cam = t_obj_cam + R_obj_cam[:,0] * L
        # get a 2d vector v in the positive x direction from origin
        v = self._cam_to_robot(p2_cam) - p_obj_robot_m
        yaw = float(np.degrees(np.arctan2(v[1], v[0])))

        return center_px, [x_mm, y_mm, z_mm, yaw], dbg


    # -----------------------------------------------------------------------
    # Camera→board→robot transforms
    # -----------------------------------------------------------------------
    def _board_to_robot(self, p_board: np.ndarray) -> np.ndarray:
        tx, ty, tz = self.offset
        x =  p_board[0] + tx
        y = -p_board[1] + ty
        z = -p_board[2] + tz
        return np.array([x, y, z], dtype=np.float64)

    def _cam_to_robot(self, p_cam: np.ndarray) -> np.ndarray:
        p_board = self.R_cam_board @ (p_cam - self.t_board_cam)
        return self._board_to_robot(p_board)

    # def backproject(self, u: int, v: int):
    #     m = np.linalg.inv(self.K) @ np.array([u, v, 1.], dtype=np.float64)
    #     s = (self.Rt @ self.t)[2] / (self.Rt @ m)[2]
    #     Xc = s * m
    #     Xb_raw = self.Rt @ (Xc - self.t)
    #     x =  Xb_raw[0] + self.offset[0]
    #     y = -Xb_raw[1] + self.offset[1]
    #     z =  Xb_raw[2] + self.offset[2]
    #     return x*1000, y*1000, z*1000


    def shutdown(self):
        self.pipeline.stop()
