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
        self.align = rs.align(rs.stream.color)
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
        try:
            self.fp_client = FoundationPoseClient()
        except Exception as e:
            print(f"[FP]        FoundationPose not available: {e}")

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

        # Debug mode flag
        self.debug = False
        
        # Workspace detection HSV ranges (default blue workspace)
        # Adjust these values based on your workspace color
        self.workspace_hsv_lower = np.array([150, 100, 100])  # Lower HSV bound
        self.workspace_hsv_upper = np.array([180, 255, 255])  # Upper HSV bound
        
        # Depth-Anything V2 integration
        try:
            self.depth_model = DepthController()
            print("[DEPTH]    Depth-Anything V2 initialized")
        except Exception as e:
            print(f"[DEPTH]    Failed to initialize Depth-Anything V2: {e}")
            self.depth_model = None
        
        print("[CAMERA]    CameraController fully initialized")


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
                raise RuntimeError("[CALIB]      Board calibration aborted")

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

    def get_aligned_frames(self):
        frames  = self.pipeline.wait_for_frames()
        aframes = self.align.process(frames)
        color   = np.asanyarray(aframes.get_color_frame().get_data())
        depth16 = np.asanyarray(aframes.get_depth_frame().get_data())
        return color, depth16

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


    def detect_dual_markers(self, img, id_a=0, id_b=1):
        """
        Improved dual ArUco detection for side-by-side markers.
        
        Features:
        - Two markers placed side by side
        - Combined rectangular bounding box
        - Longer side of rectangle = orientation direction
        - Center of rectangle = pickup point
        
        Args:
            img: BGR image
            id_a: First marker ID (default 0)
            id_b: Second marker ID (default 1)
            
        Returns:
            center_px: Center of combined rectangular bounding box (tuple)
            pose_data: [x_mm, y_mm, z_mm, yaw_deg] in robot frame
            dbg: Debug image with visualization
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect all markers
        if self._aruco_detector is not None:
            corners, ids, _ = self._aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, self.aruco_dict, parameters=self.aruco_params)
        
        dbg = img.copy()
        
        if ids is None or len(ids) < 2:
            cv2.putText(dbg, f"Need both markers {id_a} & {id_b}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return None, None, dbg
        
        # Find both markers
        ids_flat = ids.ravel()
        idx_a = np.where(ids_flat == id_a)[0]
        idx_b = np.where(ids_flat == id_b)[0]
        
        if len(idx_a) == 0 or len(idx_b) == 0:
            cv2.aruco.drawDetectedMarkers(dbg, corners, ids)
            missing = []
            if len(idx_a) == 0:
                missing.append(str(id_a))
            if len(idx_b) == 0:
                missing.append(str(id_b))
            cv2.putText(dbg, f"Missing marker(s): {', '.join(missing)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return None, None, dbg
        
        # Get marker corners
        corners_a = np.array(corners[idx_a[0]], dtype=np.float32).reshape(-1, 2)
        corners_b = np.array(corners[idx_b[0]], dtype=np.float32).reshape(-1, 2)
        
        # Draw detected markers
        cv2.aruco.drawDetectedMarkers(dbg, corners, ids)
        
        # Calculate individual marker centers
        center_a = np.mean(corners_a, axis=0)
        center_b = np.mean(corners_b, axis=0)
        
        # Create combined bounding box from all corner points
        all_corners = np.vstack([corners_a, corners_b])
        
        # Get bounding rectangle
        x_min, y_min = np.min(all_corners, axis=0)
        x_max, y_max = np.max(all_corners, axis=0)
        
        # Rectangle dimensions
        rect_width = x_max - x_min
        rect_height = y_max - y_min
        
        # Center of combined rectangle (THIS IS THE PICKUP POINT)
        rect_center_x = (x_min + x_max) / 2
        rect_center_y = (y_min + y_max) / 2
        center_px = (int(rect_center_x), int(rect_center_y))
        
        # Determine orientation based on longer side
        if rect_width > rect_height:
            # Horizontal orientation - use horizontal vector
            if center_a[0] < center_b[0]:  # A is left, B is right
                orientation_vector = center_b - center_a
                orientation_start = center_a
                orientation_end = center_b
            else:  # B is left, A is right
                orientation_vector = center_a - center_b
                orientation_start = center_b
                orientation_end = center_a
        else:
            # Vertical orientation - use vertical vector
            if center_a[1] < center_b[1]:  # A is top, B is bottom
                orientation_vector = center_b - center_a
                orientation_start = center_a
                orientation_end = center_b
            else:  # B is top, A is bottom
                orientation_vector = center_a - center_b
                orientation_start = center_b
                orientation_end = center_a
        
        # Calculate yaw angle from orientation vector
        yaw_rad = np.arctan2(orientation_vector[1], orientation_vector[0])
        yaw_deg = np.degrees(yaw_rad)
        
        # Draw visualization
        # 1. Combined bounding rectangle (GREEN)
        cv2.rectangle(dbg, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 3)
        
        # 2. Center point (GREEN CIRCLE)
        cv2.circle(dbg, center_px, 8, (0, 255, 0), -1)
        cv2.putText(dbg, "PICKUP", (center_px[0] + 10, center_px[1]), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 3. Orientation arrow (BLUE ARROW along longer side)
        arrow_start = (int(orientation_start[0]), int(orientation_start[1]))
        arrow_end = (int(orientation_end[0]), int(orientation_end[1]))
        cv2.arrowedLine(dbg, arrow_start, arrow_end, (255, 0, 0), 4, tipLength=0.3)
        
        # 4. Individual marker centers (YELLOW CIRCLES)
        cv2.circle(dbg, (int(center_a[0]), int(center_a[1])), 5, (0, 255, 255), -1)
        cv2.circle(dbg, (int(center_b[0]), int(center_b[1])), 5, (0, 255, 255), -1)
        cv2.putText(dbg, f"A({id_a})", (int(center_a[0]) - 20, int(center_a[1]) - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.putText(dbg, f"B({id_b})", (int(center_b[0]) - 20, int(center_b[1]) - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # 5. Rectangle dimensions and orientation info
        cv2.putText(dbg, f"Rect: {rect_width:.0f}x{rect_height:.0f}px", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(dbg, f"Orientation: {yaw_deg:.1f}°", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(dbg, f"Longer side: {'Width' if rect_width > rect_height else 'Height'}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Convert to 3D coordinates using the center point
        try:
            # Use the center of the combined rectangle for 3D pose estimation
            # Estimate depth using average of both markers
            L = self.marker_length
            objp_a = np.array([[-L/2, L/2, 0], [L/2, L/2, 0], [L/2, -L/2, 0], [-L/2, -L/2, 0]], dtype=np.float32)
            objp_b = objp_a.copy()
            
            ok_a, rvec_a, tvec_a = cv2.solvePnP(objp_a, corners_a, self.K, self.D)
            ok_b, rvec_b, tvec_b = cv2.solvePnP(objp_b, corners_b, self.K, self.D)
            
            if ok_a and ok_b:
                # Average the 3D positions
                pos_a_cam = tvec_a.reshape(3)
                pos_b_cam = tvec_b.reshape(3)
                avg_pos_cam = (pos_a_cam + pos_b_cam) / 2
                
                # Convert to robot coordinates
                pos_robot_m = self._cam_to_robot(avg_pos_cam)
                x_mm, y_mm, z_mm = (pos_robot_m * 1000.0).tolist()
                
                # Use the calculated yaw from the rectangle orientation
                coordinate = [x_mm, y_mm, z_mm, yaw_deg]
                
                # Draw 3D coordinate info
                cv2.putText(dbg, f"3D: ({x_mm:.0f}, {y_mm:.0f}, {z_mm:.0f})", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                # Fallback to 2D estimation
                x_mm = (rect_center_x - self.K[0, 2]) * 0.5  # Rough conversion
                y_mm = (rect_center_y - self.K[1, 2]) * 0.5
                z_mm = 100.0  # Default height
                coordinate = [x_mm, y_mm, z_mm, yaw_deg]
                
                cv2.putText(dbg, "Using 2D estimation", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        except Exception as e:
            # Emergency fallback
            coordinate = [0.0, 0.0, 100.0, yaw_deg]
            cv2.putText(dbg, f"Estimation error: {str(e)[:30]}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        return center_px, coordinate, dbg



    def _get_depth_at_pixel(self, img, pixel_coords):
        """
        Get metric depth at specific pixel using Depth-Anything V2.
        
        Args:
            img: BGR image
            pixel_coords: (u, v) pixel coordinates
            
        Returns:
            depth_mm: Depth in millimeters or None if failed
        """
        try:
            # Get depth map from DA-V2
            depth_map = self.depth_model.estimate_depth(img)  # Returns meters
            
            u, v = pixel_coords
            h, w = depth_map.shape
            
            # Bounds checking
            if not (0 <= u < w and 0 <= v < h):
                return None
            
            # Sample depth at pixel (convert to mm)
            depth_m = depth_map[v, u]  # Note: v=row, u=col
            depth_mm = depth_m * 1000.0
            
            # Sanity check (reject unrealistic depths)
            if depth_mm < 10 or depth_mm > 2000:  # 1cm to 2m range
                return None
                
            return float(depth_mm)
            
        except Exception as e:
            print(f"[DEPTH-ERROR] Failed to get depth at pixel {pixel_coords}: {e}")
            return None


    def tune_workspace_hsv(self, img, window_name="HSV Tuner"):
        """
        Interactive HSV tuning tool for workspace detection.
        Press 'q' to quit, 's' to save current values.
        
        TODO: Call this method during setup to tune HSV ranges
        """
        def nothing(x):
            pass
        
        cv2.namedWindow(window_name)
        cv2.createTrackbar('H Min', window_name, 100, 179, nothing)
        cv2.createTrackbar('S Min', window_name, 50, 255, nothing)
        cv2.createTrackbar('V Min', window_name, 50, 255, nothing)
        cv2.createTrackbar('H Max', window_name, 130, 179, nothing)
        cv2.createTrackbar('S Max', window_name, 255, 255, nothing)
        cv2.createTrackbar('V Max', window_name, 255, 255, nothing)
        
        print("[HSV-TUNE]   Use trackbars to adjust HSV ranges. Press 's' to save, 'q' to quit.")
        
        while True:
            # Get trackbar values
            h_min = cv2.getTrackbarPos('H Min', window_name)
            s_min = cv2.getTrackbarPos('S Min', window_name)
            v_min = cv2.getTrackbarPos('V Min', window_name)
            h_max = cv2.getTrackbarPos('H Max', window_name)
            s_max = cv2.getTrackbarPos('S Max', window_name)
            v_max = cv2.getTrackbarPos('V Max', window_name)
            
            # Apply mask
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lower = np.array([h_min, s_min, v_min])
            upper = np.array([h_max, s_max, v_max])
            mask = cv2.inRange(hsv, lower, upper)
            
            # Show result
            result = cv2.bitwise_and(img, img, mask=mask)
            combined = np.hstack([img, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), result])
            combined = cv2.resize(combined, (1200, 400))
            cv2.imshow(window_name, combined)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                print(f"[HSV-TUNE]   Saved values:")
                print(f"             lower_bound = np.array([{h_min}, {s_min}, {v_min}])")
                print(f"             upper_bound = np.array([{h_max}, {s_max}, {v_max}])")
        
        cv2.destroyWindow(window_name)

    def _is_point_in_workspace(self, center_px, workspace_contour):
        """
        Check if a pixel point is inside the workspace contour.
        
        Args:
            center_px: Pixel coordinates as (x, y) tuple or list
            workspace_contour: OpenCV contour from workspace detection
            
        Returns:
            bool: True if point is inside workspace
        """
        if workspace_contour is None or len(workspace_contour) == 0:
            if self.debug:
                print("[WORKSPACE] No workspace contour available, allowing all points")
            return True
        
        # Ensure point is in correct format for OpenCV
        if isinstance(center_px, (list, tuple)) and len(center_px) >= 2:
            # Convert to tuple of floats (required by OpenCV)
            point = (float(center_px[0]), float(center_px[1]))
        elif hasattr(center_px, '__len__') and len(center_px) >= 2:
            # Handle numpy arrays or other array-like objects
            point = (float(center_px[0]), float(center_px[1]))
        else:
            print(f"[WORKSPACE] Invalid point format: {center_px} (type: {type(center_px)})")
            return False
        
        try:
            # OpenCV pointPolygonTest requires point as (x, y) tuple of floats
            result = cv2.pointPolygonTest(workspace_contour, point, False)
            
            # result >= 0 means point is inside or on the boundary
            is_inside = result >= 0
            
            if self.debug:
                print(f"[WORKSPACE] Point {point} -> result={result:.2f}, inside={is_inside}")
            
            return is_inside
            
        except Exception as e:
            print(f"[WORKSPACE] Error in pointPolygonTest: {e}")
            print(f"[WORKSPACE] Point: {point} (type: {type(point)})")
            print(f"[WORKSPACE] Contour shape: {workspace_contour.shape if workspace_contour is not None else 'None'}")
            # Debug the contour format
            if workspace_contour is not None:
                print(f"[WORKSPACE] Contour dtype: {workspace_contour.dtype}")
                print(f"[WORKSPACE] Contour first few points: {workspace_contour[:3].flatten()}")
            return False

    def detect_workspace_region(self, frame):
        """
        Detect colored workspace region using HSV thresholding.
        
        Args:
            frame: Input BGR frame
            
        Returns:
            tuple: (mask, largest_contour, debug_frame)
        """
        if frame is None:
            return None, None, frame
        
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Apply HSV mask
        mask = cv2.inRange(hsv, self.workspace_hsv_lower, self.workspace_hsv_upper)
        
        # Morphological operations to clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        largest_contour = None
        if contours:
            # Find largest contour by area
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Filter out very small contours
            min_area = 1000  # Minimum area in pixels
            if cv2.contourArea(largest_contour) < min_area:
                if self.debug:
                    print(f"[WORKSPACE] Contour too small: {cv2.contourArea(largest_contour):.0f} < {min_area}")
                largest_contour = None
        
        # Create debug visualization
        debug_frame = frame.copy()
        
        if largest_contour is not None:
            # Draw workspace boundary
            cv2.drawContours(debug_frame, [largest_contour], -1, (0, 255, 0), 2)
            
            # Add area text
            area = cv2.contourArea(largest_contour)
            cv2.putText(debug_frame, f"Workspace: {area:.0f}px", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if self.debug:
                print(f"[WORKSPACE] Detected workspace area: {area:.0f} pixels")
        else:
            cv2.putText(debug_frame, "No workspace detected", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if self.debug:
                print("[WORKSPACE] No valid workspace contour found")
        
        return mask, largest_contour, debug_frame

    def detect_fused_object(self, frame, marker_id_a=0, marker_id_b=1, 
                        enable_dual_markers=True, enable_depth_anything=True, 
                        enable_workspace_gating=True):
        """
        Fused detection pipeline with improved error handling.
        """
        if frame is None:
            return None, None, frame
        
        # Initialize results
        center_px = None
        coordinate_3d = None
        debug_frame = frame.copy()
        
        # Step 1: Workspace detection (if enabled)
        workspace_contour = None
        if enable_workspace_gating:
            try:
                _, workspace_contour, workspace_debug = self.detect_workspace_region(frame)
                # Overlay workspace on debug frame
                if workspace_contour is not None:
                    cv2.drawContours(debug_frame, [workspace_contour], -1, (0, 255, 0), 2)
            except Exception as e:
                print(f"[WORKSPACE] Error in workspace detection: {e}")
                workspace_contour = None
        
        # Step 2: Marker detection
        try:
            if enable_dual_markers:
                # Try dual marker detection first
                center_px, coordinate_3d, marker_debug = self.detect_dual_markers(
                    frame, marker_id_a, marker_id_b)
                
                if center_px is None:
                    # Fallback to single marker
                    if self.debug:
                        print("[DETECTION] Dual marker failed, trying single marker")
                    center_px, coordinate_3d, marker_debug = self.detect_single_marker(
                        frame, marker_id_a)
            else:
                # Single marker detection only
                center_px, coordinate_3d, marker_debug = self.detect_single_marker(
                    frame, marker_id_a)
            
            # Overlay marker detection on debug frame
            if marker_debug is not None:
                debug_frame = cv2.addWeighted(debug_frame, 0.7, marker_debug, 0.3, 0)
                
        except Exception as e:
            print(f"[DETECTION] Error in marker detection: {e}")
            center_px = None
            coordinate_3d = None
        
        # Step 3: Workspace gating (if enabled and object detected)
        if enable_workspace_gating and center_px is not None:
            try:
                if not self._is_point_in_workspace(center_px, workspace_contour):
                    if self.debug:
                        print(f"[WORKSPACE] Object at {center_px} is outside workspace, rejecting")
                    # Draw rejected point
                    cv2.circle(debug_frame, (int(center_px[0]), int(center_px[1])), 
                            10, (0, 0, 255), 2)
                    cv2.putText(debug_frame, "REJECTED", 
                            (int(center_px[0]) + 15, int(center_px[1])), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    center_px = None
                    coordinate_3d = None
                else:
                    # Draw accepted point
                    cv2.circle(debug_frame, (int(center_px[0]), int(center_px[1])), 
                            10, (0, 255, 0), 2)
                    cv2.putText(debug_frame, "ACCEPTED", 
                            (int(center_px[0]) + 15, int(center_px[1])), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            except Exception as e:
                print(f"[WORKSPACE] Error in workspace gating: {e}")
                # Continue without gating if there's an error
        
        # Step 4: Add status text to debug frame
        status_text = []
        if enable_dual_markers:
            status_text.append("Dual markers: ON")
        if enable_workspace_gating:
            status_text.append("Workspace gating: ON")
        if enable_depth_anything:
            status_text.append("Depth-Anything: ON")
        
        for i, text in enumerate(status_text):
            cv2.putText(debug_frame, text, (10, frame.shape[0] - 60 + i*20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Final result
        if center_px is not None and coordinate_3d is not None:
            cv2.putText(debug_frame, f"Object: ({coordinate_3d[0]:.1f}, {coordinate_3d[1]:.1f}, {coordinate_3d[2]:.1f})", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(debug_frame, "No object detected", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return center_px, coordinate_3d, debug_frame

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
        z = -p_board[2] + tz            # Potentiall need fix, remove z infrom p
        return np.array([x, y, z], dtype=np.float64)

    def _cam_to_robot(self, p_cam: np.ndarray) -> np.ndarray:
        p_board = self.R_cam_board @ (p_cam - self.t_board_cam)
        return self._board_to_robot(p_board)

    def shutdown(self):
        self.pipeline.stop()
