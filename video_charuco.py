import cv2
import numpy as np
import pyrealsense2 as rs


def find_pink_center(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([160, 100, 100])
    upper = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    # mask = cv2.erode(mask, None, iterations=2)
    # mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Draw contour and center
            cv2.drawContours(mask, [largest_contour], -1, (0, 255, 0), 2)
            cv2.circle(mask, (cx, cy), 5, (255, 0, 0), -1)
            print(f"Center of pink box: ({cx}, {cy})")
            return (cx, cy), mask
        else:
            return None, mask
    else:
        return None, mask



def main():
    # Initialize RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            
            frame = np.asanyarray(color_frame.get_data())

            center, mask = find_pink_center(frame)
            if center:
                cv2.circle(frame, center, 7, (255, 255, 255), -1)
                cv2.putText(frame, f"Center: {center}", (center[0] - 40, center[1] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("RealSense Color", frame)
            # cv2.imshow("Pink Mask", mask)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
