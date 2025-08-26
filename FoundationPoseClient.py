import base64
import json

import cv2
import numpy as np
import requests


class FoundationPoseClient:
    def __init__(self, host="127.0.0.1", port=2100):
        self.base_url = f"http://{host}:{port}"
        self.infer_url = f"{self.base_url}/infer"
        self.ref_url = f"{self.base_url}/set_reference"
        self.health_url = f"{self.base_url}/health"
        self.info_url = f"{self.base_url}/info"

    def set_reference_cad(self, K, model_path="cuboid.obj"):
        """
        Set reference using a CAD model file.
        
        Args:
            K: 3x3 camera intrinsic matrix
            model_path: Path to the CAD model file (e.g., .obj, .ply)
        """
        K_list = K.flatten().tolist() if isinstance(K, np.ndarray) else list(K)
        
        payload = {
            "model_path": model_path,
            "K": K_list
        }

        try:
            r = requests.post(self.ref_url, json=payload, timeout=30)
            if r.status_code != 200:
                print(f"SERVER ERROR {r.status_code}: {r.text}")
                return False
            
            result = r.json()
            print(f"Reference set successfully: {result}")
            return True
            
        except requests.exceptions.RequestException as e:
            print(f"Request failed: {e}")
            return False

    def encode_png(self, arr, compression=3):
        """Encode numpy array as PNG and convert to base64."""
        flags = [cv2.IMWRITE_PNG_COMPRESSION, compression]
        ok, buf = cv2.imencode(".png", arr, flags)
        if not ok:
            raise ValueError("Failed to encode image as PNG")
        return base64.b64encode(buf).decode()

    def estimate_pose(self, rgb, depth=None, bbox=None):
        """
        Estimate pose of the object in the given image.
        
        Args:
            rgb: RGB image as numpy array (HxWx3)
            depth: Optional depth image as uint16 numpy array (HxW) in millimeters
            bbox: Optional bounding box [x0, y0, x1, y1]
        
        Returns:
            R: 3x3 rotation matrix
            t: 3x1 translation vector
        """
        payload = {
            "rgb": self.encode_png(rgb),
        }
        
        if depth is not None:
            if depth.dtype != np.uint16:
                print("Warning: Converting depth to uint16")
                depth = depth.astype(np.uint16)
            payload["depth"] = self.encode_png(depth)
        
        if bbox is not None:
            payload["bbox"] = [int(v) for v in bbox]

        try:
            response = requests.post(self.infer_url, json=payload, timeout=10.0)
            if response.status_code != 200:
                print(f"SERVER ERROR {response.status_code}: {response.text}")
                return None, None
            
            result = response.json()
            R = np.array(result["R"], dtype=np.float32)
            t = np.array(result["t"], dtype=np.float32)
            return R, t
            
        except requests.exceptions.RequestException as e:
            print(f"Inference request failed: {e}")
            return None, None

    def check_health(self):
        """Check if the service is healthy."""
        try:
            r = requests.get(self.health_url, timeout=2.0)
            return r.status_code == 200 and r.json().get("status") == "healthy"
        except:
            return False

    def get_info(self):
        """Get information about the loaded model."""
        try:
            r = requests.get(self.info_url, timeout=2.0)
            if r.status_code == 200:
                return r.json()
        except:
            pass
        return None


# Example usage
if __name__ == "__main__":
    # Initialize client
    client = FoundationPoseClient()
    
    # Check health
    if client.check_health():
        print("Service is healthy")
    else:
        print("Service is not responding")
        exit(1)
    
    # Camera intrinsics (example)
    K = np.array([
        [922.2, 0, 641.5],
        [0, 923.1, 351.7],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # Set reference with CAD model
    success = client.set_reference_cad(K, model_path="cuboid.obj")
    if not success:
        print("Failed to set reference")
        exit(1)
    
    # Get model info
    info = client.get_info()
    if info:
        print(f"Model info: {info}")
    
    # Load a test image (you would replace this with actual image)
    # rgb = cv2.imread("test_image.jpg")
    # R, t = client.estimate_pose(rgb)
    # if R is not None:
    #     print(f"Rotation:\n{R}")
    #     print(f"Translation: {t}")