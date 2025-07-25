import base64
import json

import cv2
import numpy as np
import requests


class FoundationPoseClient:
    def __init__(self, url="http://127.0.0.1:8088/infer"):
        self.url = url

    def encode_png(self, arr, flags):
        ok, buf = cv2.imencode(".png", arr, flags)
        return base64.b64encode(buf).decode() if ok else None

    def estimate(self, rgb, depth=None, bbox=None):
        payload = {
            "rgb"  : self.encode_png(rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3]),
            "depth": self.encode_png(depth, [cv2.IMWRITE_PNG_COMPRESSION, 3]) if depth is not None else None,
            "bbox" : bbox,
        }
        j = requests.post(self.url, json=payload, timeout=0.3)  # <-- keep RT budget low
        j.raise_for_status()
        R = np.array(j.json()["R"], dtype=np.float32)
        t = np.array(j.json()["t"], dtype=np.float32)
        return R, t        # camera frame
