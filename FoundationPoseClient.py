import base64
import json

import cv2
import numpy as np
import requests


class FoundationPoseClient:
    def __init__(self, host="127.0.0.1", port=8088):
        self.infer_url = f"http://{host}:{port}/infer"
        self.ref_url   = f"http://{host}:{port}/set_reference"

    def set_reference(self, rgb, depth16, bbox, K):
        bbox = [int(v)   for v in bbox]
        K    = [float(v) for v in K]
        assert depth16.dtype == np.uint16, "depth16 must be uint16 PNG data"
        assert len(K) == 9, "K must have 9 floats (row-major 3×3)"
        assert len(bbox) == 4 and bbox[2] > bbox[0] and bbox[3] > bbox[1], \
            f"bbox malformed: {bbox}"
        print("passed assertion")
        payload = {
            "rgb"  : self.encode_png(rgb,  [cv2.IMWRITE_PNG_COMPRESSION, 3]),
            "depth": self.encode_png(depth16,[cv2.IMWRITE_PNG_COMPRESSION, 3]),
            "bbox" : bbox,
            "K"    : K
        }
        
        r = requests.post(self.ref_url, json=payload, timeout=5)
        if r.status_code != 200:
            print("SERVER said:", r.status_code, r.text)
        try:
            r.raise_for_status()
        except requests.HTTPError:
            return False      # caller decides what to do
        return True

    def encode_png(self, arr, flags):
        ok, buf = cv2.imencode(".png", arr, flags)
        return base64.b64encode(buf).decode() if ok else None

    def estimate(self, rgb, depth=None, bbox=None):
        if bbox is not None:
            bbox = [int(v) for v in bbox]
        payload = {
            "rgb"  : self.encode_png(rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3]),
            "depth": self.encode_png(depth, [cv2.IMWRITE_PNG_COMPRESSION, 3]) if depth is not None else None,
            "bbox" : bbox,
        }
        j = requests.post(self.infer_url, json=payload, timeout=0.3)  # ← fix
        if j.status_code != 200:                                      # optional
            print("SERVER said:", j.status_code, j.text)              # optional
        j.raise_for_status()
        R = np.array(j.json()["R"], dtype=np.float32)
        t = np.array(j.json()["t"], dtype=np.float32)
        return R, t
