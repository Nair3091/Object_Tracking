import math
from dataclasses import dataclass

REAL_HEIGHT_M = {"cone": 0.70, "barrier": 1.0, "stop_sign": 0.75}  # assumed real heights
GROUND_CLASSES = {"cone", "barrier"}  # base sits on the road; stop-sign boxes end mid-air


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float) -> "Intrinsics":
        f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        return cls(f, f, width / 2, height / 2)


def pinhole_distance(fy: float, real_h_m: float, h_px: float) -> float:
    """d = f_px * H_real / h_px (similar triangles)."""
    return fy * real_h_m / h_px


def ground_distance(fy: float, cy: float, cam_height_m: float, y_bottom: float):
    """d = f_px * h_cam / (y_bottom - c_y). Valid only for objects standing on the ground."""
    dy = y_bottom - cy
    if dy <= 1:
        return None  # box bottom is at or above the horizon: geometry not valid
    return fy * cam_height_m / dy


def estimate_distance(cls_name: str, xyxy, img_h: int, K: Intrinsics, cam_height_m: float = 1.5):
    """Return (distance_m, method). Uses the ground-plane method when a ground object's
    box is cut off at the top of the image (so its height is under-measured)."""
    x1, y1, x2, y2 = xyxy
    h_px = max(y2 - y1, 1.0)
    touches_top = y1 <= 2
    touches_bottom = y2 >= img_h - 2
    if cls_name in GROUND_CLASSES and touches_top and not touches_bottom:
        d = ground_distance(K.fy, K.cy, cam_height_m, y2)
        if d is not None:
            return d, "ground"
    return pinhole_distance(K.fy, REAL_HEIGHT_M[cls_name], h_px), "pinhole"


if __name__ == "__main__":
    # Self-check with your example: f=1000 px, cone 0.70 m, box 140 px -> 5.0 m
    print(pinhole_distance(1000, 0.70, 140))