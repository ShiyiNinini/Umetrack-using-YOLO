import numpy as np
from meta_gesture.team_rules.recognizers.finger_geometry import FINGER_CHAINS
S = np.sqrt(0.5)

SHAPES = {
    "extended": [(0, 1, 0), (0, 1, 0), (0, 1, 0)],    # 180 deg at PIP and DIP
    "half": [(0, 1, 0), (0, S, -S), (0, 0, -1)],      # 135 deg at PIP and DIP
    "curled": [(0, 1, 0), (0, 0, -1), (0, -1, 0)],    # 90 deg at PIP and DIP
    # 142.5 deg at PIP and DIP -> curl ~0.21, inside the ambiguous gap (0.18-0.25)
    "slight": [(0, 1, 0), (0, np.cos(np.radians(37.5)), -np.sin(np.radians(37.5))),
               (0, np.cos(np.radians(75)), -np.sin(np.radians(75)))],
}

BONE_LENGTHS = (25, 20, 20)

THUMBS = {
    "extended": [(40, 20, 0), (40, 55, 0), (40, 90, 0)],  # straight, pointing away
    "tucked": [(35, 15, 0), (35, 30, 0), (35, 45, 0)],    # straight but beside the palm
    "bent": [(40, 20, 0), (40, 50, 0), (10, 50, 0)],      # 90 deg, tip over the palm
}

def synthetic_hand(index="extended", middle="extended", ring="extended", pinky="extended",
                   thumb="extended"):
    """21x3 hand in UmeTrack order (mm). Wrist at origin, fingers point +y.
    Palm width (index knuckle to pinky knuckle) is 60 mm; palm centre is (0, 40, 0)."""
    points = np.zeros((21, 3))
    shapes = {"index": index, "middle": middle, "ring": ring, "pinky": pinky}
    for x, (name, (mcp, pip, dip, tip)) in zip((30, 10, -10, -30), FINGER_CHAINS.items()):
        points[mcp] = (x, 60, 0)
        for joint, direction, length, prev in zip(
                (pip, dip, tip), SHAPES[shapes[name]], BONE_LENGTHS, (mcp, pip, dip)):
            points[joint] = points[prev] + np.array(direction) * length
    points[6], points[7], points[0] = THUMBS[thumb]
    points[20] = (0, 40, 0)                                                  # palm centre
    return points

def thumb_points(up=True, opened=False):
    p = np.zeros((21, 3))
    for x, (a, b, c, tip) in zip((30, 10, -10, -30), FINGER_CHAINS.values()):
        p[a] = (x, 60, 0)
        p[b] = p[a] + (0, 25, 0)
        p[c] = p[b] + ((0, 20, 0) if opened else (0, 0, -20))
        p[tip] = p[c] + ((0, 20, 0) if opened else (0, -20, 0))
    p[6], p[7], p[0], p[20] = (70, 20, 0), (70, 55, 0), (70, 90, 0), (0, 40, 0)
    if up:
        p = p @ np.diag([-1, -1, 1])
    return p + (0, 0, 500)
