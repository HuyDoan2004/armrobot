from pathlib import Path
import math
import yaml

PATH = Path(__file__).resolve().parent / "config/motion_speed.yaml"

def motion_speed(mode):
    data = yaml.safe_load(PATH.read_text())
    cfg = data[mode]

    v = float(cfg["velocity_scaling"])
    a = float(cfg["acceleration_scaling"])

    if not math.isfinite(v) or not 0.01 <= v <= 0.60:
        raise ValueError("velocity_scaling must be 0.01..0.60")

    if not math.isfinite(a) or not 0.01 <= a <= 0.50:
        raise ValueError("acceleration_scaling must be 0.01..0.50")

    return v, a
