"""Position target check for UR CB3 jog commands (not safety-rated).

J1-J5: published maximum selectable joint-position range of -363..+363 deg.
J6/Wrist 3: controller can allow unrestricted rotation. The UR controller
remains authoritative for installation-specific restrictions and safety stops.

No separate 'verified' switch, fabricated jog-step cap or added 3-degree margin.
If a *narrower* position envelope is known, set it in joint_limits.yaml.
"""
from pathlib import Path
import math
import yaml

JOINT_KEYS = tuple(f'J{i}' for i in range(1, 7))
FACTORY_MIN, FACTORY_MAX = -363.0, 363.0


def check_joint_target(path, actual_q_rad, joint_index, target_rad):
    if len(actual_q_rad) != 6 or not 0 <= joint_index < 6:
        raise RuntimeError('Thiếu dữ liệu sáu khớp')
    if not all(math.isfinite(float(q)) for q in actual_q_rad) or not math.isfinite(target_rad):
        raise RuntimeError('Giá trị góc không hợp lệ')

    key = JOINT_KEYS[joint_index]
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(f'Không tìm thấy file giới hạn: {p}')
    with p.open(encoding='utf-8') as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict) or data.get('controller') != 'CB3':
        raise RuntimeError('joint_limits.yaml phải khai báo controller: CB3')
    joints = data.get('joints')
    if not isinstance(joints, dict) or not isinstance(joints.get(key), dict):
        raise RuntimeError(f'Chưa khai báo giới hạn {key}')
    entry = joints[key]
    current_deg = math.degrees(actual_q_rad[joint_index])
    target_deg = math.degrees(target_rad)

    if key == 'J6' and entry.get('unrestricted') is True:
        # No artificial software position cap for unrestricted Wrist 3.
        # Controller's active safety limits remain in force.
        return f'{key}: {current_deg:+.3f}° -> {target_deg:+.3f}° (controller giới hạn cuối cùng)'

    try:
        low, high = float(entry['min_deg']), float(entry['max_deg'])
    except (ValueError, TypeError, KeyError) as exc:
        raise RuntimeError(f'{key}: thiếu min_deg/max_deg') from exc
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise RuntimeError(f'{key}: giới hạn không hợp lệ')
    if joint_index < 5 and (low < FACTORY_MIN or high > FACTORY_MAX):
        raise RuntimeError(f'{key}: cấu hình vượt phạm vi CB3 {FACTORY_MIN}..{FACTORY_MAX}°')
    if not (low <= target_deg <= high):
        raise RuntimeError(f'{key}: góc đích {target_deg:+.3f}° ngoài [{low:+.3f}, {high:+.3f}]°; KHÔNG gửi lệnh')
    return f'{key}: {current_deg:+.3f}° -> {target_deg:+.3f}°; [{low:+.3f}, {high:+.3f}]°'
