#!/usr/bin/env python3
"""UR CB3 PolyScope 3.13 operator panel, Jetson. Not a safety-rated controller.

Uses existing ur3e_manual_control.py and ur3e_rtde.py from the SAME folder.
MoveIt HOME requires an external planner and operator confirmation.
No E-stop reset; MoveIt collision checks depend on the planning scene.
"""
import json
import math
import queue
import socket
import struct
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from ur3e_manual_control import (
    ROOT, DEFAULT_CONFIG, JOINT_NAMES, load_config,
    sample_once, dashboard, send_script, ready, save_home,
)
from ur3e_rtde import RTDEClient
from ur_cb3_telemetry import RTDEClient as TelemetryClient
from ur_cb3_speed_slider import set_slider
from ur_cb3_freedrive import FreedriveSession
from ur_cb3_joint_limits import check_joint_target


def read_actual_tcp_pose(ip, timeout=2.5):
    """Read one actual_TCP_pose sample via RTDE v2; never send motion/input commands.

    Coordinates are in the controller's robot base frame, using the controller's
    configured TCP (which may NOT equal grasp_tcp in the URDF).
    """
    def receive_exact(sock, n):
        data = bytearray()
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError('RTDE closed connection while reading TCP')
            data.extend(chunk)
        return bytes(data)

    def send_packet(sock, command, payload=b''):
        sock.sendall(struct.pack('>HB', len(payload) + 3, ord(command)) + payload)

    def recv_packet(sock):
        hdr = receive_exact(sock, 3)
        size, command = struct.unpack('>HB', hdr)
        if size < 3 or size > 65535:
            raise ValueError('Invalid RTDE packet size: ' + str(size))
        return chr(command), receive_exact(sock, size - 3)

    with socket.create_connection((ip, 30004), timeout=timeout) as sock:
        sock.settimeout(timeout)
        send_packet(sock, 'V', struct.pack('>H', 2))
        for _ in range(15):
            command, data = recv_packet(sock)
            if command == 'V':
                if not data or data[0] != 1:
                    raise RuntimeError('Controller refused RTDE protocol v2')
                break
        else:
            raise TimeoutError('RTDE v2 negotiation timed out')

        # For RTDE protocol v2, output setup starts with a double frequency.
        send_packet(sock, 'O', struct.pack('>d', 5.0) + b'actual_TCP_pose')
        for _ in range(15):
            command, data = recv_packet(sock)
            if command == 'O':
                if not data or data[0] == 0 or b'VECTOR6D' not in data[1:]:
                    raise RuntimeError('RTDE actual_TCP_pose is unavailable: ' + repr(data))
                recipe_id = data[0]
                break
        else:
            raise TimeoutError('RTDE output setup timed out')

        send_packet(sock, 'S')  # Starts read-only output streaming.
        for _ in range(15):
            command, data = recv_packet(sock)
            if command == 'S':
                if not data or data[0] != 1:
                    raise RuntimeError('RTDE start rejected')
                break
        else:
            raise TimeoutError('RTDE start response timed out')

        for _ in range(100):
            command, data = recv_packet(sock)
            if command == 'U':
                # Protocol v2 data package: recipe_id:uint8, VECTOR6D:6*float64.
                if len(data) != 49 or data[0] != recipe_id:
                    continue
                pose = struct.unpack('>6d', data[1:])
                if not all(math.isfinite(v) for v in pose):
                    raise ValueError('Non-finite RTDE actual_TCP_pose')
                return pose
        raise TimeoutError('No matching actual_TCP_pose RTDE sample received')


class ControlPanel:
    def __init__(self, root):
        self.root = root
        self.root.title('UR CB3 | Jetson Ethernet Control v9')
        self.root.geometry('1120x820')
        self.root.minsize(960, 600)
        self.cfg = load_config(DEFAULT_CONFIG)
        if str(self.cfg['robot'].get('controller', '')).upper() != 'CB3':
            raise RuntimeError('This GUI requires controller: CB3 in ur3_control.yaml')
        self.ip = str(self.cfg['robot']['ip'])
        self.home_path = ROOT / self.cfg['robot'].get('home_file', 'config/home.json')
        self.joint_limits_path = ROOT / 'config/joint_limits.yaml'
        self.events = queue.Queue()
        self.control_busy = False
        self.motion_busy = False
        self.cancel_motion = threading.Event()
        self.rtde_gate = threading.Lock()
        self.latest = None
        self.latest_at = 0
        self.last_dash = ('?', '?', '?')
        self.last_dash_at = 0.0
        self.dash_poll_busy = False
        self.closed = False
        self.joint = tk.StringVar(value='J1')
        self.step = tk.StringVar(value='0.5')
        self.slider_request = tk.IntVar(value=2)
        self.slider_readback = tk.StringVar(value='Speed Slider controller: --')
        self.telemetry = [tk.StringVar(value='--') for _ in range(6)]
        self.power_status = tk.StringVar(value='Robot current: -- A | Voltage: -- V')
        self.telemetry_warn = tk.StringVar(value='Chưa có dữ liệu dòng/nhiệt độ: không có ngưỡng dòng tối đa xác nhận từ UR.')
        self.telemetry_latest = None
        self.telemetry_at = 0.0
        self.telemetry_busy = False
        self.status = tk.StringVar(value='Chưa kết nối')
        self.speed = tk.StringVar(value='Slider: --  | Scaling: --')
        self.state = tk.StringVar(value='Robot: --  | Safety: --  | Program: --')
        self.values = [tk.StringVar(value='--') for _ in range(6)]
        self.tcp_values = [tk.StringVar(value='--') for _ in range(6)]
        self.tcp_status = tk.StringVar(value='TCP RTDE: chưa có dữ liệu')
        self.tcp_busy = False
        self.tcp_at = 0.0
        self.tcp_next_poll = 0.0
        self.message = tk.StringVar(value='Mặc định chỉ đọc. Không tự mở phanh.')
        self.gripper_state = tk.StringVar(value='Gripper: chưa gửi lệnh (không có xác nhận từ feedback)')
        self.fd_approved = False
        self.fd_pressed = False
        self.fd_confirm_active = False
        self.fd_session = FreedriveSession(self.ip, bind_ip='192.168.50.2', port=50010)
        self.fd_text = tk.StringVar(value='FREEDRIVE: chưa được xác nhận')
        self._build()
        self.root.after(100, self._drain)
        self.root.after(400, self._refresh)
        self.root.protocol('WM_DELETE_WINDOW', self._close)

    def _build(self):
        wrapper = ttk.Frame(self.root)
        wrapper.pack(fill='both', expand=True)
        canvas = tk.Canvas(wrapper, highlightthickness=0)
        scrollbar = ttk.Scrollbar(wrapper, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        outer = ttk.Frame(canvas, padding=14)
        window_id = canvas.create_window((0, 0), window=outer, anchor='nw')
        outer.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(window_id, width=e.width))
        canvas.bind('<MouseWheel>', lambda e: canvas.yview_scroll(-int(e.delta/120), 'units'))
        ttk.Label(outer, text='UR CB3 — ĐIỀU KHIỂN QUA ETHERNET', font=('DejaVu Sans', 16, 'bold')).pack(anchor='w')
        ttk.Label(outer, text=f'Jetson → {self.ip} | Dashboard 29999 · URScript 30002 · RTDE 30004', foreground='#555').pack(anchor='w', pady=(3, 12))
        box = ttk.LabelFrame(outer, text='01 · Trạng thái controller', padding=12)
        box.pack(fill='x', pady=4)
        ttk.Label(box, textvariable=self.status, font=('DejaVu Sans', 11, 'bold')).pack(anchor='w')
        ttk.Label(box, textvariable=self.state).pack(anchor='w', pady=3)
        ttk.Label(box, textvariable=self.speed).pack(anchor='w')

        actions = ttk.Frame(outer)
        actions.pack(fill='x', pady=10)
        self.power_on = ttk.Button(actions, text='1 · POWER ON', command=self._power_on_dialog)
        self.power_on.pack(side='left', padx=(0, 8))
        self.brake_release = ttk.Button(actions, text='2 · BRAKE RELEASE', command=self._brake_dialog)
        self.brake_release.pack(side='left', padx=(0, 8))
        self.stop = ttk.Button(actions, text='STOP PROGRAM', command=self._stop)
        self.stop.pack(side='left', padx=(0, 8))
        self.lock = ttk.Button(actions, text='3 · POWER OFF (KHÓA)', command=self._lock_dialog)
        self.lock.pack(side='left')
        ttk.Label(outer, text='STOP Dashboard không phải E-STOP; vẫn cần E-stop vật lý trong tầm với.', foreground='#9a3d00').pack(anchor='w')

        quick = ttk.LabelFrame(outer, text='THAO TÁC NHANH · HOME / GRIPPER', padding=10)
        quick.pack(fill='x', pady=(8, 6))
        quick_cols = ttk.Frame(quick)
        quick_cols.pack(fill='x')

        home_area = ttk.Frame(quick_cols)
        home_area.grid(row=0, column=0, sticky='nw', padx=(0, 25))
        ttk.Label(home_area, text='HOME · Điều khiển bằng MoveIt',
                  font=('DejaVu Sans', 10, 'bold')).pack(anchor='w', pady=(0, 5))
        home_buttons = ttk.Frame(home_area)
        home_buttons.pack(anchor='w')
        self.plan_home_button = ttk.Button(home_buttons, text='VỀ HOME (MOVEIT)',
                                          command=self._plan_home_gui)
        self.plan_home_button.pack(side='left', padx=(0, 8))
        ttk.Button(home_buttons, text='XEM HOME', command=self._show_home).pack(side='left')
        self.save = ttk.Button(home_area, text='LƯU VỊ TRÍ HIỆN TẠI LÀM HOME',
                               command=self._save_home)
        self.save.pack(anchor='w', pady=(7, 0))

        grip_area = ttk.Frame(quick_cols)
        grip_area.grid(row=0, column=1, sticky='nw')
        ttk.Label(grip_area, text='ST-RG20 · Tool I/O TO0/TO1',
                  font=('DejaVu Sans', 10, 'bold')).pack(anchor='w', pady=(0, 5))
        grip_buttons = ttk.Frame(grip_area)
        grip_buttons.pack(anchor='w')
        self.gripper_open = ttk.Button(grip_buttons, text='MỞ GRIPPER',
                                       command=lambda: self._gripper_command('OPEN'))
        self.gripper_open.pack(side='left', padx=(0, 8))
        self.gripper_close = ttk.Button(grip_buttons, text='ĐÓNG GRIPPER',
                                        command=lambda: self._gripper_command('CLOSE'))
        self.gripper_close.pack(side='left')
        ttk.Label(grip_area, textvariable=self.gripper_state, wraplength=450).pack(anchor='w', pady=(7, 0))
        quick_cols.columnconfigure(0, weight=1)
        quick_cols.columnconfigure(1, weight=1)
        ttk.Label(quick, text='HOME: MoveIt lập đường từ RTDE và hỏi xác nhận trước khi ServoJ chạy. '
                  'Gripper: OPEN = TO0 ON / TO1 OFF; CLOSE = TO0 OFF / TO1 ON. '
                  'Chỉ dùng nút gripper khi robot đứng yên và program STOPPED.',
                  foreground='#765000', wraplength=1030).pack(anchor='w', pady=(9, 0))


        box = ttk.LabelFrame(outer, text='02 · SPEED SLIDER CHUNG — J1 đến J6', padding=10)
        box.pack(fill='x', pady=4)
        sr = ttk.Frame(box)
        sr.pack(fill='x')
        ttk.Label(sr, text='Speed Slider yêu cầu:').pack(side='left')
        self.speed_scale = ttk.Scale(sr, from_=2, to=100, orient='horizontal',
                                     variable=self.slider_request, length=350)
        self.speed_scale.pack(side='left', padx=12)
        self.speed_scale.bind('<ButtonRelease-1>', self._slider_release)
        ttk.Label(sr, textvariable=self.slider_request, width=4).pack(side='left')
        ttk.Label(sr, text='%').pack(side='left')
        self.slider_apply = ttk.Button(sr, text='ÁP DỤNG SPEED', command=self._slider_dialog)
        self.slider_apply.pack(side='left', padx=20)  # Also supports click-to-apply
        ttk.Label(box, textvariable=self.slider_readback).pack(anchor='w')
        ttk.Label(box, text='Kéo và thả thanh để áp dụng ngay (hoặc bấm ÁP DỤNG SPEED). 2–100%. '
                  'Speed Slider tác động toàn robot, không đặt từng khớp.',
                  foreground='#9a3d00', wraplength=1030).pack(anchor='w')

        box = ttk.LabelFrame(outer, text='03 · Góc hiện tại từ RTDE (độ, không chuẩn hóa)', padding=12)
        box.pack(fill='x', pady=10)
        grid = ttk.Frame(box)
        grid.pack(fill='x')
        for i, sv in enumerate(self.values):
            cell = ttk.Frame(grid)
            cell.grid(row=i // 3, column=i % 3, padx=15, pady=6, sticky='w')
            ttk.Label(cell, text=f'J{i+1}  ', width=4).pack(side='left')
            ttk.Label(cell, textvariable=sv, font=('DejaVu Sans Mono', 12, 'bold'), width=13).pack(side='left')

        tcp_box = ttk.LabelFrame(outer, text='03B · TCP thực tế từ RTDE (base controller)', padding=12)
        tcp_box.pack(fill='x', pady=(0, 10))
        tcp_grid = ttk.Frame(tcp_box)
        tcp_grid.pack(anchor='w')
        for i, name in enumerate(('X', 'Y', 'Z', 'Rx', 'Ry', 'Rz')):
            cell = ttk.Frame(tcp_grid)
            cell.grid(row=i // 3, column=i % 3, padx=15, pady=5, sticky='w')
            ttk.Label(cell, text=f'{name}:', width=4).pack(side='left')
            ttk.Label(cell, textvariable=self.tcp_values[i],
                      font=('DejaVu Sans Mono', 11, 'bold'), width=17).pack(side='left')
        ttk.Label(tcp_box, textvariable=self.tcp_status, foreground='#246').pack(anchor='w', pady=(5, 0))
        ttk.Label(tcp_box, text='X/Y/Z: mm | Rx/Ry/Rz: rotation vector (rad). '
                  'TCP đọc từ controller theo tool offset đang cấu hình; KHÔNG mặc định là grasp_tcp. '
                  'Chưa phải tọa độ camera hay wrist_3_link.',
                  foreground='#765000', wraplength=1040).pack(anchor='w')

        box = ttk.LabelFrame(outer, text='04 · Jog từng khớp (mỗi lần nhấn = một lệnh hữu hạn)', padding=12)
        box.pack(fill='x', pady=5)
        row = ttk.Frame(box)
        row.pack(fill='x')
        ttk.Label(row, text='Khớp:').pack(side='left')
        self.joint_select = ttk.Combobox(row, textvariable=self.joint, state='readonly', width=5,
                                          values=[f'J{i}' for i in range(1, 7)])
        self.joint_select.pack(side='left', padx=(6, 20))
        ttk.Label(row, text='Bước:').pack(side='left')
        # Operator-entered relative motion angle; bounded independently of YAML.
        self.step_select = ttk.Entry(row, textvariable=self.step, width=9)
        self.step_select.pack(side='left', padx=(6, 20))
        ttk.Label(row, text='độ/lệnh').pack(side='left')
        row2 = ttk.Frame(box)
        row2.pack(fill='x', pady=(12, 2))
        self.minus = ttk.Button(row2, text='−  JOG', command=lambda: self._jog(-1))
        self.minus.pack(side='left', padx=(0, 10))
        self.plus = ttk.Button(row2, text='+  JOG', command=lambda: self._jog(1))
        self.plus.pack(side='left')
        ttk.Label(box, text='Chỉ jog khi RUNNING + NORMAL + program STOPPED. Nhập góc dương tùy ý; chỉ gửi nếu góc đích nằm trong giới hạn khớp CB3/config. Không có kiểm tra va chạm 3D.', foreground='#555').pack(anchor='w', pady=(9, 0))

        box = ttk.LabelFrame(outer, text='05 · FREEDRIVE — chỉ hoạt động khi GIỮ nút', padding=12)
        box.pack(fill='x', pady=5)
        fdrow = ttk.Frame(box)
        fdrow.pack(fill='x')
        self.fd_request = ttk.Button(fdrow, text='YÊU CẦU FREEDRIVE (3 × YES)', command=self._request_freedrive)
        self.fd_request.pack(side='left', padx=(0, 10))
        self.fd_hold = ttk.Button(fdrow, text='GIỮ ĐỂ FREEDRIVE', state='disabled')
        self.fd_hold.pack(side='left', padx=(0, 10))
        self.fd_hold.bind('<ButtonPress-1>', self._fd_press)
        self.fd_hold.bind('<ButtonRelease-1>', self._fd_release)
        self.fd_hold.bind('<Leave>', self._fd_release)
        ttk.Label(box, textvariable=self.fd_text).pack(anchor='w', pady=(7, 0))
        ttk.Label(box, text='3 × YES, mỗi lần tối đa 60 giây. Xác nhận không làm tay máy di chuyển. '
                 'Phải giữ nút để duy trì; TCP watchdog không thay thế enabling switch an toàn.',
                 foreground='#9a3d00', wraplength=930).pack(anchor='w', pady=(5, 0))

        box = ttk.LabelFrame(outer, text='06 · Giám sát 6 khớp — RTDE thực tế', padding=10)
        box.pack(fill='x', pady=4)
        mon = ttk.Frame(box)
        mon.pack(fill='x')
        for i in range(6):
            ttk.Label(mon, text=f'J{i+1}', width=4).grid(row=i//3, column=(i%3)*2, padx=6, pady=3)
            ttk.Label(mon, textvariable=self.telemetry[i], width=39).grid(row=i//3, column=(i%3)*2+1, padx=4, pady=3, sticky='w')
        ttk.Label(box, textvariable=self.power_status).pack(anchor='w')
        ttk.Label(box, textvariable=self.telemetry_warn, foreground='#9a3d00',
                  wraplength=1030).pack(anchor='w')
        ttk.Label(box, text='UR3 CB3 UR3 (datasheet): max J1–J3 180°/s, J4–J6 360°/s; tải trọng 3 kg. '
                  'Dòng tối đa, nhiệt độ khớp tối đa: CHƯA CÓ ngưỡng chính thức để kết luận an toàn. ',
                  wraplength=1030).pack(anchor='w')

        ttk.Separator(outer).pack(fill='x', pady=8)
        ttk.Label(outer, textvariable=self.message, wraplength=800).pack(anchor='w')
        self._set_buttons()

    def _emit(self, kind, *args):
        self.events.put((kind, args))

    def _work(self, title, fn, *, motion=False):
        if self.control_busy or self.fd_pressed or self.fd_session.active or self.fd_confirm_active:
            return
        self.control_busy = True
        self.motion_busy = motion
        self._set_buttons()
        self.message.set(title)
        def runner():
            try:
                result = fn()
                self._emit('done', title, result)
            except Exception as exc:
                self._emit('error', title, str(exc))
        threading.Thread(target=runner, daemon=True).start()

    def _set_buttons(self):
        st = self.latest
        fresh = st is not None and time.monotonic() - self.latest_at < 2
        dash_fresh = time.monotonic() - self.last_dash_at < 4
        mode, safety, program = self.last_dash
        if not dash_fresh:
            mode, safety, program = '?', '?', '?'
        stopped = bool(fresh and st['robot_mode'] == 7 and st['safety_status'] == 1
                       and st['runtime_state'] == 1
                       and max(abs(v) for v in st['actual_qd']) < math.radians(0.15)
                       and mode == 'Robotmode: RUNNING'
                       and safety == 'Safetymode: NORMAL'
                       and program.upper().startswith('STOPPED'))
        allowed = not self.control_busy and not self.fd_pressed and not self.fd_confirm_active
        power_off = (fresh and dash_fresh and mode == 'Robotmode: POWER_OFF'
                     and safety == 'Safetymode: NORMAL'
                     and program.upper().startswith('STOPPED'))
        idle = (fresh and dash_fresh and mode == 'Robotmode: IDLE'
                and safety == 'Safetymode: NORMAL'
                and program.upper().startswith('STOPPED'))
        self.power_on.configure(state='normal' if allowed and power_off else 'disabled')
        self.brake_release.configure(state='normal' if allowed and idle else 'disabled')
        self.lock.configure(state='normal' if allowed and fresh and dash_fresh
                            and safety == 'Safetymode: NORMAL'
                            and mode in ('Robotmode: IDLE', 'Robotmode: RUNNING')
                            else 'disabled')
        self.minus.configure(state='normal' if allowed and stopped else 'disabled')
        self.plus.configure(state='normal' if allowed and stopped else 'disabled')
        self.save.configure(state='normal' if allowed and stopped else 'disabled')
        self.plan_home_button.configure(state='normal' if allowed and stopped else 'disabled')
        self.gripper_open.configure(state='normal' if allowed and stopped else 'disabled')
        self.gripper_close.configure(state='normal' if allowed and stopped else 'disabled')
        self.slider_apply.configure(state='normal' if allowed and fresh and dash_fresh
                                    and st['robot_mode'] == 7 and st['safety_status'] == 1
                                    and mode == 'Robotmode: RUNNING' and safety == 'Safetymode: NORMAL'
                                    else 'disabled')
        self.stop.configure(state='normal')  # Dashboard stop is not E-stop.
        self.fd_request.configure(state='normal' if allowed and stopped and not self.fd_approved else 'disabled')
        self.fd_hold.configure(state='normal' if self.fd_pressed or (self.fd_approved and allowed and stopped) else 'disabled')
        if self.fd_pressed and (not fresh or st['robot_mode'] != 7 or st['safety_status'] != 1):
            self._fd_stop('RTDE mất kết nối / robot không NORMAL')

    def _drain(self):
        while True:
            try:
                kind, args = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'state':
                self.latest, self.latest_at = args[0], time.monotonic()
                s = self.latest
                for i in range(6):
                    self.values[i].set(f'{math.degrees(s["actual_q"][i]):+.3f}°')
                self.speed.set(f'Slider: {100*s["target_speed_fraction"]:.1f}%  | Scaling: {s["speed_scaling"]:.4f}  | runtime_state={s["runtime_state"]}')
                self.status.set('● RTDE CONNECTED')
                self.slider_readback.set(f'Speed Slider controller: {100*s["target_speed_fraction"]:.2f}%')
            elif kind == 'tcp':
                pose = args[0]
                self.tcp_at = time.monotonic()
                for i, value in enumerate(pose):
                    unit = 'mm' if i < 3 else 'rad'
                    scaled = value * 1000.0 if i < 3 else value
                    self.tcp_values[i].set(f'{scaled:+.3f} {unit}')
                self.tcp_status.set('TCP RTDE: LIVE — actual_TCP_pose, controller base frame')
            elif kind == 'tcp_error':
                self.tcp_status.set('TCP RTDE: không đọc được — ' + str(args[0])[:115])
            elif kind == 'tcp_done':
                self.tcp_busy = False
            elif kind == 'telemetry':
                self.telemetry_latest, self.telemetry_at = args[0], time.monotonic()
                s = self.telemetry_latest
                for i in range(6):
                    cur = s['actual_current'][i]
                    vel = math.degrees(s['actual_qd'][i])
                    temp = s['joint_temperatures'][i]
                    volt = s['actual_joint_voltage'][i]
                    self.telemetry[i].set(f'{cur:+.2f} A | {vel:+.2f}°/s | {temp:.1f}°C | {volt:.1f} V')
                self.power_status.set(f'Robot current: {s["actual_robot_current"]:.2f} A | '
                                      f'Robot voltage: {s["actual_robot_voltage"]:.1f} V')
                self.telemetry_warn.set('Giá trị RTDE đang được cập nhật. Không có ngưỡng dòng/nhiệt tối đa được xác nhận; '
                                        'không suy luận STOP từ dòng điện đơn thuần.')
            elif kind == 'telemetry_error':
                self.telemetry_warn.set('Không đọc được telemetry trên CB3: ' + str(args[0]))
                for item in self.telemetry:
                    item.set('--')
            elif kind == 'dash':
                self.last_dash = args[0]
                self.last_dash_at = time.monotonic()
                self.state.set('Robot: ' + '  |  Safety: '.join([self.last_dash[0], self.last_dash[1]]) + '  |  Program: ' + self.last_dash[2])
            elif kind == 'telemetry_done':
                self.telemetry_busy = False
            elif kind == 'dash_done':
                self.dash_poll_busy = False
            elif kind == 'connection_error':
                self.status.set('● MẤT RTDE / DỮ LIỆU CŨ')
                self.message.set(str(args[0]))
                self.latest = None
            elif kind == 'home_planned':
                self._confirm_home_plan(*args)
            elif kind in ('done', 'error'):
                self.control_busy = False
                self.motion_busy = False
                self.message.set(f'{args[0]}: {args[1]}')
                if kind == 'error':
                    messagebox.showerror('UR CB3', str(args[1]))
            elif kind == 'gripper_sent':
                self.gripper_state.set(f'Gripper: đã gửi {args[0]} (chưa xác nhận ngàm hoàn tất)')
            elif kind == 'note':
                self.message.set(str(args[0]))
            elif kind == 'fd_ended':
                self.fd_pressed = False
                self.fd_approved = False
                self.fd_text.set('FREEDRIVE: phiên đã kết thúc, cần 3 YES mới')
                self.message.set('FREEDRIVE: ' + str(args[0]))
        if self.fd_pressed:
            self.fd_session.ui_pulse()
        if self.telemetry_latest is not None and time.monotonic() - self.telemetry_at > 4:
            self.telemetry_warn.set('CẢNH BÁO: dữ liệu dòng/nhiệt độ quá 4 giây — STALE')
        if self.tcp_at and time.monotonic() - self.tcp_at > 4:
            self.tcp_status.set('TCP RTDE: STALE — không dùng giá trị này để hiệu chuẩn')
            for item in self.tcp_values:
                item.set('--')
        self._set_buttons()
        if not self.closed:
            self.root.after(100, self._drain)

    def _refresh(self):
        if self.closed:
            return
        if not self.rtde_gate.locked():
            def get():
                if not self.rtde_gate.acquire(blocking=False):
                    return
                try:
                    s = sample_once(self.ip)
                    if not (len(s['actual_q']) == len(s['actual_qd']) == 6):
                        raise RuntimeError('Bad RTDE joint vector length')
                    self._emit('state', s)
                except Exception as exc:
                    self._emit('connection_error', str(exc))
                finally:
                    self.rtde_gate.release()
            threading.Thread(target=get, daemon=True).start()
        if not self.telemetry_busy and (time.monotonic() - self.telemetry_at > 1.5):
            self.telemetry_busy = True
            def poll_telemetry():
                try:
                    with TelemetryClient(self.ip, frequency=10, timeout=3) as client:
                        client.start()
                        s = next(client.samples(count=1))
                        self._emit('telemetry', s)
                except Exception as exc:
                    self._emit('telemetry_error', str(exc))
                finally:
                    self._emit('telemetry_done')
            threading.Thread(target=poll_telemetry, daemon=True).start()
        # Independent, read-only TCP poll. Does not change the existing joint RTDE path.
        if not self.tcp_busy and time.monotonic() >= self.tcp_next_poll:
            self.tcp_busy = True
            self.tcp_next_poll = time.monotonic() + 2.0
            def poll_tcp():
                try:
                    pose = read_actual_tcp_pose(self.ip)
                    self._emit('tcp', pose)
                except Exception as exc:
                    self._emit('tcp_error', str(exc))
                finally:
                    self._emit('tcp_done')
            threading.Thread(target=poll_tcp, daemon=True).start()
        # Query dashboard only once per poll; avoid piling up threads.
        if not self.control_busy and not self.dash_poll_busy and (
                time.monotonic() - self.last_dash_at > 1.2):
            self.dash_poll_busy = True
            def get_dash():
                try:
                    self._emit('dash', (dashboard(self.ip, 'robotmode'),
                                        dashboard(self.ip, 'safetymode'),
                                        dashboard(self.ip, 'programState')))
                except Exception as exc:
                    self._emit('note', 'Dashboard query failed: ' + str(exc))
                finally:
                    self._emit('dash_done')
            threading.Thread(target=get_dash, daemon=True).start()
        self.root.after(650, self._refresh)

    def _fresh(self):
        if not self.latest or time.monotonic() - self.latest_at > 2:
            raise RuntimeError('RTDE stale / disconnected. Command refused.')

    def _require_dashboard(self, expected_mode):
        mode = dashboard(self.ip, 'robotmode')
        safety = dashboard(self.ip, 'safetymode')
        program = dashboard(self.ip, 'programState')
        if safety != 'Safetymode: NORMAL':
            raise RuntimeError('Safety is not NORMAL: ' + safety)
        if not program.upper().startswith('STOPPED'):
            raise RuntimeError('Existing program is not STOPPED: ' + program)
        if mode != f'Robotmode: {expected_mode}':
            raise RuntimeError(f'Expected {expected_mode}, got {mode}')

    def _fd_ready(self):
        self._fresh()
        s = self.latest
        if s['robot_mode'] != 7 or s['safety_status'] != 1 or s['runtime_state'] != 1:
            raise RuntimeError('RTDE: cần RUNNING + NORMAL + STOPPED')
        if max(abs(x) for x in s['actual_qd']) >= math.radians(0.15):
            raise RuntimeError('Robot chưa đứng yên')
        if time.monotonic() - self.last_dash_at > 4:
            raise RuntimeError('Dashboard state đã cũ')
        mode, safety, program = self.last_dash
        if (mode != 'Robotmode: RUNNING' or safety != 'Safetymode: NORMAL'
                or not program.upper().startswith('STOPPED')):
            raise RuntimeError('Dashboard không ở RUNNING/NORMAL/STOPPED')
        if self.control_busy or self.fd_pressed or self.fd_session.active:
            raise RuntimeError('Một thao tác khác đang chạy')

    def _yes_with_timeout(self, idx):
        dlg = tk.Toplevel(self.root)
        dlg.title(f'FREEDRIVE: YES {idx}/3')
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(False, False)
        remain = tk.StringVar(value='60 giây')
        done = {'value': False, 'choice': False}
        started = time.monotonic()
        ttk.Label(dlg, text=f'Xác nhận FREEDRIVE {idx}/3', font=('DejaVu Sans', 13, 'bold')).pack(padx=24, pady=(18, 8))
        ttk.Label(dlg, text=(
            'Có người đang đứng trực tiếp tại robot, vùng làm việc an toàn, '
            'tải/TCP đã xác nhận và E-stop trong tầm với?\n'
            'YES chỉ chuyển tới bước xác nhận kế tiếp, KHÔNG làm robot chạy.'),
            wraplength=450, justify='left').pack(padx=24, pady=6)
        ttk.Label(dlg, textvariable=remain, foreground='#a33').pack(pady=6)
        buttons = ttk.Frame(dlg)
        buttons.pack(pady=(7, 18))
        def finish(choice):
            if done['value']:
                return
            # Re-check monotonic deadline even if UI callback was delayed.
            done['value'] = True
            done['choice'] = bool(choice and time.monotonic() - started < 60.0)
            try:
                dlg.grab_release()
            except tk.TclError:
                pass
            dlg.destroy()
        ttk.Button(buttons, text='NO / HỦY', command=lambda: finish(False)).pack(side='left', padx=8)
        ttk.Button(buttons, text=f'YES ({idx}/3)', command=lambda: finish(True)).pack(side='left', padx=8)
        dlg.protocol('WM_DELETE_WINDOW', lambda: finish(False))
        def tick():
            if done['value']:
                return
            remaining = max(0, 60 - (time.monotonic() - started))
            remain.set(f'Còn {remaining:.0f} giây')
            if remaining <= 0:
                finish(False)
            else:
                dlg.after(100, tick)
        tick()
        dlg.wait_window()
        return done['choice']

    def _request_freedrive(self):
        try:
            self._fd_ready()
        except Exception as exc:
            messagebox.showerror('FREEDRIVE bị chặn', str(exc))
            return
        self.fd_confirm_active = True
        self.fd_approved = False
        self._set_buttons()
        try:
            for i in (1, 2, 3):
                if not self._yes_with_timeout(i):
                    self.fd_text.set(f'Đã hủy ở bước {i}/3 (NO hoặc quá 60 giây)')
                    return
                # Control state might change between clicks
                self._fresh()
                if self.latest['robot_mode'] != 7 or self.latest['safety_status'] != 1:
                    raise RuntimeError('Trạng thái robot thay đổi trong khi xác nhận')
            self._fd_ready_while_confirming()
            self.fd_approved = True
            self.fd_text.set('3 YES hoàn tất: GIỮ nút để bật FREEDRIVE (một lần)')
        except Exception as exc:
            self.fd_text.set('Yêu cầu FREEDRIVE đã hủy')
            messagebox.showerror('FREEDRIVE', str(exc))
        finally:
            self.fd_confirm_active = False
            self._set_buttons()

    def _fd_ready_while_confirming(self):
        # No other command can be in progress while dialogs are open.
        s = sample_once(self.ip)
        ready(s)
        mode, safety, program = (dashboard(self.ip, 'robotmode'),
                                  dashboard(self.ip, 'safetymode'),
                                  dashboard(self.ip, 'programState'))
        if (mode != 'Robotmode: RUNNING' or safety != 'Safetymode: NORMAL'
                or not program.upper().startswith('STOPPED')):
            raise RuntimeError('Robot không sẵn sàng sau khi xác nhận')

    def _fd_press(self, _event=None):
        if not self.fd_approved or self.fd_pressed:
            return
        try:
            self._fd_ready()
        except Exception as exc:
            self.fd_approved = False
            self.fd_text.set('FREEDRIVE không được phép: ' + str(exc))
            return
        self.fd_pressed = True
        self.fd_approved = False  # One-use approval; each new activation requires 3 YES.
        self.fd_text.set('ĐANG GIỮ — đang khởi tạo heartbeat Freedrive...')
        self.fd_session.prepare()
        self._set_buttons()
        def worker():
            try:
                self.fd_session.run(self._fd_ended_worker)
            except Exception as exc:
                self._emit('fd_ended', 'Lỗi: ' + str(exc))
        threading.Thread(target=worker, daemon=True).start()

    def _fd_ended_worker(self, info):
        self._emit('fd_ended', info)

    def _fd_release(self, _event=None):
        if self.fd_pressed:
            self._fd_stop('Đã thả nút / chuột rời vùng nút')

    def _fd_stop(self, reason):
        if not self.fd_pressed and not self.fd_session.active:
            return
        self.fd_pressed = False
        self.fd_approved = False
        self.fd_session.stop()
        self.fd_text.set('FREEDRIVE đang kết thúc: ' + reason)

    def _power_on_dialog(self):
        if not messagebox.askyesno('POWER ON',
                'Chỉ bật nguồn động cơ sau khi kiểm tra robot, tải trọng, vùng hoạt động '
                'và E-stop vật lý.\n\nPOWER OFF → IDLE. Tiếp tục?'):
            return
        self._work('POWER ON', self._power_on)

    def _power_on(self):
        self._fresh()
        self._require_dashboard('POWER_OFF')
        reply = dashboard(self.ip, 'power on')
        if 'Powering on' not in reply:
            raise RuntimeError('POWER ON not acknowledged: ' + reply)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if dashboard(self.ip, 'safetymode') != 'Safetymode: NORMAL':
                raise RuntimeError('Safety changed while powering on')
            mode = dashboard(self.ip, 'robotmode')
            if mode == 'Robotmode: IDLE':
                return 'IDLE confirmed. Ready for separate BRAKE RELEASE.'
            if mode == 'Robotmode: RUNNING':
                return 'RUNNING already; brake release not requested by GUI.'
            time.sleep(0.4)
        raise RuntimeError('IDLE not confirmed; inspect Teach Pendant')

    def _brake_dialog(self):
        if not messagebox.askyesno('BRAKE RELEASE',
                'Chỉ nhả phanh khi robot ở IDLE và vùng làm việc trống.\n'
                'Kiểm tra tải trọng, cách lắp, E-stop trong tầm với.\n'
                'Tay máy có thể dịch chuyển khi nhả phanh. Tiếp tục?'):
            return
        self._work('BRAKE RELEASE', self._brake_release)

    def _brake_release(self):
        self._fresh()
        self._require_dashboard('IDLE')
        reply = dashboard(self.ip, 'brake release')
        if 'Brake releasing' not in reply:
            raise RuntimeError('BRAKE RELEASE not acknowledged: ' + reply)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if dashboard(self.ip, 'safetymode') != 'Safetymode: NORMAL':
                raise RuntimeError('Safety changed after brake release')
            mode = dashboard(self.ip, 'robotmode')
            if mode == 'Robotmode: RUNNING':
                return 'RUNNING confirmed. Robot may be jogged only after further checks.'
            time.sleep(0.4)
        raise RuntimeError('RUNNING not confirmed; inspect Teach Pendant')

    def _lock_dialog(self):
        self._fd_stop('Đang POWER OFF')
        if not messagebox.askyesno('Dừng và khóa',
                'Yêu cầu STOP chương trình, xác nhận robot đứng yên, rồi POWER OFF tay máy.\n'
                'Đây không phải chức năng E-stop an toàn. Tiếp tục?'):
            return
        self._work('Dừng & khóa', self._lock_arm)

    def _lock_arm(self):
        self.cancel_motion.set()
        self._fresh()
        if dashboard(self.ip, 'safetymode') != 'Safetymode: NORMAL':
            raise RuntimeError('Safety not NORMAL. No POWER OFF sequence sent.')
        stop_response = dashboard(self.ip, 'stop')
        if not stop_response:
            raise RuntimeError('No Dashboard STOP response')
        # Confirm real joint velocity has settled before powering off.
        stable = 0
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            s = sample_once(self.ip)
            if s['safety_status'] != 1:
                raise RuntimeError('Safety not NORMAL: lock procedure interrupted')
            if s['runtime_state'] == 1 and max(abs(v) for v in s['actual_qd']) < math.radians(0.1):
                stable += 1
                if stable >= 3:
                    break
            else:
                stable = 0
            time.sleep(0.2)
        else:
            raise RuntimeError('Robot did not verify stationary; POWER OFF not sent')
        if dashboard(self.ip, 'safetymode') != 'Safetymode: NORMAL':
            raise RuntimeError('Safety changed; POWER OFF not requested')
        response = dashboard(self.ip, 'power off')
        if 'Powering off' not in response:
            raise RuntimeError('POWER OFF not acknowledged: ' + response)
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            mode = dashboard(self.ip, 'robotmode')
            if mode == 'Robotmode: POWER_OFF':
                return 'Robot arm POWER_OFF confirmed (motor power off / normal brakes)'
            time.sleep(0.4)
        raise RuntimeError('POWER OFF not confirmed; check pendant')

    def _stop(self):
        self._fd_stop('STOP PROGRAM')
        self.cancel_motion.set()
        def worker():
            try:
                result = dashboard(self.ip, 'stop')
                self._emit('note', 'STOP Dashboard: ' + result + ' (not E-stop)')
            except Exception as exc:
                self._emit('note', 'STOP failed: ' + str(exc) + '. Use physical E-stop if hazardous.')
        threading.Thread(target=worker, daemon=True).start()

    def _slider_release(self, _event=None):
        """Release the existing GUI slider to apply. No extra confirmation."""
        self._slider_dialog()

    def _slider_dialog(self):
        requested = int(self.slider_request.get())
        if not 2 <= requested <= 100:
            self.message.set('Speed Slider must be 2–100%')
            return
        if self.fd_pressed or self.fd_session.active or self.motion_busy:
            # This GUI's manual Jog/Freedrive motions are excluded; the external
            # Pick&Place program is a separate process and may be RUNNING.
            self.message.set('Speed Slider: unavailable during manual Jog/Freedrive')
            return
        if self.control_busy:
            self.message.set('Speed Slider: controller busy; release again after current change')
            return
        self._work('Set Speed Slider', lambda: self._slider_worker(requested))

    def _slider_worker(self, percent):
        s = sample_once(self.ip)
        if s['robot_mode'] != 7 or s['safety_status'] != 1:
            raise RuntimeError('RTDE requires RUNNING/NORMAL for Speed Slider')
        mode = dashboard(self.ip, 'robotmode')
        safety = dashboard(self.ip, 'safetymode')
        if mode != 'Robotmode: RUNNING' or safety != 'Safetymode: NORMAL':
            raise RuntimeError(f'Slider requires RUNNING/NORMAL; {mode}; {safety}')
        # Deliberately do not require Program STOPPED: slider must work while
        # the separate ServoJ cycle is RUNNING. This sends RTDE slider input,
        # not a second motion URScript program.
        result = set_slider(self.ip, percent / 100.0)
        time.sleep(0.15)
        fresh = sample_once(self.ip)
        if abs(fresh['target_speed_fraction']-percent/100.0) > 0.015:
            raise RuntimeError(f'RTDE readback mismatch: {100*fresh["target_speed_fraction"]:.2f}%')
        return result + f'; RTDE confirmed {100*fresh["target_speed_fraction"]:.2f}%'

    def _jog(self, sign):
        try:
            self._fresh()
            index = int(self.joint.get()[1:]) - 1
            step = float(self.step.get())
            if not math.isfinite(step) or step <= 0:
                raise ValueError('Invalid jog step')
            q = list(self.latest['actual_q'])
            proposed = math.degrees(q[index]) + sign * step
            check_joint_target(self.joint_limits_path, q, index, math.radians(proposed))
            label = f'J{index+1} {sign*step:+g}° → {proposed:+.3f}°'
        except Exception as exc:
            messagebox.showerror('Jog blocked', str(exc)); return
        if not messagebox.askyesno('Xác nhận Jog',
            f'{label}\n\nMột lệnh movej hữu hạn. Không có kiểm tra va chạm 3D.\n'
            'Đảm bảo vùng làm việc trống, hướng quay đúng và E-stop trong tầm với. Gửi lệnh?'):
            return
        self.cancel_motion.clear()
        self._work('Jog ' + label, lambda: self._jog_worker(index, sign, step), motion=True)

    def _jog_worker(self, idx, sign, step):
        if not math.isfinite(step) or step <= 0:
            raise RuntimeError('Jog step must be a positive finite number')
        s = sample_once(self.ip)
        ready(s)
        if dashboard(self.ip, 'safetymode') != 'Safetymode: NORMAL' or dashboard(self.ip, 'robotmode') != 'Robotmode: RUNNING':
            raise RuntimeError('Dashboard readiness changed')
        if dashboard(self.ip, 'programState').upper().find('STOPPED') < 0:
            raise RuntimeError('Existing program is not STOPPED')
        if not (0.02 <= s['target_speed_fraction'] <= 1.0):
            raise RuntimeError('Speed Slider must be within 2–100%')
        if self.cancel_motion.is_set():
            return 'Cancelled before sending'
        v = float(self.cfg['jog']['velocity_rad_s'])
        a = float(self.cfg['jog']['acceleration_rad_s2'])
        if not (0 < v <= 0.15 and 0 < a <= 0.3):
            raise RuntimeError('Velocity/acceleration exceeds hard pilot limit')
        q = list(s['actual_q'])
        target = q[idx] + math.radians(sign*step)
        # Re-check using the NEW live RTDE reading immediately before socket send.
        guard_msg = check_joint_target(self.joint_limits_path, q, idx, target)
        q[idx] = target
        if not all(math.isfinite(x) for x in q):
            raise RuntimeError('Non-finite target')
        if self.cancel_motion.is_set():
            return 'Cancelled before sending'
        print('JOINT LIMIT GUARD:', guard_msg, flush=True)
        script = ('def jetson_manual_jog():\n'
                  '  movej([' + ', '.join(f'{x:.9f}' for x in q)
                  + f'], a={a:.6f}, v={v:.6f}, t=0, r=0)\nend\n')
        send_script(self.ip, script)
        # Acknowledgement via RTDE, not mere socket send. No autonomous next move.
        with RTDEClient(self.ip, frequency=25, timeout=4) as client:
            client.start()
            start = time.monotonic()
            stable = 0
            for x in client.samples(count=0):
                if self.cancel_motion.is_set():
                    raise RuntimeError('Jog cancelled by STOP')
                if x['robot_mode'] != 7 or x['safety_status'] != 1:
                    raise RuntimeError('Robot/safety state changed during jog')
                if abs(x['actual_q'][idx] - q[idx]) <= math.radians(float(self.cfg['jog']['goal_tolerance_deg'])) and max(abs(z) for z in x['actual_qd']) < math.radians(0.1):
                    stable += 1
                    if stable >= 10:
                        return f'Completed J{idx+1}: {math.degrees(x["actual_q"][idx]):+.3f}°'
                else:
                    stable = 0
                if time.monotonic() - start > float(self.cfg['jog']['timeout_s']):
                    raise RuntimeError('Jog timeout')
        raise RuntimeError('RTDE stream stopped')

    def _gripper_command(self, action):
        if action not in ('OPEN', 'CLOSE'):
            raise ValueError('Invalid gripper action')
        if not messagebox.askyesno('ST-RG20 ' + action,
                f'Gửi lệnh {action} qua Tool Outputs TO0/TO1?\n'
                'Không để tay/vật cản giữa hai ngón kẹp.\n'
                'Chỉ thao tác khi không có chương trình ServoJ/MoveIt đang chạy.'):
            return
        self._work('Gripper ' + action, lambda: self._gripper_worker(action), motion=True)

    def _gripper_worker(self, action):
        sample = sample_once(self.ip)
        ready(sample)
        if dashboard(self.ip, 'safetymode') != 'Safetymode: NORMAL' or \
                dashboard(self.ip, 'robotmode') != 'Robotmode: RUNNING':
            raise RuntimeError('Controller not RUNNING/NORMAL')
        if 'STOPPED' not in dashboard(self.ip, 'programState').upper():
            raise RuntimeError('Another robot program active; never preempt ServoJ')
        if max(abs(v) for v in sample['actual_qd']) > math.radians(0.2):
            raise RuntimeError('Robot is moving: gripper-only command blocked')
        if action == 'OPEN':
            on0, on1 = 'True', 'False'
        else:
            on0, on1 = 'False', 'True'
        script = ('def ur3e_gripper_io():\n'
                  f'  set_tool_digital_out(0, {on0})\n'
                  f'  set_tool_digital_out(1, {on1})\n'
                  'end\n')
        send_script(self.ip, script)
        self._emit('gripper_sent', action)
        return f'{action} output command sent (physical jaw feedback not verified)'

    def _plan_home_gui(self):
        """One-click GUI workflow: plan RTDE -> HOME; confirm; execute ONLY HOME."""
        if self.control_busy or self.fd_pressed or self.fd_session.active or self.fd_confirm_active:
            return
        if not messagebox.askyesno('VỀ HOME — MoveIt',
                'Tính quỹ đạo từ tư thế THỰC TẾ về HOME đã lưu?\n'
                'Giai đoạn này CHỈ LẬP KẾ HOẠCH, chưa chuyển động.\n'
                'MoveIt cần đang hoạt động trong real_sync.launch.py.'):
            return
        self.control_busy = True
        self.motion_busy = True
        self.message.set('PLAN_TO_HOME: đang tính quỹ đạo từ RTDE; không đóng GUI...')
        self._set_buttons()
        def worker():
            try:
                import ur3e_plan_to_home as home_module
                frames, route, stages = home_module.plan_home(
                    self.ip, str(self.home_path), str(self.joint_limits_path))
                self._emit('home_planned', frames, route, stages)
            except Exception as exc:
                self._emit('error', 'PLAN_TO_HOME', str(exc))
        threading.Thread(target=worker, daemon=True).start()

    def _confirm_home_plan(self, frames, route, stages):
        # Runs on Tk main thread. Keep all other controls locked until resolved.
        count = len(frames)
        seconds = count * 0.008
        answer = messagebox.askyesno(
            'XÁC NHẬN VỀ HOME — ROBOT THẬT',
            f'MoveIt đã lập quỹ đạo về HOME: {count} mẫu ServoJ (~{seconds:.1f} giây).\n\n'
            'Chỉ đi về HOME — KHÔNG chạy Pick & Place và KHÔNG thay đổi gripper.\n'
            'Kiểm tra vùng hoạt động thực tế không có người/vật cản, '
            'Planning Scene phản ánh đúng môi trường, và nút dừng khẩn sẵn sàng.\n\n'
            'Bấm YES để CHO PHÉP robot di chuyển về HOME; NO để hủy.')
        if not answer:
            self.control_busy = False
            self.motion_busy = False
            self.message.set('PLAN_TO_HOME đã hủy. Không gửi lệnh chuyển động.')
            self._set_buttons()
            return
        self.message.set('ĐANG VỀ HOME bằng ServoJ TCP Prequeue — nút STOP PROGRAM vẫn khả dụng')
        def worker():
            try:
                import ur3e_plan_to_home as home_module
                import ur3e_servoj_stream as stream
                import ur3e_real_executor as ex
                stream.execute(
                    self.ip, frames, route, stages,
                    stream.jetson_source_ip(self.ip), 50051, 0.1, 300,
                    start_tolerance_deg=0.5,
                    confirmation='RETURN_HOME_MOVEIT',
                    completion_label='GUI MOVEIT HOME COMPLETE',
                    gripper_enabled=False,
                    gui_confirmed=True)
                live, velocities, state = ex.read_rtde(self.ip)
                ready(state)
                _, target = ex.load_home(str(self.home_path))
                delta = math.degrees(max(abs(a - b) for a, b in zip(live, target)))
                if (velocities is None or
                    max(map(abs, velocities)) > math.radians(0.2) or
                    delta > 0.8):
                    raise RuntimeError(f'Không xác nhận được HOME: lệch {delta:.3f}°')
                self._emit('done', 'PLAN_TO_HOME',
                           f'Đã về HOME; sai lệch khớp tối đa {delta:.3f}°. Không chạy Pick & Place.')
            except Exception as exc:
                self._emit('error', 'PLAN_TO_HOME', str(exc))
        threading.Thread(target=worker, daemon=True).start()

    def _save_home(self):
        if not messagebox.askyesno('Lưu HOME', 'Ghi góc 6 khớp hiện tại vào config/home.json?\nKhông làm robot chuyển động.'):
            return
        self._work('Lưu HOME', self._save_worker)

    def _save_worker(self):
        s = sample_once(self.ip)
        ready(s)
        if self.home_path.exists():
            # The explicit GUI confirmation includes permission to overwrite.
            pass
        import datetime, os
        data = {'robot_ip': self.ip, 'controller': 'CB3',
                'saved_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'joint_names': list(JOINT_NAMES), 'joints_rad': list(s['actual_q']),
                'joints_deg_display': [math.degrees(v) for v in s['actual_q']],
                'note': 'User-defined joint Home; not robot hardware zero'}
        self.home_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.home_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, self.home_path)
        return 'HOME saved: ' + str(self.home_path)

    def _show_home(self):
        if not self.home_path.exists():
            messagebox.showinfo('HOME', 'Chưa có HOME được lưu.'); return
        try:
            d = json.loads(self.home_path.read_text(encoding='utf-8'))
            angles = d.get('joints_deg_display', [])
            messagebox.showinfo('HOME', '\n'.join(f'J{i+1}: {v:+.4f}°' for i,v in enumerate(angles)))
        except Exception as exc:
            messagebox.showerror('HOME', str(exc))

    def _close(self):
        if self.fd_pressed or self.fd_session.active:
            self._fd_stop('Đóng giao diện')
            messagebox.showwarning('FREEDRIVE',
                'Đã yêu cầu thoát FREEDRIVE. Đợi chương trình trả về trạng thái STOPPED, '
                'xác minh robot ổn định rồi đóng giao diện lần nữa.')
            return
        if self.motion_busy:
            messagebox.showwarning('Đang di chuyển', 'Không đóng trong lúc jog. Nhấn STOP, kiểm tra đứng yên và KHÓA trước.')
            return
        if self.latest and self.latest['robot_mode'] == 7:
            if not messagebox.askyesno('Robot chưa khóa',
                'Robot vẫn RUNNING. Nên dùng DỪNG + KHÓA trước khi đóng ứng dụng.\n'
                'Đóng ngay KHÔNG tự khóa robot. Vẫn đóng?'):
                return
        self.closed = True
        self.root.destroy()


def main():
    root = tk.Tk()
    ControlPanel(root)
    root.mainloop()

if __name__ == '__main__':
    main()


