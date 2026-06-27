#!/usr/bin/env python3

import math
import threading
import queue
import tkinter as tk
from tkinter import ttk, messagebox

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from my_azu.nodes.usb_motor_core import (
    DEFAULT_PORT,
    DEFAULT_BAUDRATE,
    DEFAULT_MOTOR_ID,
    DEFAULT_CURRENT_DELTA,
    DEFAULT_MOVE_TIMEOUT,
    DEFAULT_J,
    DEFAULT_A,
    DEFAULT_V,
    CMD_STOP_POS,
    CMD_DISABLE,
    CMD_J_POS,
    CMD_A_POS,
    CMD_V_POS,
    deg_to_counts,
    counts_to_deg,
    list_serial_ports,
    auto_find_port,
    open_serial,
    MotorProtocol,
    MotorController,
    RuntimeState,
)


class RosMotorController(MotorController):
    def __init__(self, protocol, gui_node):
        super().__init__(protocol)
        self.gui_node = gui_node

    def _print_live_status(self, st, delta_iq, error_counts, target_counts):
        """
        Hàm này được MotorController gọi liên tục khi motor đang quay.

        Chỉ cập nhật RViz theo DELTA encoder/status.position.
        Không ép RViz theo absolute raw position để tránh mô hình nhảy về tư thế lúc bật.
        """
        self.gui_node.update_rviz_by_raw_delta(st.position)


class ArmMotorRvizNode(Node):
    def __init__(self):
        super().__init__('arm_motor_rviz_node')

        self.declare_parameter('port', DEFAULT_PORT)
        self.declare_parameter('baudrate', DEFAULT_BAUDRATE)
        self.declare_parameter('motor_id', DEFAULT_MOTOR_ID)
        self.declare_parameter('joint_name', 'Joint_3')

        self.declare_parameter('current_delta', DEFAULT_CURRENT_DELTA)
        self.declare_parameter('move_timeout', DEFAULT_MOVE_TIMEOUT)

        self.declare_parameter('j', DEFAULT_J)
        self.declare_parameter('a', DEFAULT_A)
        self.declare_parameter('v', DEFAULT_V)

        self.declare_parameter('rviz_direction', 1.0)
        self.declare_parameter('rviz_offset_deg', 0.0)
        self.declare_parameter('disable_on_exit', False)

        self.port = self.get_parameter('port').value
        self.baudrate = int(self.get_parameter('baudrate').value)
        self.motor_id = int(self.get_parameter('motor_id').value)
        self.joint_name = self.get_parameter('joint_name').value

        self.current_delta = float(self.get_parameter('current_delta').value)
        self.move_timeout = float(self.get_parameter('move_timeout').value)

        self.j = int(self.get_parameter('j').value)
        self.a = int(self.get_parameter('a').value)
        self.v = int(self.get_parameter('v').value)

        self.rviz_direction = float(self.get_parameter('rviz_direction').value)
        self.rviz_offset_deg = float(self.get_parameter('rviz_offset_deg').value)
        self.disable_on_exit = bool(self.get_parameter('disable_on_exit').value)

        self.all_joints = [
            'Joint_1',
            'Joint_2',
            'Joint_3',
            'Joint_4',
            'Joint_5',
            'Joint_6',
        ]

        if self.joint_name not in self.all_joints:
            raise ValueError(f'joint_name sai: {self.joint_name}')

        self.state = RuntimeState()

        # Góc đang hiển thị trong RViz.
        # ZERO HERE không reset biến này về 0.
        self.current_motor_deg = 0.0

        # Góc điều khiển tính từ lần ZERO gần nhất.
        # ZERO HERE sẽ reset command_deg = 0.
        self.command_deg = 0.0

        # Tư thế RViz tại thời điểm bấm ZERO.
        # HOME ZERO sẽ quay về lại góc này.
        self.zero_visual_deg = 0.0

        # Raw status.position gần nhất, dùng để tính delta.
        self.last_raw_counts = None

        # Raw status.position tại lần ZERO gần nhất, chỉ để debug.
        self.zero_raw_counts = None

        self.feedback_seen = False
        self.running = True
        self.busy = False

        self.motor_lock = threading.Lock()
        self.log_queue = queue.Queue()

        self.joint_pub = self.create_publisher(
            JointState,
            '/arm/joint_states',
            10
        )

        list_serial_ports()

        if self.port == 'auto':
            found = auto_find_port()
            if found is None:
                raise RuntimeError('Không tìm thấy /dev/ttyUSB* hoặc /dev/ttyACM*')
            self.port = found

        self.log(f'Mở cổng {self.port} @ {self.baudrate}, motor ID={self.motor_id}')

        self.ser = open_serial(self.port, self.baudrate)
        self.protocol = MotorProtocol(self.ser, motor_id=self.motor_id, wait_ack=False)
        self.motor = RosMotorController(self.protocol, self)

        self.motor.enable_position_mode(
            self.j,
            self.a,
            self.v,
            reason='khởi động GUI arm_motor_rviz_node'
        )

        # Lấy raw baseline lúc bắt đầu, nhưng không đổi tư thế mô phỏng.
        self.capture_raw_baseline(reason='startup')

        self.create_gui()

    # ============================================================
    # GUI
    # ============================================================

    def create_gui(self):
        self.root = tk.Tk()
        self.root.title('Arm Motor RViz Control')
        self.root.geometry('680x580')

        main = ttk.Frame(self.root, padding=10)
        main.pack(fill='both', expand=True)

        title = ttk.Label(
            main,
            text=f'Arm Motor Control - {self.joint_name}',
            font=('Arial', 16, 'bold')
        )
        title.pack(anchor='w', pady=(0, 10))

        status_frame = ttk.LabelFrame(main, text='Trạng thái')
        status_frame.pack(fill='x', pady=5)

        self.angle_var = tk.StringVar(value='RViz: 0.000 deg | Command: 0.000 deg')
        self.busy_var = tk.StringVar(value='READY')
        self.port_var = tk.StringVar(value=f'{self.port} | ID={self.motor_id}')

        ttk.Label(status_frame, text='Angle:').grid(
            row=0, column=0, sticky='w', padx=5, pady=3
        )
        ttk.Label(status_frame, textvariable=self.angle_var).grid(
            row=0, column=1, sticky='w', padx=5, pady=3
        )

        ttk.Label(status_frame, text='State:').grid(
            row=1, column=0, sticky='w', padx=5, pady=3
        )
        ttk.Label(status_frame, textvariable=self.busy_var).grid(
            row=1, column=1, sticky='w', padx=5, pady=3
        )

        ttk.Label(status_frame, text='Port:').grid(
            row=2, column=0, sticky='w', padx=5, pady=3
        )
        ttk.Label(status_frame, textvariable=self.port_var).grid(
            row=2, column=1, sticky='w', padx=5, pady=3
        )

        move_frame = ttk.LabelFrame(main, text='Điều khiển góc')
        move_frame.pack(fill='x', pady=5)

        ttk.Label(move_frame, text='Góc tuyệt đối từ ZERO deg:').grid(
            row=0, column=0, sticky='w', padx=5, pady=5
        )

        self.abs_entry = ttk.Entry(move_frame, width=15)
        self.abs_entry.insert(0, '90')
        self.abs_entry.grid(row=0, column=1, padx=5, pady=5)

        ttk.Button(
            move_frame,
            text='Quay tới góc',
            command=self.on_move_abs
        ).grid(row=0, column=2, padx=5, pady=5)

        self.abs_entry.bind('<Return>', lambda event: self.on_move_abs())

        ttk.Label(move_frame, text='Quay thêm deg:').grid(
            row=1, column=0, sticky='w', padx=5, pady=5
        )

        self.add_entry = ttk.Entry(move_frame, width=15)
        self.add_entry.insert(0, '10')
        self.add_entry.grid(row=1, column=1, padx=5, pady=5)

        ttk.Button(
            move_frame,
            text='Add',
            command=self.on_move_add
        ).grid(row=1, column=2, padx=5, pady=5)

        self.add_entry.bind('<Return>', lambda event: self.on_move_add())

        button_frame = ttk.LabelFrame(main, text='Lệnh nhanh')
        button_frame.pack(fill='x', pady=5)

        ttk.Button(button_frame, text='ZERO HERE', command=self.on_zero).grid(
            row=0, column=0, padx=5, pady=5, sticky='ew'
        )
        ttk.Button(button_frame, text='SYNC RAW', command=self.on_sync_raw).grid(
            row=0, column=1, padx=5, pady=5, sticky='ew'
        )
        ttk.Button(button_frame, text='WHERE', command=self.on_where).grid(
            row=0, column=2, padx=5, pady=5, sticky='ew'
        )
        ttk.Button(button_frame, text='STATUS', command=self.on_status).grid(
            row=0, column=3, padx=5, pady=5, sticky='ew'
        )

        ttk.Button(button_frame, text='STOP', command=self.on_stop).grid(
            row=1, column=0, padx=5, pady=5, sticky='ew'
        )
        ttk.Button(button_frame, text='ENABLE', command=self.on_enable).grid(
            row=1, column=1, padx=5, pady=5, sticky='ew'
        )
        ttk.Button(button_frame, text='CLEAR', command=self.on_clear).grid(
            row=1, column=2, padx=5, pady=5, sticky='ew'
        )
        ttk.Button(button_frame, text='HOME ZERO', command=self.on_home).grid(
            row=1, column=3, padx=5, pady=5, sticky='ew'
        )

        for i in range(4):
            button_frame.columnconfigure(i, weight=1)

        profile_frame = ttk.LabelFrame(main, text='Profile')
        profile_frame.pack(fill='x', pady=5)

        ttk.Label(profile_frame, text='J:').grid(row=0, column=0, padx=5, pady=5)
        self.j_entry = ttk.Entry(profile_frame, width=8)
        self.j_entry.insert(0, str(self.j))
        self.j_entry.grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(profile_frame, text='A:').grid(row=0, column=2, padx=5, pady=5)
        self.a_entry = ttk.Entry(profile_frame, width=8)
        self.a_entry.insert(0, str(self.a))
        self.a_entry.grid(row=0, column=3, padx=5, pady=5)

        ttk.Label(profile_frame, text='V:').grid(row=0, column=4, padx=5, pady=5)
        self.v_entry = ttk.Entry(profile_frame, width=8)
        self.v_entry.insert(0, str(self.v))
        self.v_entry.grid(row=0, column=5, padx=5, pady=5)

        ttk.Button(
            profile_frame,
            text='Set Profile',
            command=self.on_set_profile
        ).grid(row=0, column=6, padx=5, pady=5)

        log_frame = ttk.LabelFrame(main, text='Log')
        log_frame.pack(fill='both', expand=True, pady=5)

        self.log_text = tk.Text(log_frame, height=12)
        self.log_text.pack(fill='both', expand=True)

        bottom_frame = ttk.Frame(main)
        bottom_frame.pack(fill='x', pady=(5, 0))

        ttk.Button(bottom_frame, text='Thoát', command=self.on_close).pack(side='right')

        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

        self.root.after(50, self.gui_update_loop)
        self.root.after(50, self.publish_loop)

    def gui_update_loop(self):
        while not self.log_queue.empty():
            text = self.log_queue.get_nowait()
            self.log_text.insert('end', text + '\n')
            self.log_text.see('end')

        self.angle_var.set(
            f'RViz: {self.current_motor_deg:.3f} deg | Command: {self.command_deg:.3f} deg'
        )
        self.busy_var.set('BUSY' if self.busy else 'READY')

        if self.running:
            self.root.after(50, self.gui_update_loop)

    # ============================================================
    # RViz publish + raw delta tracking
    # ============================================================

    def publish_loop(self):
        self.publish_joint_state()

        if self.running:
            self.root.after(50, self.publish_loop)

    def publish_joint_state(self):
        rviz_deg = self.rviz_direction * self.current_motor_deg + self.rviz_offset_deg
        rviz_rad = math.radians(rviz_deg)

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.all_joints
        msg.position = [
            rviz_rad if joint == self.joint_name else 0.0
            for joint in self.all_joints
        ]

        self.joint_pub.publish(msg)

    def set_visual_deg(self, visual_deg: float, publish_now: bool = False):
        """
        Đổi góc hiển thị RViz.
        ZERO HERE không gọi hàm này với 0, để tránh mô phỏng quay về tư thế gốc.
        """
        self.current_motor_deg = float(visual_deg)

        if publish_now:
            self.publish_joint_state()

    def set_command_deg(self, command_deg: float):
        """
        Đổi góc điều khiển tương đối từ ZERO.
        command_deg = 0 nghĩa là đang ở mốc ZERO gần nhất.
        """
        self.command_deg = float(command_deg)
        self.state.set_counts(deg_to_counts(self.command_deg))

    def capture_raw_baseline(self, reason: str = '') -> bool:
        """
        Đọc status.position hiện tại làm baseline tính delta.
        Không đổi góc RViz ở đây.
        """
        st = self.motor.get_status(quiet=True)

        if st is None:
            self.log(f'⚠ Không đọc được raw baseline. reason={reason}')
            return False

        self.last_raw_counts = st.position
        self.log(f'RAW baseline set: {self.last_raw_counts} counts | reason={reason}')
        return True

    def update_rviz_by_raw_delta(self, raw_counts: int):
        """
        Cập nhật RViz bằng delta encoder/status.position.

        Không bỏ feedback đầu tiên, vì feedback đầu tiên có thể đã chứa
        một phần chuyển động thật của motor.
        """
        raw_counts = int(raw_counts)

        if self.last_raw_counts is None:
            self.last_raw_counts = raw_counts
            self.publish_joint_state()
            return

        delta_counts = raw_counts - int(self.last_raw_counts)
        self.last_raw_counts = raw_counts

        delta_deg = counts_to_deg(delta_counts)

        self.current_motor_deg += delta_deg
        self.command_deg += delta_deg

        self.state.set_counts(deg_to_counts(self.command_deg))

        self.feedback_seen = True
        self.publish_joint_state()

    # ============================================================
    # Helpers
    # ============================================================

    def log(self, text: str):
        print(text)
        self.log_queue.put(str(text))

    def run_motor_task(self, title: str, func):
        if self.busy:
            messagebox.showwarning('Motor đang chạy', 'Đợi lệnh hiện tại chạy xong đã.')
            return

        def worker():
            self.busy = True
            self.log(f'\n=== {title} ===')

            try:
                with self.motor_lock:
                    func()

            except Exception as exc:
                self.log(f'Lỗi: {exc}')

            finally:
                self.busy = False

        threading.Thread(target=worker, daemon=True).start()

    def auto_enable(self, reason: str):
        self.motor.enable_position_mode(self.j, self.a, self.v, reason=reason)

    def get_float_from_entry(self, entry: ttk.Entry, name: str) -> float:
        text = entry.get().strip()

        if not text:
            raise ValueError(f'Chưa nhập {name}')

        return float(text)

    def begin_motion_tracking(self, reason: str):
        """
        Gọi trước mỗi lệnh quay.

        Lấy raw baseline sau khi enable.
        Không bỏ feedback đầu tiên vì có thể gây hụt góc.
        """
        self.capture_raw_baseline(reason=reason)
        self.feedback_seen = False

    def finish_motion(self, fallback_visual_deg: float, fallback_command_deg: float):
        """
        Sau khi motor dừng:
        - Nếu có feedback live, giữ góc đã update bằng delta.
        - Nếu không có feedback, dùng fallback dự đoán.
        """
        if self.feedback_seen:
            self.set_visual_deg(self.current_motor_deg, publish_now=True)
            self.set_command_deg(self.command_deg)
            self.log(
                f'Giữ feedback cuối | RViz={self.current_motor_deg:.6f} deg, '
                f'Command={self.command_deg:.6f} deg'
            )
        else:
            self.set_visual_deg(fallback_visual_deg, publish_now=True)
            self.set_command_deg(fallback_command_deg)
            self.log(
                f'Không có feedback live | fallback RViz={fallback_visual_deg:.6f} deg, '
                f'Command={fallback_command_deg:.6f} deg'
            )

        self.publish_joint_state()

    # ============================================================
    # Button callbacks
    # ============================================================

    def on_move_abs(self):
        def task():
            target_command_deg = self.get_float_from_entry(self.abs_entry, 'góc tuyệt đối')
            self.log(f'Quay tới góc tuyệt đối từ ZERO: {target_command_deg:.3f} deg')

            before_visual_deg = self.current_motor_deg
            before_command_deg = self.command_deg

            delta_command_deg = target_command_deg - before_command_deg
            fallback_visual_deg = before_visual_deg + delta_command_deg

            self.set_command_deg(before_command_deg)

            self.auto_enable('move abs GUI')
            self.begin_motion_tracking(reason='after enable before MOVE ABS')

            self.motor.move_to_deg(
                target_command_deg,
                self.current_delta,
                self.move_timeout,
                self.state
            )

            self.finish_motion(
                fallback_visual_deg=fallback_visual_deg,
                fallback_command_deg=target_command_deg
            )

            self.log(
                f'MOVE ABS done | RViz={self.current_motor_deg:.6f} deg, '
                f'Command={self.command_deg:.6f} deg'
            )

        self.run_motor_task('MOVE ABS', task)

    def on_move_add(self):
        def task():
            delta_deg = self.get_float_from_entry(self.add_entry, 'góc add')
            self.log(f'Quay thêm: {delta_deg:.3f} deg')

            before_visual_deg = self.current_motor_deg
            before_command_deg = self.command_deg

            fallback_visual_deg = before_visual_deg + delta_deg
            fallback_command_deg = before_command_deg + delta_deg

            self.set_command_deg(before_command_deg)

            self.auto_enable('move add GUI')
            self.begin_motion_tracking(reason='after enable before MOVE ADD')

            self.motor.add_deg(
                delta_deg,
                self.current_delta,
                self.move_timeout,
                self.state
            )

            self.finish_motion(
                fallback_visual_deg=fallback_visual_deg,
                fallback_command_deg=fallback_command_deg
            )

            self.log(
                f'MOVE ADD done | RViz={self.current_motor_deg:.6f} deg, '
                f'Command={self.command_deg:.6f} deg'
            )

        self.run_motor_task('MOVE ADD', task)

    def on_zero(self):
        def task():
            self.log('ZERO HERE: lấy vị trí hiện tại làm mốc 0 mới')

            self.feedback_seen = False

            self.auto_enable('zero GUI')
            self.motor.zero(self.state)

            # ZERO chỉ reset command về 0.
            # Tuyệt đối không đổi current_motor_deg về 0.
            self.zero_visual_deg = self.current_motor_deg
            self.set_command_deg(0.0)

            st = self.motor.get_status(quiet=True)

            if st is not None:
                self.zero_raw_counts = st.position
                self.last_raw_counts = st.position
                self.state.set_zero_offset(st.position)
                self.log(f'ZERO raw baseline = {st.position} counts')
            else:
                self.zero_raw_counts = None
                self.last_raw_counts = None
                self.state.set_zero_offset(0)
                self.log('⚠ Không đọc được status sau ZERO. Vẫn giữ mô phỏng tại tư thế hiện tại.')

            self.set_visual_deg(self.zero_visual_deg, publish_now=True)

            self.log(
                f'ZERO xong | RViz vẫn giữ {self.current_motor_deg:.6f} deg, '
                f'Command=0.000000 deg'
            )

        self.run_motor_task('ZERO HERE', task)

    def on_home(self):
        def task():
            self.log('HOME ZERO: quay về đúng tư thế lúc bấm ZERO gần nhất')

            before_visual_deg = self.current_motor_deg
            before_command_deg = self.command_deg

            target_command_deg = 0.0
            delta_command_deg = target_command_deg - before_command_deg

            fallback_visual_deg = before_visual_deg + delta_command_deg
            fallback_command_deg = 0.0

            self.log(
                f'Góc hiện tại trước HOME | RViz={before_visual_deg:.6f} deg, '
                f'Command={before_command_deg:.6f} deg'
            )
            self.log(f'Tư thế ZERO đã lưu      | zero_visual_deg={self.zero_visual_deg:.6f} deg')

            self.set_command_deg(before_command_deg)

            self.auto_enable('home zero GUI')
            self.begin_motion_tracking(reason='after enable before HOME ZERO')

            self.motor.move_to_deg(
                0.0,
                self.current_delta,
                self.move_timeout,
                self.state
            )

            self.finish_motion(
                fallback_visual_deg=fallback_visual_deg,
                fallback_command_deg=fallback_command_deg
            )

            # Nếu HOME đã gần về command 0 thì ép visual đúng về tư thế ZERO đã lưu.
            if abs(self.command_deg) <= 1.5:
                self.set_command_deg(0.0)
                self.set_visual_deg(self.zero_visual_deg, publish_now=True)

            self.log(
                f'HOME ZERO done | RViz={self.current_motor_deg:.6f} deg, '
                f'Command={self.command_deg:.6f} deg'
            )

        self.run_motor_task('HOME ZERO', task)

    def on_sync_raw(self):
        def task():
            self.capture_raw_baseline(reason='manual SYNC RAW')
            self.log(
                f'SYNC RAW done | RViz vẫn giữ {self.current_motor_deg:.6f} deg, '
                f'Command={self.command_deg:.6f} deg'
            )

        self.run_motor_task('SYNC RAW', task)

    def on_where(self):
        self.log('\n--- WHERE ---')
        self.log(f'current_motor_deg : {self.current_motor_deg:.9f}')
        self.log(f'command_deg       : {self.command_deg:.9f}')
        self.log(f'zero_visual_deg   : {self.zero_visual_deg:.9f}')
        self.log(f'estimated_counts  : {self.state.estimated_counts}')
        self.log(f'estimated_deg     : {self.state.estimated_deg:.9f}')
        self.log(f'zero_raw_counts   : {self.zero_raw_counts}')
        self.log(f'last_raw_counts   : {self.last_raw_counts}')
        self.log(f'feedback_seen     : {self.feedback_seen}')
        self.log('-------------')

    def on_status(self):
        def task():
            st = self.motor.get_status()

            if st is not None:
                # STATUS chỉ cập nhật raw baseline.
                # Không ép mô phỏng theo absolute raw position.
                self.last_raw_counts = st.position
                self.log(f'STATUS raw position = {st.position} counts')
                self.log(
                    f'RViz giữ nguyên = {self.current_motor_deg:.6f} deg | '
                    f'Command={self.command_deg:.6f} deg'
                )

        self.run_motor_task('STATUS', task)

    def on_stop(self):
        def task():
            self.motor.stop()
            self.log('STOP sent.')
            self.publish_joint_state()

        self.run_motor_task('STOP', task)

    def on_enable(self):
        def task():
            self.auto_enable('enable GUI')
            self.log('Motor enabled.')

        self.run_motor_task('ENABLE', task)

    def on_clear(self):
        def task():
            self.motor.clear_fault()
            self.log('Fault cleared.')

        self.run_motor_task('CLEAR FAULT', task)

    def on_set_profile(self):
        def task():
            self.j = int(self.j_entry.get().strip())
            self.a = int(self.a_entry.get().strip())
            self.v = int(self.v_entry.get().strip())

            self.motor.p.send(CMD_J_POS, self.j)
            self.motor.p.send(CMD_A_POS, self.a)
            self.motor.p.send(CMD_V_POS, self.v)

            self.log(f'Set profile: J={self.j}, A={self.a}, V={self.v}')

        self.run_motor_task('SET PROFILE', task)

    def on_close(self):
        self.running = False

        try:
            self.protocol.send(CMD_STOP_POS, verbose=True)

            if self.disable_on_exit:
                self.protocol.send(CMD_DISABLE, verbose=True)

        except Exception:
            pass

        try:
            self.ser.close()
        except Exception:
            pass

        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self):
        self.root.mainloop()


def main(args=None):
    rclpy.init(args=args)
    node = ArmMotorRvizNode()

    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()