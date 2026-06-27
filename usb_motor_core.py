#!/usr/bin/env python3
"""
Clean terminal tool for USB/RS485 motor position control.

Main behavior:
- Motor ID default: 3
- Auto enable + position mode at startup
- Auto re-enable before move/zero/home/iqmon
- `zero` sets motor zero and software zero
- `deg <angle>` = software absolute target from zero
- `add <angle>` = relative move from current software estimate
- If RX/status feedback fails, still sends RAW relative motion command
"""

import argparse
import glob
import struct
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import serial
from serial.tools import list_ports


# ============================================================
# CONFIG
# ============================================================

DEFAULT_PORT = "auto"
DEFAULT_BAUDRATE = 115200
DEFAULT_MOTOR_ID = 2

SERIAL_TIMEOUT = 0.02
FRAME_TIMEOUT = 2.0
QUERY_RETRIES = 3

ENCODER_CPR = 65536
GEAR_RATIO = (1 + 38 / 17) * (1 + 38 / 11) * (1 + 38 / 11)
# Empirical calibration from measured overshoot.
COUNT_CALIBRATION_SCALE = 0.965473434324769
COUNTS_PER_OUTPUT_REV = ENCODER_CPR * GEAR_RATIO * COUNT_CALIBRATION_SCALE

# Normal move profile
DEFAULT_J = 10
DEFAULT_A = 50
DEFAULT_V = 500

# Home profile: slower, safer
DEFAULT_HOME_J = 2
DEFAULT_HOME_A = 10
DEFAULT_HOME_V = 20
DEFAULT_HOME_DIR_DEG = -180.0
DEFAULT_HOME_TIMEOUT = 15.0

# Current protection
DEFAULT_CURRENT_DELTA = 2000.0  # mA
DEFAULT_MOVE_TIMEOUT = 10.0     # seconds
DEFAULT_POLL_INTERVAL = 0.03    # seconds
DEFAULT_ZERO_WAIT = 0.3
DEFAULT_POS_TOLERANCE_COUNTS = 500

# Runtime behavior
DEFAULT_AUTO_ENABLE_ON_START = True
DEFAULT_AUTO_ENABLE_BEFORE_ACTION = True
DEFAULT_RAW_FALLBACK_WHEN_NO_FEEDBACK = True


# ============================================================
# MOTOR COMMANDS
# ============================================================

CMD_ENABLE = 105
CMD_DISABLE = 106
CMD_CLEAR_FAULT = 107

CMD_START_POS = 150
CMD_STOP_POS = 151
CMD_J_POS = 152
CMD_A_POS = 153
CMD_V_POS = 154
CMD_S_POS = 155
CMD_SET_REL_POS = 156
CMD_SET_ABS_POS = 157
CMD_ZERO_POS = 160

Q_GET_STATUS = 400
Q_GET_POSITION_STATUS = 410


# ============================================================
# UNIT CONVERSION
# ============================================================

def deg_to_counts(deg: float) -> int:
    return int(round(float(deg) / 360.0 * COUNTS_PER_OUTPUT_REV))


def counts_to_deg(counts: int) -> float:
    return float(counts) * 360.0 / COUNTS_PER_OUTPUT_REV


# ============================================================
# DATA TYPES
# ============================================================

@dataclass
class Status:
    state: int
    fault: int
    fault_param: int
    position: int
    velocity: int
    iq: int
    reached: int

    @property
    def angle(self) -> float:
        return counts_to_deg(self.position)

    @property
    def iq_abs(self) -> int:
        return abs(self.iq)


@dataclass
class PositionStatus:
    target: int
    max_v: int
    max_a: int
    max_j: int
    kp: int
    ki: int
    kd: int
    position: int

    @property
    def angle(self) -> float:
        return counts_to_deg(self.position)


@dataclass
class RuntimeState:
    estimated_counts: int = 0
    zero_offset_counts: int = 0

    @property
    def estimated_deg(self) -> float:
        return counts_to_deg(self.estimated_counts)

    @property
    def zero_offset_deg(self) -> float:
        return counts_to_deg(self.zero_offset_counts)

    def set_counts(self, counts: int) -> None:
        self.estimated_counts = int(counts)

    def add_counts(self, delta_counts: int) -> None:
        self.estimated_counts += int(delta_counts)

    def set_zero_offset(self, counts: int) -> None:
        self.zero_offset_counts = int(counts)

    def relative_counts(self, raw_counts: int) -> int:
        return int(raw_counts) - self.zero_offset_counts

    def relative_deg(self, raw_counts: int) -> float:
        return counts_to_deg(self.relative_counts(raw_counts))


# ============================================================
# SERIAL HELPERS
# ============================================================

def list_serial_ports() -> None:
    print("\n--- SERIAL PORTS ---")
    ports = list(list_ports.comports())

    if not ports:
        print("Không thấy cổng serial.")

    for port in ports:
        print(f"{port.device} | {port.description}")

    print("--------------------\n")


def auto_find_port() -> Optional[str]:
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))

    if not ports:
        return None

    if len(ports) > 1:
        print("Tìm thấy nhiều cổng USB:")
        for index, port in enumerate(ports):
            print(f"  [{index}] {port}")
        print(f"Tự chọn: {ports[0]}")

    return ports[0]


def open_serial(port: str, baudrate: int) -> serial.Serial:
    ser = serial.Serial(
        port=port,
        baudrate=baudrate,
        timeout=SERIAL_TIMEOUT,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        xonxoff=False,
        rtscts=False,
        dsrdtr=False,
    )

    time.sleep(0.3)
    ser.reset_input_buffer()
    ser.reset_output_buffer()
    return ser


# ============================================================
# PROTOCOL
# ============================================================

class MotorProtocol:
    HEADER = 0xFE
    FOOTER = 0xFD
    ACK_TYPE = 7
    DEBUG_TYPE = 1

    def __init__(self, ser: serial.Serial, motor_id: int, wait_ack: bool = False):
        self.ser = ser
        self.motor_id = motor_id
        self.wait_ack = wait_ack

    @staticmethod
    def checksum(addr: int, length: int, type_hi: int, type_lo: int, data: bytes) -> int:
        return (MotorProtocol.HEADER + addr + length + type_hi + type_lo + sum(data)) & 0xFF

    def build_packet(self, cmd_type: int, data: Optional[int] = None) -> bytes:
        type_hi = (cmd_type >> 8) & 0xFF
        type_lo = cmd_type & 0xFF
        payload = b"" if data is None else struct.pack(">i", int(data))
        length = len(payload)
        cs = self.checksum(self.motor_id, length, type_hi, type_lo, payload)
        return bytes([self.HEADER, self.motor_id, length, type_hi, type_lo]) + payload + bytes([cs, self.FOOTER])

    def send(self, cmd_type: int, data: Optional[int] = None, *, wait_ack: Optional[bool] = None, verbose: bool = True) -> bool:
        use_ack = self.wait_ack if wait_ack is None else wait_ack
        packet = self.build_packet(cmd_type, data)

        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

        if verbose:
            if data is None:
                print(f"TX cmd={cmd_type}: {packet.hex(' ').upper()}")
            else:
                print(f"TX cmd={cmd_type}, data={data}: {packet.hex(' ').upper()}")

        self.ser.write(packet)
        self.ser.flush()

        if not use_ack:
            time.sleep(0.03)
            return True

        return self._wait_for_ack(cmd_type, verbose=verbose)

    def query(self, query_type: int, expected_len: int, *, verbose: bool = True) -> Optional[bytes]:
        for attempt in range(1, QUERY_RETRIES + 1):
            if verbose:
                print(f"\nQuery {query_type}, attempt {attempt}/{QUERY_RETRIES}")

            data = self._query_once(query_type, expected_len, verbose=verbose)
            if data is not None:
                return data

            time.sleep(0.1)

        if verbose:
            print(f"Không nhận được query {query_type} hợp lệ.")
        return None

    def _query_once(self, query_type: int, expected_len: int, *, verbose: bool) -> Optional[bytes]:
        packet = self.build_packet(query_type)

        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

        if verbose:
            print(f"TX query {query_type}: {packet.hex(' ').upper()}")

        self.ser.write(packet)
        self.ser.flush()

        deadline = time.monotonic() + FRAME_TIMEOUT
        while time.monotonic() < deadline:
            frame = self._read_frame(timeout=max(0.05, deadline - time.monotonic()))

            if frame is None:
                break

            if verbose:
                self._print_frame(frame)

            if frame["addr"] != self.motor_id:
                continue

            if frame["type"] == self.DEBUG_TYPE:
                if verbose:
                    print(f"Bỏ qua debug frame: {self._debug_text(frame)}")
                continue

            if frame["type"] != query_type:
                if verbose:
                    print(f"Bỏ qua frame sai type: {frame['type']} != {query_type}")
                continue

            if frame["length"] != expected_len:
                if verbose:
                    print(f"Bỏ qua frame sai length: {frame['length']} != {expected_len}")
                continue

            return frame["data"]

        return None

    def _wait_for_ack(self, cmd_type: int, *, verbose: bool) -> bool:
        deadline = time.monotonic() + FRAME_TIMEOUT

        while time.monotonic() < deadline:
            frame = self._read_frame(timeout=max(0.05, deadline - time.monotonic()))

            if frame is None:
                break

            if verbose:
                self._print_frame(frame)

            if frame["addr"] != self.motor_id:
                continue

            if frame["type"] == self.DEBUG_TYPE:
                if verbose:
                    print(f"Bỏ qua debug frame: {self._debug_text(frame)}")
                continue

            if frame["type"] != self.ACK_TYPE:
                if verbose:
                    print(f"Bỏ qua frame không phải ACK: type={frame['type']}")
                continue

            if frame["length"] != 3:
                if verbose:
                    print(f"Bỏ qua ACK sai length: {frame['length']}")
                continue

            echoed = (frame["data"][0] << 8) | frame["data"][1]
            result = frame["data"][2]

            if echoed != cmd_type:
                if verbose:
                    print(f"Bỏ qua ACK sai echoed cmd: {echoed} != {cmd_type}")
                continue

            if result == 0:
                if verbose:
                    print(f"ACK OK cmd {cmd_type}")
                return True

            if verbose:
                print(f"ACK REJECTED cmd {cmd_type}")
            return False

        if verbose:
            print(f"ACK timeout cmd {cmd_type}")
        return False

    def _read_exactly(self, size: int, deadline: float) -> Optional[bytes]:
        data = bytearray()

        while len(data) < size and time.monotonic() < deadline:
            chunk = self.ser.read(size - len(data))
            if chunk:
                data.extend(chunk)

        return bytes(data) if len(data) == size else None

    def _read_frame(self, timeout: float = FRAME_TIMEOUT) -> Optional[dict]:
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            byte = self.ser.read(1)
            if not byte or byte[0] != self.HEADER:
                continue

            fixed = self._read_exactly(4, deadline)
            if fixed is None:
                continue

            addr = fixed[0]
            length = fixed[1]
            type_hi = fixed[2]
            type_lo = fixed[3]
            msg_type = (type_hi << 8) | type_lo

            payload = self._read_exactly(length, deadline)
            tail = self._read_exactly(2, deadline)
            if payload is None or tail is None:
                continue

            recv_cs, footer = tail[0], tail[1]
            if footer != self.FOOTER:
                continue

            expected_cs = self.checksum(addr, length, type_hi, type_lo, payload)
            if recv_cs != expected_cs:
                print(f"Checksum sai: recv={recv_cs:02X}, expected={expected_cs:02X}")
                continue

            return {
                "addr": addr,
                "type": msg_type,
                "length": length,
                "data": payload,
                "checksum": recv_cs,
            }

        return None

    @staticmethod
    def _debug_text(frame: dict) -> str:
        try:
            return frame["data"].rstrip(b"\x00").decode(errors="ignore")
        except Exception:
            return frame["data"].hex(" ").upper()

    @staticmethod
    def _print_frame(frame: dict) -> None:
        print(
            f"RX FRAME: addr={frame['addr']}, "
            f"type={frame['type']}, "
            f"len={frame['length']}, "
            f"data={frame['data'].hex(' ').upper()}"
        )


# ============================================================
# MOTOR CONTROL
# ============================================================

class MotorController:
    def __init__(self, protocol: MotorProtocol):
        self.p = protocol

    # ---------- basic commands ----------

    def clear_fault(self) -> None:
        print("\n=== CLEAR FAULT ===")
        self.p.send(CMD_CLEAR_FAULT)

    def enable_position_mode(self, j: int, a: int, v: int, *, reason: str = "") -> None:
        print("\n=== ENABLE + POSITION MODE ===")
        if reason:
            print(f"Lý do: {reason}")

        self.p.send(CMD_CLEAR_FAULT)
        self.p.send(CMD_ENABLE)
        self.p.send(CMD_START_POS)
        self.set_profile(j, a, v, title=False)
        print(f"✅ Motor ready | J={j}, A={a}, V={v}")

    def set_profile(self, j: int, a: int, v: int, *, title: bool = True) -> None:
        if title:
            print("\n=== SET PROFILE ===")
        print(f"J={j}, A={a}, V={v}")
        self.p.send(CMD_J_POS, j)
        self.p.send(CMD_A_POS, a)
        self.p.send(CMD_V_POS, v)

    def stop(self) -> None:
        print("\n=== STOP ===")
        self.p.send(CMD_STOP_POS)

    def disable(self) -> None:
        print("\n=== DISABLE ===")
        self.p.send(CMD_DISABLE)

    def zero(self, state: RuntimeState) -> None:
        print("\n=== ZERO ===")
        before = self.get_status(quiet=True)
        if before is not None:
            state.set_zero_offset(before.position)
            print(f"Zero offset    : {before.position} counts = {before.angle:.9f} deg")
        else:
            state.set_zero_offset(0)
            print("⚠ Không đọc được status trước ZERO, zero offset sẽ tạm lấy 0 counts.")
        self.p.send(CMD_ZERO_POS)
        time.sleep(DEFAULT_ZERO_WAIT)
        state.set_counts(0)
        print("✅ Motor zero + software zero = 0 deg")

    # ---------- read feedback ----------

    def get_status(self, *, quiet: bool = False) -> Optional[Status]:
        data = self.p.query(Q_GET_STATUS, expected_len=19, verbose=not quiet)
        if data is None:
            return None

        status = Status(
            state=data[0],
            fault=data[1],
            fault_param=struct.unpack(">i", data[2:6])[0],
            position=struct.unpack(">i", data[6:10])[0],
            velocity=struct.unpack(">i", data[10:14])[0],
            iq=struct.unpack(">i", data[14:18])[0],
            reached=data[18],
        )

        if not quiet:
            self.print_status(status)
        return status

    def get_position_status(self, *, quiet: bool = False) -> Optional[PositionStatus]:
        data = self.p.query(Q_GET_POSITION_STATUS, expected_len=26, verbose=not quiet)
        if data is None:
            return None

        pos = PositionStatus(
            target=struct.unpack(">i", data[0:4])[0],
            max_v=struct.unpack(">i", data[4:8])[0],
            max_a=struct.unpack(">i", data[8:12])[0],
            max_j=struct.unpack(">i", data[12:16])[0],
            kp=struct.unpack(">h", data[16:18])[0],
            ki=struct.unpack(">h", data[18:20])[0],
            kd=struct.unpack(">h", data[20:22])[0],
            position=struct.unpack(">i", data[22:26])[0],
        )

        if not quiet:
            self.print_position_status(pos)
        return pos

    @staticmethod
    def print_status(st: Status) -> None:
        print("\n--- STATUS 400 ---")
        print(f"state      : {st.state}")
        print(f"fault      : {st.fault}")
        print(f"faultParam : {st.fault_param}")
        print(f"position   : {st.position} counts")
        print(f"angle      : {st.angle:.9f} deg")
        print(f"velocity   : {st.velocity} counts/s")
        print(f"iQ         : {st.iq} mA")
        print(f"|iQ|       : {st.iq_abs} mA")
        print(f"reached    : {st.reached}")
        print("------------------\n")

    @staticmethod
    def print_position_status(pos: PositionStatus) -> None:
        print("\n--- POSITION STATUS 410 ---")
        print(f"target   : {pos.target} counts")
        print(f"maxV     : {pos.max_v}")
        print(f"maxA     : {pos.max_a}")
        print(f"maxJ     : {pos.max_j}")
        print(f"kp       : {pos.kp}")
        print(f"ki       : {pos.ki}")
        print(f"kd       : {pos.kd}")
        print(f"position : {pos.position} counts")
        print(f"angle    : {pos.angle:.9f} deg")
        print("---------------------------\n")

    # ---------- raw move commands ----------

    def move_abs_raw(self, target_counts: int) -> None:
        print("\n=== MOVE ABS RAW ===")
        print(f"target_counts : {target_counts}")
        print(f"target_deg    : {counts_to_deg(target_counts):.9f}")
        self.p.send(CMD_S_POS, target_counts)
        self.p.send(CMD_SET_ABS_POS)

    def move_rel_raw(self, delta_counts: int) -> None:
        print("\n=== MOVE REL RAW ===")
        print(f"delta_counts : {delta_counts}")
        print(f"delta_deg    : {counts_to_deg(delta_counts):.9f}")
        self.p.send(CMD_S_POS, delta_counts)
        self.p.send(CMD_SET_REL_POS)

    # ---------- safe/soft moves ----------

    def move_to_deg(self, target_deg: float, current_delta: float, timeout: Optional[float], state: RuntimeState) -> None:
        """
        User-facing absolute move.
        Internally sends REL delta to avoid firmware ABS target glitches.
        """
        target_counts = deg_to_counts(target_deg)
        before_counts = state.estimated_counts
        delta_counts = target_counts - before_counts

        print("\n########################################")
        print("DEG: software absolute -> relative packet")
        print("########################################")
        print(f"Software before : {before_counts} counts = {counts_to_deg(before_counts):.9f} deg")
        print(f"Target          : {target_deg} deg = {target_counts} counts")
        print(f"Delta           : {delta_counts} counts = {counts_to_deg(delta_counts):.9f} deg")

        if abs(delta_counts) <= 1:
            print("✅ Đã ở đúng target theo software estimate, không cần quay.")
            return

        self._move_relative_with_optional_feedback(
            delta_counts,
            target_counts,
            current_delta,
            timeout,
            state,
            desired_target_deg=target_deg,
        )

    def add_deg(self, delta_deg: float, current_delta: float, timeout: Optional[float], state: RuntimeState) -> None:
        delta_counts = deg_to_counts(delta_deg)
        target_counts = state.estimated_counts + delta_counts

        print("\n########################################")
        print("ADD: relative move")
        print("########################################")
        print(f"Software before : {state.estimated_counts} counts = {state.estimated_deg:.9f} deg")
        print(f"Add             : {delta_deg} deg = {delta_counts} counts")
        print(f"Target estimate : {target_counts} counts = {counts_to_deg(target_counts):.9f} deg")

        if abs(delta_counts) <= 1:
            print("✅ Delta quá nhỏ, không cần quay.")
            return

        self._move_relative_with_optional_feedback(delta_counts, target_counts, current_delta, timeout, state)

    def _move_relative_with_optional_feedback(
        self,
        delta_counts: int,
        target_counts: int,
        current_delta: float,
        timeout: Optional[float],
        state: RuntimeState,
        desired_target_deg: Optional[float] = None,
    ) -> None:
        print("\nĐọc baseline |iQ| trước khi quay...")
        base_iq = self._read_iq_baseline(samples=5)

        if base_iq is None:
            print("Không đọc được RX/status/iQ.")
            if DEFAULT_RAW_FALLBACK_WHEN_NO_FEEDBACK:
                print("⚠ Fallback RAW REL: vẫn quay, nhưng không có bảo vệ dòng.")
                self.move_rel_raw(delta_counts)
                state.set_counts(target_counts)
                print(f"Software estimated = {state.estimated_counts} counts = {state.estimated_deg:.9f} deg")
            else:
                print("Không quay vì đang yêu cầu feedback bắt buộc.")
            return

        print(f"Baseline |iQ|     : {base_iq:.1f} mA")
        print(f"Current threshold : +{current_delta} mA")
        if timeout is None:
            print("Timeout           : disabled")
        else:
            print(f"Timeout           : {timeout}s")

        self.move_rel_raw(delta_counts)
        result, final_status = self._monitor_move(
            target_counts=target_counts,
            base_iq=base_iq,
            current_delta=current_delta,
            timeout=timeout,
            use_target_check=True,
            state=state,
        )

        if result == "current_spike":
            state.set_counts(0)
            print("Software estimated = 0 deg vì vừa STOP + ZERO theo bảo vệ dòng.")
            return

        if final_status is not None:
            actual_counts = state.relative_counts(final_status.position)
            state.set_counts(actual_counts)
            error_counts = actual_counts - target_counts
            print("\n--- FINAL ERROR ---")
            print(f"target_counts : {target_counts}")
            print(f"zero_offset   : {state.zero_offset_counts} counts = {state.zero_offset_deg:.9f} deg")
            print(f"actual_raw    : {final_status.position}")
            print(f"actual_counts : {actual_counts}")
            print(f"error_counts  : {error_counts}")
            target_deg_display = desired_target_deg if desired_target_deg is not None else counts_to_deg(target_counts)
            print(f"target_deg    : {target_deg_display:.9f}")
            print(f"actual_raw_deg: {final_status.angle:.9f}")
            print(f"actual_deg    : {state.relative_deg(final_status.position):.9f}")
            print(f"error_deg     : {counts_to_deg(error_counts):.9f}")
            print("-------------------\n")
        else:
            state.set_counts(target_counts)
            print(f"Software estimated = {state.estimated_counts} counts = {state.estimated_deg:.9f} deg")

    # ---------- current protection ----------

    def _read_iq_baseline(self, samples: int = 5) -> Optional[float]:
        values = []

        for _ in range(samples):
            st = self.get_status(quiet=True)
            if st is not None:
                values.append(st.iq_abs)
            time.sleep(0.05)

        return sum(values) / len(values) if values else None

    def _monitor_move(
        self,
        target_counts: Optional[int],
        base_iq: float,
        current_delta: float,
        timeout: Optional[float],
        *,
        use_target_check: bool,
        state: Optional[RuntimeState] = None,
    ) -> Tuple[str, Optional[Status]]:
        start = time.monotonic()
        last_status = None

        while True:
            st = self.get_status(quiet=True)
            if st is None:
                time.sleep(DEFAULT_POLL_INTERVAL)
                continue

            last_status = st
            delta_iq = st.iq_abs - base_iq
            error_counts = st.position - target_counts if target_counts is not None else 0

            self._print_live_status(st, delta_iq, error_counts, target_counts)

            if delta_iq >= current_delta:
                self._stop_and_zero_by_current_spike(st, base_iq, delta_iq, state)
                return "current_spike", st

            elapsed = time.monotonic() - start
            if use_target_check and elapsed > 0.2:
                if st.reached == 1:
                    print("\n✅ Motor báo đã tới vị trí.")
                    return "reached", st

                if target_counts is not None and abs(error_counts) <= DEFAULT_POS_TOLERANCE_COUNTS:
                    print("\n✅ Motor nằm trong sai số cho phép.")
                    return "tolerance", st

            if timeout is not None and elapsed >= timeout:
                print("\nTimeout khi đang quay. Gửi STOP_POS để dừng an toàn.")
                self.stop()
                return "timeout", last_status

            time.sleep(DEFAULT_POLL_INTERVAL)

    @staticmethod
    def _print_live_status(st: Status, delta_iq: float, error_counts: int, target_counts: Optional[int]) -> None:
        return

    def _stop_and_zero_by_current_spike(
        self,
        st: Status,
        base_iq: float,
        delta_iq: float,
        state: Optional[RuntimeState] = None,
    ) -> None:
        print("\n\n========================================")
        print("⚠ PHÁT HIỆN TĂNG DÒNG / GẶP VẬT CẢN")
        print("========================================")
        print(f"|iQ| baseline : {base_iq:.1f} mA")
        print(f"|iQ| hiện tại : {st.iq_abs} mA")
        print(f"delta_iQ      : {delta_iq:.1f} mA")
        print(f"position      : {st.position} counts")
        print(f"angle         : {st.angle:.6f} deg")
        print(f"velocity      : {st.velocity} counts/s")
        print(f"fault         : {st.fault}")

        # Theo protocol, ZeroPos 160 là lệnh của chế độ vị trí.
        # Vì vậy sau khi STOP_POS, cần bật lại driver + StartPos rồi mới ZERO_POS.
        print("=> STOP_POS 151")
        self.p.send(CMD_STOP_POS)
        time.sleep(0.15)

        print("=> CLEAR_FAULT 107")
        self.p.send(CMD_CLEAR_FAULT)
        time.sleep(0.05)

        print("=> ENABLE 105")
        self.p.send(CMD_ENABLE)
        time.sleep(0.05)

        print("=> START_POS 150")
        self.p.send(CMD_START_POS)
        time.sleep(0.10)

        print("=> ZERO_POS 160")
        zero_ok = self.p.send(CMD_ZERO_POS)
        time.sleep(DEFAULT_ZERO_WAIT)

        check = self.get_status(quiet=True)
        if check is not None:
            zero_reference_counts = check.position
            if state is not None:
                state.set_zero_offset(zero_reference_counts)

            print("\n--- CHECK AFTER ZERO ---")
            print(f"zero_cmd_ok : {zero_ok}")
            print(f"state       : {check.state}")
            print(f"fault       : {check.fault}")
            print(f"position    : {check.position} counts")
            print(f"relative    : {check.position - zero_reference_counts} counts")
            print(f"angle       : {check.angle:.9f} deg")
            print(f"relative_deg: {counts_to_deg(check.position - zero_reference_counts):.9f} deg")
            print(f"velocity    : {check.velocity} counts/s")
            print(f"iQ          : {check.iq} mA")
            print(f"reached     : {check.reached}")
            print("------------------------")

            if abs(check.position) <= DEFAULT_POS_TOLERANCE_COUNTS:
                print("✅ ZeroPos OK: position đã về gần 0 counts.")
            else:
                print("⚠ ZeroPos chưa về 0 counts.")
                print("   Chạy lại bằng --wait-ack để kiểm tra cmd 160 OK hay Rejected.")
        else:
            print("⚠ Không đọc được status sau ZERO_POS để xác nhận 0 counts.")

        # Dừng lại sau khi đã zero xong để giữ hành vi an toàn như code gốc.
        print("=> STOP_POS 151 sau ZERO")
        self.p.send(CMD_STOP_POS)
        time.sleep(0.1)

        print("✅ Đã xử lý tăng dòng và gửi ZERO_POS theo đúng chế độ vị trí.")
        print("========================================\n")

    # ---------- tests / home ----------

    def iq_monitor(self, duration: float) -> None:
        print("\n=== IQ MONITOR ===")
        print("Cản nhẹ motor để xem |iQ| tăng bao nhiêu.")

        start = time.monotonic()
        while time.monotonic() - start < duration:
            st = self.get_status(quiet=True)
            if st is None:
                time.sleep(0.1)
                continue

            print(
                f"\r|iQ|={st.iq_abs} mA | raw_iQ={st.iq} mA | "
                f"pos={st.position} | angle={st.angle:.3f} | "
                f"vel={st.velocity} | fault={st.fault}",
                end="",
                flush=True,
            )
            time.sleep(0.1)

        print("\nDone.")

    def home_by_current(self, direction_deg: float, current_delta: float, timeout: float, state: RuntimeState) -> None:
        print("\n########################################")
        print("HOME: quay tìm mốc, tăng dòng -> STOP -> ZERO")
        print("########################################")

        self.enable_position_mode(DEFAULT_HOME_J, DEFAULT_HOME_A, DEFAULT_HOME_V, reason="home")

        print("\nĐọc baseline |iQ| trước khi home...")
        base_iq = self._read_iq_baseline(samples=5)
        if base_iq is None:
            print("Không đọc được baseline iQ. Không cho motor quay home.")
            return

        print(f"Home direction    : {direction_deg} deg")
        print(f"Baseline |iQ|     : {base_iq:.1f} mA")
        print(f"Current threshold : +{current_delta} mA")
        print(f"Timeout           : {timeout}s")
        print(f"Home profile      : J={DEFAULT_HOME_J}, A={DEFAULT_HOME_A}, V={DEFAULT_HOME_V}")

        self.move_rel_raw(deg_to_counts(direction_deg))
        result, _ = self._monitor_move(
            target_counts=None,
            base_iq=base_iq,
            current_delta=current_delta,
            timeout=timeout,
            use_target_check=False,
            state=state,
        )

        if result == "current_spike":
            state.set_counts(0)


# ============================================================
# TERMINAL UI
# ============================================================

def print_help() -> None:
    print(f"""
LỆNH DÙNG TRONG usb-motor>

  Motor tự ENABLE khi mở chương trình.
  deg/add/zero/home/iqmon cũng tự re-enable trước khi chạy.

  status
      Đọc trạng thái 400: position, velocity, iQ, fault.

  pos
      Đọc vị trí 410.

  clear
      Xóa fault.

  enable
      Enable + StartPos + set profile thủ công.

  zero
      Set vị trí hiện tại = 0 và software estimate = 0.

  deg 90
      Tới góc tuyệt đối 90 độ tính từ zero phần mềm.
      Bên trong gửi REL delta để tránh lỗi ABS 157.

  deg -90
      Tới góc tuyệt đối -90 độ tính từ zero phần mềm.

  deg 90 150 10
      Tới 90 độ, ngưỡng tăng dòng 150 mA, timeout 10s.

    add 30
      Quay thêm 30 độ từ vị trí phần mềm hiện tại.

      add -90
      Quay lùi thêm 90 độ từ vị trí phần mềm hiện tại.

      add 30 150 10
          Quay thêm 30 độ, ngưỡng tăng dòng 150 mA, timeout 10s.

  home -180 150 15
      Quay tìm mốc theo hướng -180 độ.
      Nếu |iQ| tăng hơn 150 mA trong 15 giây thì STOP + ZERO.

  iqmon 5
      Theo dõi dòng trong 5 giây.

  where
      Xem góc ước lượng trong phần mềm.

  sync
      Nếu đọc được POS 410 thì đồng bộ software estimate theo encoder.

  setj 5 | seta 30 | setv 100
      Đổi profile chạy thường.

  profile
      Xem profile hiện tại.

  stop
      Dừng motor.

  disable
      Disable motor.

  q
      Thoát.

THÔNG SỐ:
  Motor ID              = {DEFAULT_MOTOR_ID}
  Baudrate              = {DEFAULT_BAUDRATE}
  Gear ratio            = {GEAR_RATIO:.9f}
  Counts/output rev     = {COUNTS_PER_OUTPUT_REV:.3f}
  30 deg                = {deg_to_counts(30)} counts
  Default current delta = {DEFAULT_CURRENT_DELTA} mA
""")


def parse_move_args(parts, default_current_delta: float, default_timeout: float) -> Tuple[float, float, float]:
    angle = float(parts[1])
    current_delta = float(parts[2]) if len(parts) >= 3 else default_current_delta
    timeout = float(parts[3]) if len(parts) >= 4 else default_timeout
    return angle, current_delta, timeout


def maybe_auto_enable(motor: MotorController, enabled: bool, j: int, a: int, v: int, reason: str) -> None:
    if enabled:
        motor.enable_position_mode(j, a, v, reason=reason)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE)
    parser.add_argument("--id", type=int, default=DEFAULT_MOTOR_ID)
    parser.add_argument("--wait-ack", action="store_true")
    parser.add_argument("--no-auto-enable", action="store_true")
    parser.add_argument("--no-auto-enable-before-action", action="store_true")
    parser.add_argument("--disable-on-exit", action="store_true")
    args = parser.parse_args()

    list_serial_ports()

    port = args.port
    if port == "auto":
        port = auto_find_port()
        if port is None:
            print("Không tìm thấy /dev/ttyUSB* hoặc /dev/ttyACM*")
            return

    print(f"Mở cổng {port} @ {args.baudrate}, motor ID={args.id}")
    print(f"wait_ack = {args.wait_ack}")
    print(f"auto_enable_on_start = {not args.no_auto_enable}")
    print(f"auto_enable_before_action = {not args.no_auto_enable_before_action}")
    print(f"disable_on_exit = {args.disable_on_exit}")

    ser = open_serial(port, args.baudrate)
    protocol = MotorProtocol(ser, motor_id=args.id, wait_ack=args.wait_ack)
    motor = MotorController(protocol)
    state = RuntimeState()

    j, a, v = DEFAULT_J, DEFAULT_A, DEFAULT_V
    auto_before_action = not args.no_auto_enable_before_action

    try:
        if not args.no_auto_enable:
            motor.enable_position_mode(j, a, v, reason="khởi động chương trình")

        print_help()

        while True:
            text = input("usb-motor> ").strip()
            if not text:
                continue

            parts = text.split()
            cmd = parts[0].lower()

            try:
                if cmd in ("q", "quit", "exit"):
                    break

                elif cmd == "help":
                    print_help()

                elif cmd == "status":
                    motor.get_status()

                elif cmd == "pos":
                    motor.get_position_status()

                elif cmd == "clear":
                    motor.clear_fault()

                elif cmd == "enable":
                    motor.enable_position_mode(j, a, v, reason="manual")

                elif cmd == "zero":
                    maybe_auto_enable(motor, auto_before_action, j, a, v, "zero")
                    motor.zero(state)

                elif cmd == "deg":
                    if len(parts) < 2:
                        print("Dùng: deg 90 hoặc deg 90 150 10")
                        continue
                    angle, current_delta, timeout = parse_move_args(parts, DEFAULT_CURRENT_DELTA, DEFAULT_MOVE_TIMEOUT)
                    maybe_auto_enable(motor, auto_before_action, j, a, v, "deg")
                    motor.move_to_deg(angle, current_delta, timeout, state)

                elif cmd == "add":
                    if len(parts) < 2:
                        print("Dùng: add 30 hoặc add -90 150 10")
                        continue
                    angle, current_delta, timeout = parse_move_args(parts, DEFAULT_CURRENT_DELTA, DEFAULT_MOVE_TIMEOUT)
                    maybe_auto_enable(motor, auto_before_action, j, a, v, "add")
                    motor.add_deg(angle, current_delta, timeout, state)

                elif cmd == "home":
                    direction = float(parts[1]) if len(parts) >= 2 else DEFAULT_HOME_DIR_DEG
                    current_delta = float(parts[2]) if len(parts) >= 3 else DEFAULT_CURRENT_DELTA
                    timeout = float(parts[3]) if len(parts) >= 4 else DEFAULT_HOME_TIMEOUT
                    motor.home_by_current(direction, current_delta, timeout, state)

                elif cmd == "iqmon":
                    duration = float(parts[1]) if len(parts) >= 2 else 5.0
                    maybe_auto_enable(motor, auto_before_action, j, a, v, "iqmon")
                    motor.iq_monitor(duration)

                elif cmd == "where":
                    print(f"Software estimated: {state.estimated_counts} counts = {state.estimated_deg:.9f} deg")

                elif cmd == "sync":
                    pos = motor.get_position_status()
                    if pos is None:
                        print("Không đọc được POS 410, không sync được.")
                    else:
                        state.set_counts(pos.position)
                        print(f"✅ Synced: {state.estimated_counts} counts = {state.estimated_deg:.9f} deg")

                elif cmd == "setj":
                    if len(parts) < 2:
                        print("Dùng: setj 5")
                        continue
                    j = int(parts[1])
                    motor.p.send(CMD_J_POS, j)

                elif cmd == "seta":
                    if len(parts) < 2:
                        print("Dùng: seta 30")
                        continue
                    a = int(parts[1])
                    motor.p.send(CMD_A_POS, a)

                elif cmd == "setv":
                    if len(parts) < 2:
                        print("Dùng: setv 100")
                        continue
                    v = int(parts[1])
                    motor.p.send(CMD_V_POS, v)

                elif cmd == "profile":
                    print(f"Normal profile: J={j}, A={a}, V={v}")
                    print(f"Home profile  : J={DEFAULT_HOME_J}, A={DEFAULT_HOME_A}, V={DEFAULT_HOME_V}")

                elif cmd == "stop":
                    motor.stop()

                elif cmd == "disable":
                    motor.disable()

                elif cmd == "ack105":
                    motor.p.send(CMD_ENABLE, wait_ack=True)

                else:
                    print("Không hiểu lệnh. Gõ help.")

            except ValueError as exc:
                print(f"Sai định dạng số: {exc}")

    except KeyboardInterrupt:
        print("\nĐang thoát...")

    finally:
        try:
            motor.p.send(CMD_STOP_POS, verbose=True)
            if args.disable_on_exit:
                motor.p.send(CMD_DISABLE, verbose=True)
        except Exception:
            pass

        ser.close()
        print("Đã đóng serial.")


if __name__ == "__main__":
    main()