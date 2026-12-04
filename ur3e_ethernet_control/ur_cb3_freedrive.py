#!/usr/bin/env python3
"""Pilot CB3 Freedrive with RTDE-gated GUI, short socket-heartbeat watchdog.

IMPORTANT: NOT a safety-rated enabling device; cannot replace a physical
3-position enabling switch, E-stop, protective stopping, or risk assessment.

URScript watchdog checks one-byte heartbeats with a 0.25 s socket timeout.
The robot stops Freedrive on timeout/disconnect; the Jetson application also
requests Dashboard stop on any failure (best effort, not safety-rated).
"""
import socket
import threading
import time

from ur3e_manual_control import dashboard, send_script


class FreedriveSession:
    def __init__(self, ip, bind_ip='192.168.50.2', port=50010):
        self.ip = ip
        self.bind_ip = bind_ip
        self.port = port
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._ui_at = 0.0
        self._active = False

    @property
    def active(self):
        with self._lock:
            return self._active

    def ui_pulse(self):
        with self._lock:
            self._ui_at = time.monotonic()

    def stop(self):
        self._stop.set()

    def _ui_current(self):
        with self._lock:
            return (time.monotonic() - self._ui_at) <= 0.40

    def _urscript(self):
        # Keep this script free of infinite, unguarded freedrive_mode calls.
        return (
            'def jetson_cb3_freedrive():\n'
            f'  if socket_open("{self.bind_ip}", {self.port}, "jetson_fd"):\n'
            '    local pulse = socket_read_byte_list(1, "jetson_fd", 0.25)\n'
            '    if pulse[0] == 1:\n'
            '      if pulse[1] == 1:\n'
            '        freedrive_mode()\n'
            '        local keep_running = True\n'
            '        while keep_running:\n'
            '          pulse = socket_read_byte_list(1, "jetson_fd", 0.25)\n'
            '          if pulse[0] != 1:\n'
            '            keep_running = False\n'
            '          elif pulse[1] != 1:\n'
            '            keep_running = False\n'
            '          end\n'
            '        end\n'
            '        end_freedrive_mode()\n'
            '      end\n'
            '    end\n'
            '    socket_close("jetson_fd")\n'
            '  end\n'
            'end\n'
        )

    def prepare(self):
        """Arm before the worker starts, so release-before-start cannot re-enable."""
        self._stop.clear()
        self.ui_pulse()

    def run(self, on_finish):
        if self.active:
            raise RuntimeError('Freedrive session already active')
        with self._lock:
            self._active = True
        status = 'Stopped'
        program_sent = False
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((self.bind_ip, self.port))
                listener.listen(1)
                listener.settimeout(0.20)

                if self._stop.is_set() or not self._ui_current():
                    return
                # All protocol initiation occurs while operator keeps holding UI button.
                send_script(self.ip, self._urscript())
                program_sent = True
                deadline = time.monotonic() + 4.0
                peer = None
                while not self._stop.is_set() and self._ui_current() and time.monotonic() < deadline:
                    try:
                        peer, addr = listener.accept()
                    except socket.timeout:
                        continue
                    if addr[0] != self.ip:
                        peer.close()
                        peer = None
                        continue
                    break
                if peer is None:
                    raise RuntimeError('Robot did not open Freedrive heartbeat socket')
                with peer:
                    peer.settimeout(0.3)
                    # Heartbeats only while GUI thread is alive AND button is held.
                    while not self._stop.is_set() and self._ui_current():
                        peer.sendall(b'\x01')
                        time.sleep(0.10)
                    # Terminate with an explicit 0-byte value; connection close is fallback.
                    try:
                        peer.sendall(b'\x00')
                    except OSError:
                        pass
                status = 'Đã thả nút / dừng heartbeat'
        except Exception as exc:
            status = 'Lỗi heartbeat: ' + str(exc)
        finally:
            self._stop.set()
            # Even if the network watchdog exits normally, request Dashboard STOP.
            # Dashboard stop is best effort, not a safety-rated stop function.
            if program_sent:
                try:
                    dashboard(self.ip, 'stop')
                except Exception as exc:
                    status += '; Dashboard STOP thất bại: ' + str(exc)
            with self._lock:
                self._active = False
            on_finish(status)
