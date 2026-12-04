#!/usr/bin/env python3
"""Minimal, read-only RTDE v2 client using Universal Robots' published wire format.
No RTDE input recipes or motion commands are implemented.
"""
import socket
import struct
import time
from dataclasses import dataclass

PORT = 30004
FIELDS = ('timestamp', 'actual_q', 'actual_qd', 'target_q', 'target_qd',
          'actual_TCP_pose', 'actual_TCP_speed', 'speed_scaling',
          'target_speed_fraction', 'robot_mode', 'safety_status', 'runtime_state',
          'actual_current', 'joint_temperatures', 'actual_robot_current',
          'actual_robot_voltage', 'actual_joint_voltage')
FORMATS = {'BOOL':'?', 'UINT8':'B', 'UINT32':'I', 'UINT64':'Q', 'INT32':'i',
           'DOUBLE':'d', 'VECTOR3D':'3d', 'VECTOR6D':'6d',
           'VECTOR6INT32':'6i', 'VECTOR6UINT32':'6I'}

class RTDEError(RuntimeError):
    pass

class RTDEClient:
    def __init__(self, host, frequency=25.0, timeout=4.0):
        if not 1 <= frequency <= 500:
            raise ValueError('frequency must be 1..500 Hz')
        self.host, self.frequency, self.timeout = host, frequency, timeout
        self.sock = None
        self.recipe_id = None
        self.types = None

    def __enter__(self):
        self.sock = socket.create_connection((self.host, PORT), timeout=self.timeout)
        self.sock.settimeout(self.timeout)
        return self

    def __exit__(self, *exc):
        if self.sock:
            self.sock.close()
            self.sock = None

    def _recv_exact(self, count):
        chunks = bytearray()
        while len(chunks) < count:
            chunk = self.sock.recv(count-len(chunks))
            if not chunk:
                raise RTDEError('RTDE socket closed by controller')
            chunks.extend(chunk)
        return bytes(chunks)

    def _packet(self):
        size = struct.unpack('!H', self._recv_exact(2))[0]
        if not 3 <= size <= 65535:
            raise RTDEError(f'Invalid RTDE packet length: {size}')
        body = self._recv_exact(size-2)
        return body[0], body[1:]

    def _send(self, kind, data=b''):
        self.sock.sendall(struct.pack('!HB', 3+len(data), kind) + data)

    def _reply(self, expected):
        # Some firmware versions emit informational text packets while negotiating.
        for _ in range(30):
            kind, data = self._packet()
            if kind == expected:
                return data
            if kind == ord('M'):
                continue
            raise RTDEError(f'Unexpected RTDE packet kind {kind} while waiting for {expected}')
        raise RTDEError('Too many RTDE text messages')

    def start(self):
        self._send(ord('V'), struct.pack('!H', 2))
        if self._reply(ord('V')) != b'\x01':
            raise RTDEError('Controller rejected RTDE protocol v2')
        self._send(ord('v'))
        ver = self._reply(ord('v'))
        if len(ver) != 16:
            raise RTDEError('Invalid controller version response')
        version = struct.unpack('!4I', ver)
        self._send(ord('O'), struct.pack('!d', self.frequency) + ','.join(FIELDS).encode('ascii'))
        reply = self._reply(ord('O'))
        if not reply:
            raise RTDEError('Empty output recipe response')
        self.recipe_id = reply[0]
        self.types = reply[1:].decode('ascii').split(',')
        if self.recipe_id == 0 or len(self.types) != len(FIELDS):
            raise RTDEError('Controller rejected output recipe')
        bad = [(name, typ) for name, typ in zip(FIELDS, self.types) if typ not in FORMATS]
        if bad:
            raise RTDEError(f'Unavailable/unsupported output fields: {bad}')
        self._send(ord('S'))
        if self._reply(ord('S')) != b'\x01':
            raise RTDEError('RTDE start rejected')
        return version

    def samples(self, count=10):
        read = 0
        while count == 0 or read < count:
            kind, payload = self._packet()
            if kind == ord('M'):
                continue
            if kind != ord('U'):
                raise RTDEError(f'Unexpected streaming packet kind {kind}')
            if not payload or payload[0] != self.recipe_id:
                raise RTDEError('Unexpected RTDE output recipe ID')
            data = payload[1:]
            values = {}
            offset = 0
            for name, typ in zip(FIELDS, self.types):
                fmt = '!' + FORMATS[typ]
                n = struct.calcsize(fmt)
                if offset + n > len(data):
                    raise RTDEError('Truncated RTDE data packet')
                decoded = struct.unpack_from(fmt, data, offset)
                values[name] = list(decoded) if typ.startswith('VECTOR') else decoded[0]
                offset += n
            if offset != len(data):
                raise RTDEError('Unexpected bytes in RTDE data packet')
            read += 1
            yield values
