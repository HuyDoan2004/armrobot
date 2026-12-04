#!/usr/bin/env python3
"""CB3 RTDE input recipe for one-shot speed slider updates, operator confirmed.

Not safety rated. No change is made until set_slider() is explicitly called.
"""
import socket
import struct
import math
import time


def set_slider(ip, fraction, timeout=3.0):
    if not math.isfinite(fraction) or not 0.02 <= fraction <= 1.0:
        raise ValueError('Speed Slider must be within 2%-100%')
    def packet(s, kind, payload=b''):
        s.sendall(struct.pack('!HB', len(payload)+3, kind) + payload)
    def read_exact(s, n):
        b = bytearray()
        while len(b) < n:
            chunk=s.recv(n-len(b))
            if not chunk:
                raise RuntimeError('RTDE connection closed')
            b.extend(chunk)
        return bytes(b)
    def recv(s, expected):
        for _ in range(40):
            size=struct.unpack('!H', read_exact(s,2))[0]
            if size < 3 or size > 4096:
                raise RuntimeError('Invalid RTDE packet size')
            body=read_exact(s,size-2)
            if body[0] == expected:
                return body[1:]
            if body[0] in (ord('M'), ord('U')):
                continue
            raise RuntimeError('Unexpected RTDE response packet: '+str(body[0]))
        raise RuntimeError('No RTDE reply')
    with socket.create_connection((ip,30004), timeout=timeout) as s:
        s.settimeout(timeout)
        packet(s, ord('V'), struct.pack('!H',2))
        if recv(s,ord('V')) != b'\x01':
            raise RuntimeError('RTDE protocol v2 not accepted')
        # At least one output is required by the controller.
        packet(s, ord('O'), struct.pack('!d',25.0)+b'timestamp,target_speed_fraction')
        out=recv(s,ord('O'))
        if not out or out[0]==0 or out[1:].decode('ascii') != 'DOUBLE,DOUBLE':
            raise RuntimeError('Output recipe rejected')
        packet(s, ord('I'), b'speed_slider_mask,speed_slider_fraction')
        recipe=recv(s,ord('I'))
        if not recipe or recipe[0]==0 or recipe[1:].decode('ascii') != 'UINT32,DOUBLE':
            raise RuntimeError('Speed slider input recipe unavailable / owned by another client')
        if not 0 < recipe[0] < 256:
            raise RuntimeError('Bad RTDE recipe ID')
        packet(s, ord('S'))
        if recv(s,ord('S')) != b'\x01':
            raise RuntimeError('RTDE start rejected')
        packet(s, ord('U'), struct.pack('!BId',recipe[0],1,fraction))
        # Keep input connection briefly; output monitoring will verify separately.
        time.sleep(0.2)
    return 'Speed slider request transmitted, verify RTDE readback'
