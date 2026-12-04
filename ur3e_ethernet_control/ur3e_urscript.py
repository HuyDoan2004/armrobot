#!/usr/bin/env python3
"""URScript generation (offline preview only). Does NOT open a network socket."""
import argparse
import math


def movej_preview(degrees, velocity_deg_s, acceleration_deg_s2):
    if len(degrees) != 6 or not all(math.isfinite(v) for v in degrees):
        raise ValueError('Exactly six finite joint angles required')
    if not 0 < velocity_deg_s <= 30 or not 0 < acceleration_deg_s2 <= 60:
        raise ValueError('Preview safety bounds: 0<v<=30 deg/s, 0<a<=60 deg/s^2')
    radians = [math.radians(v) for v in degrees]
    a, v = math.radians(acceleration_deg_s2), math.radians(velocity_deg_s)
    return 'def ur3e_preview():\n  movej([{}], a={:.8f}, v={:.8f})\nend\n'.format(
        ', '.join(f'{q:.8f}' for q in radians), a, v)


def main():
    p = argparse.ArgumentParser(description='Offline URScript generator; no network transmission')
    p.add_argument('--joints-deg', type=float, nargs=6, required=True)
    p.add_argument('--velocity-deg-s', type=float, default=5)
    p.add_argument('--acceleration-deg-s2', type=float, default=10)
    args = p.parse_args()
    print('OFFLINE PREVIEW ONLY — NOT SENT TO ROBOT\n')
    print(movej_preview(args.joints_deg, args.velocity_deg_s, args.acceleration_deg_s2))

if __name__ == '__main__':
    main()
