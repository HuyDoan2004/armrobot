#!/usr/bin/env python3
"""Read-only ServoJ CSV analyzer (Python standard library only)."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', default=str(Path.home() / 'ur3e_ws/logs/servoj_diagnostics'))
    args = p.parse_args()
    folder = Path(args.dir).expanduser()
    rtde_files = sorted(folder.glob('rtde_*.csv'))
    if not rtde_files:
        raise SystemExit(f'No RTDE CSV found in {folder}')
    rtde = rtde_files[-1]
    stamp = rtde.stem.removeprefix('rtde_')
    ack = folder / f'ack_{stamp}.csv'
    with rtde.open(newline='') as f:
        samples = list(csv.DictReader(f))
    if len(samples) < 20:
        raise SystemExit('Not enough RTDE samples to analyze.')
    times = [float(s['jetson_monotonic_s']) for s in samples]
    qds = [[abs(float(s[f'qd{j}_rad_s'])) for j in range(1, 7)] for s in samples]
    peak = [max(x) for x in qds]
    gaps = [b-a for a,b in zip(times,times[1:])]
    print('RTDE file:',rtde)
    print('Samples:',len(samples),'Duration:',f'{times[-1]-times[0]:.2f}s')
    print('RTDE interval median/max:',f'{median(gaps)*1000:.1f}/{max(gaps)*1000:.1f}ms')
    print('Peak observed joint velocity:',f'{max(peak):.4f}rad/s')
    # Detect abrupt drops while moving; these are diagnostic candidates only.
    moving = [v for v in peak if v > 0.008]
    if moving:
        reference = median(moving)
        dips = []
        for i in range(2, len(peak)-2):
            if peak[i] < reference*0.4 and max(peak[i-2:i]) > reference*0.7 and max(peak[i+1:i+3]) > reference*0.7:
                dips.append(i)
        print('RTDE speed dip candidates:',len(dips),'(heuristic, not proof of motion jerk)')
    else:
        dips=[]
        print('Insufficient joint movement for speed dip analysis.')
    if ack.is_file():
        with ack.open(newline='') as f:
            batches = list(csv.DictReader(f))
        print('ACK file:',ack,'Batches:',len(batches))
        if batches:
            waits = [float(row['ack_wait_s']) for row in batches[1:]]
            if waits:
                print('ACK intervals median/max:',f'{median(waits):.3f}/{max(waits):.3f}s')
                print('ACK intervals >2.25s:',sum(x >2.25 for x in waits))
            ack_times=[float(row['jetson_monotonic_s']) for row in batches]
            nearest = [(times[i],min(abs(times[i]-a) for a in ack_times)) for i in dips]
            if nearest:
                print('Speed dips within 0.25s of ACK:',sum(dt <0.25 for _,dt in nearest),'/',len(nearest))
    else:
        print('No matching ACK log found (might have stopped before TCP connection).')

if __name__ == '__main__':
    main()
