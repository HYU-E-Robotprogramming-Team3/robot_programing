#!/usr/bin/env python3
"""Check the stamp-based joint lookup on a real recording, and tune state_latency.

Record (marker fixed, arm moving, tracking_node OFF):
    ros2 bag record /aruco/marker /robot_state -o latency_test
Analyse:
    python3 analyze_bag.py latency_test

For a fixed marker every frame should give the same base position. The spread of the
computed positions (only frames taken while the arm moves) is the error we want small.
  before : latest robot_state when the marker message arrives (old code)
  after  : joint angles at the image stamp (new code), for several state_latency values
"""
import argparse
import math

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from twolink_kinematics.tracker import Tracker, TrackerConfig


def read_bag(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    events = []
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic not in ('/aruco/marker', '/robot_state'):
            continue
        msg = deserialize_message(data, get_message(types[topic]))
        events.append((t_ns * 1e-9, topic, msg))
    events.sort(key=lambda e: e[0])
    return events


def positions(events, use_stamp, latency, max_extrap):
    """Raw (unfiltered) marker base positions, one per detected frame, plus arm speed."""
    cfg = TrackerConfig(state_latency=latency, max_extrapolation=max_extrap,
                        filter_direction=1.0, filter_distance=1.0)
    tr = Tracker(config=cfg)
    out, speed = [], []
    for t_rx, topic, msg in events:
        if topic == '/robot_state':
            tr.update_state(msg.qpos1, msg.qpos2, msg.qvel1, msg.qvel2, t_rx, stamp=t_rx)
            continue
        if not msg.detected:
            continue
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp == 0.0 or abs(t_rx - stamp) > 0.5:
            stamp = None
        o = msg.pose.orientation
        tr.p_marker = None                       # no filter, no history: raw position per frame
        tr.update_marker(msg.pose.position.x, msg.pose.position.z, (o.x, o.y, o.z, o.w), t_rx,
                         stamp=stamp if use_stamp else None)
        if tr.p_marker is None:
            continue
        out.append(tr.p_marker.copy())
        speed.append(float(np.max(np.abs(tr.qvel))))
    return np.array(out), np.array(speed)


def spread_cm(p):
    """Distance of each position from the median position [cm]."""
    return np.linalg.norm(p - np.median(p, axis=0), axis=1) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--moving', type=float, default=0.3,
                    help='only frames with |qvel| above this [rad/s] (0 = all frames)')
    args = ap.parse_args()
    events = read_bag(args.bag)

    markers = [e for e in events if e[1] == '/aruco/marker']
    states = [e for e in events if e[1] == '/robot_state']
    detected = [e for e in markers if e[2].detected]
    print(f'robot_state: {len(states)} msgs, marker: {len(markers)} msgs, '
          f'detected {len(detected)}')
    if len(states) < 10 or len(detected) < 20:
        print('Not enough data: keep the marker in view and record longer.')
        return
    dur = states[-1][0] - states[0][0]
    print(f'robot_state rate {len(states) / dur:.1f} Hz, marker rate {len(markers) / dur:.1f} Hz')
    delays = [t - (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9) for t, _, m in detected]
    delays = np.array([d for d in delays if abs(d) < 5.0])
    if len(delays):
        print(f'image capture -> marker received: median {np.median(delays) * 1000:.0f} ms '
              f'(should be roughly 20-150 ms)')
    if not len(delays) or np.median(np.abs(delays)) > 0.5:
        print('WARNING: marker stamps are missing or on another clock; the stamp path is '
              'not used (the node falls back to the latest q).')

    def report(label, p, speed):
        sel = speed > args.moving
        if sel.sum() < 10:
            return None
        s = spread_cm(p)[sel]
        print(f'  {label:30s} mean {s.mean():5.2f} cm   95% {np.percentile(s, 95):5.2f} cm   '
              f'({sel.sum()} frames)')
        return np.percentile(s, 95)

    p, sp = positions(events, False, 0.0, 0.0)
    print(f'\nMarker position spread, frames with arm speed > {args.moving} rad/s')
    print(f'  ({(sp > args.moving).sum()} of {len(sp)} frames; static frames look the same '
          'with both methods)')
    before = report('before (latest q)', p, sp)
    if before is None:
        print('Too few moving frames: move the arm faster or use --moving 0.1')
        return

    results = []
    for extrap in (0.15, 0.0):
        for lat_ms in range(0, 105, 10):
            p, sp = positions(events, True, lat_ms / 1000, extrap)
            label = f'after, latency {lat_ms:3d} ms' + ('' if extrap else ', no extrap')
            results.append((report(label, p, sp), lat_ms, extrap))
        print()
    best = min((r for r in results if r[0] is not None), key=lambda r: r[0])
    print(f'Best: state_latency {best[1]} ms, max_extrapolation {best[2]} '
          f'-> 95% {best[0]:.2f} cm (before {before:.2f} cm, {before / best[0]:.1f}x smaller)')
    print(f'Use: ros2 run twolink_kinematics tracking_node --ros-args '
          f'-p state_latency:={best[1] / 1000:.2f} -p max_extrapolation:={best[2]}')


if __name__ == '__main__':
    main()
