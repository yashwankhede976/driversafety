"""Measure eye-state accuracy on your own camera and lighting.

Run:  python evaluate_eyes.py            (add --haar to test the basic mode)

Follow the cues (spoken on macOS, printed everywhere): keep your eyes open,
close them when told, open them when told. The script records what the
analyzer reported and scores it against the cues. People react 1-2 seconds
after a cue, so one global reaction lag is fitted to the whole run. The lag is
a single number, not a per-frame correction. Nothing is saved to disk.
"""

import argparse
import subprocess
import sys
import time

import cv2

import driver_safety
from analyzer import DriverAnalyzer

# (start second, label, cue)
CUES = [
    (0, "open", "Look at the camera. Keep your eyes open."),
    (5, "closed", "Close your eyes now."),
    (10, "open", "Open your eyes."),
    (15, "closed", "Close your eyes again."),
    (20, "open", "Open your eyes. Done."),
]
DURATION = 25
MAX_LAG = 3.0


def truth_at(t, lag):
    t = max(t - lag, 0.0)
    label = CUES[0][1]
    for start, name, _ in CUES:
        if start <= t:
            label = name
    return label


def score(samples, lag):
    """samples: [(time, state)] with state 'open' or 'closed'."""
    tp = fn = tn = fp = 0
    for t, state in samples:
        if truth_at(t, lag) == "closed":
            tp += state == "closed"
            fn += state != "closed"
        else:
            tn += state == "open"
            fp += state != "open"
    total = tp + fn + tn + fp
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "closed_hit": tp, "closed_total": tp + fn,
        "open_hit": tn, "open_total": tn + fp,
    }


def best_lag(samples, step=0.1):
    best = None
    for i in range(int(MAX_LAG / step) + 1):
        lag = round(i * step, 2)
        result = score(samples, lag)
        if best is None or result["accuracy"] > best[1]["accuracy"]:
            best = (lag, result)
    return best


def timeline(samples):
    """Per-second share of frames reported closed, next to the cue label."""
    seconds = {}
    for t, state in samples:
        seconds.setdefault(int(t), []).append(state == "closed")
    lines = []
    for sec in sorted(seconds):
        cue = truth_at(sec, 0.0)
        closed = 100 * sum(seconds[sec]) / len(seconds[sec])
        lines.append(f"  {sec:2d}s  cue={cue:6}  reported closed {closed:3.0f}%  {'#' * int(closed / 5)}")
    return "\n".join(lines)


def say(text, speak):
    print(f"  >> {text}")
    if speak and sys.platform == "darwin":
        subprocess.Popen(["say", text])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--haar", action="store_true", help="test the basic Haar mode")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--silent", action="store_true", help="print cues without speaking")
    parser.add_argument("--timeline", action="store_true", help="print a per-second breakdown")
    args = parser.parse_args()

    analyzer = DriverAnalyzer(driver_safety, use_landmarks=not args.haar)
    print(f"Detector mode: {analyzer.mode}")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Cannot open camera.")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    time.sleep(1.5)  # let the camera's exposure settle

    samples, no_face, next_cue = [], 0, 0
    start = time.time()
    while time.time() - start < DURATION:
        t = time.time() - start
        if next_cue < len(CUES) and t >= CUES[next_cue][0]:
            say(CUES[next_cue][2], not args.silent)
            next_cue += 1
        ok, frame = cap.read()
        if not ok:
            continue
        analysis = analyzer.analyze(cv2.flip(frame, 1))
        if analysis.eye_state in ("open", "closed"):
            samples.append((t, analysis.eye_state))
        else:
            no_face += 1
    cap.release()
    analyzer.close()

    if not samples:
        print("No usable frames: the face was never found.")
        return 1
    if args.timeline:
        print("\nTimeline")
        print(timeline(samples))
    lag, result = best_lag(samples)
    print("\nResults")
    print(f"  frames scored        : {len(samples)}  (no face / calibrating: {no_face})")
    print(f"  fitted reaction lag  : {lag:.1f} s")
    print(f"  closed eyes detected : {result['closed_hit']}/{result['closed_total']}")
    print(f"  open eyes detected   : {result['open_hit']}/{result['open_total']}")
    print(f"  accuracy             : {100 * result['accuracy']:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
