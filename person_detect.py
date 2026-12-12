#!/usr/bin/env python3
"""
Person detection on a Hailo-8L (yolov8m HEF with built-in NMS) from a USB camera.
Saves annotated snapshots when a person is detected (with a cooldown).

Usage:
    python3 person_detect.py --hef ~/models/yolov8m.hef
"""
import argparse
import os
import signal
import time
from datetime import datetime

import cv2
import numpy as np
from hailo_platform import (HEF, VDevice, HailoStreamInterface, InferVStreams,
                            ConfigureParams, InputVStreamParams,
                            OutputVStreamParams, FormatType)

MODEL_SIZE = 640
PERSON_CLASS = 0  # COCO class 0 = person


def letterbox(frame, size=MODEL_SIZE):
    """Resize keeping aspect ratio and pad to size x size. Returns RGB image."""
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = resized
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(canvas), scale, px, py


def parse_people(results, out_name, conf, scale, px, py, fw, fh):
    """Convert HailoRT NMS output to a list of (x1, y1, x2, y2, score) in frame pixels.
    NMS-by-class output rows are [ymin, xmin, ymax, xmax, score], normalized 0..1."""
    people = []
    dets = results[out_name][0][PERSON_CLASS]
    for d in np.asarray(dets, dtype=np.float32).reshape(-1, 5):
        ymin, xmin, ymax, xmax, score = d
        if score < conf:
            continue
        x1 = (xmin * MODEL_SIZE - px) / scale
        x2 = (xmax * MODEL_SIZE - px) / scale
        y1 = (ymin * MODEL_SIZE - py) / scale
        y2 = (ymax * MODEL_SIZE - py) / scale
        x1, x2 = np.clip([x1, x2], 0, fw - 1)
        y1, y2 = np.clip([y1, y2], 0, fh - 1)
        if x2 > x1 and y2 > y1:
            people.append((int(x1), int(y1), int(x2), int(y2), float(score)))
    return people


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", required=True, help="path to yolov8m Hailo-8L HEF")
    ap.add_argument("--camera", type=int, default=0, help="/dev/videoN index")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30,
                    help="camera frame rate (lower = longer exposure = brighter image)")
    ap.add_argument("--conf", type=float, default=0.45, help="min detection score")
    ap.add_argument("--out", default=os.path.expanduser("~/snapshots"))
    ap.add_argument("--cooldown", type=float, default=2.0,
                    help="min seconds between snapshots")
    ap.add_argument("--debug", action="store_true",
                    help="print raw model output info and save test_frame.jpg")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    running = True

    def _quit(*_):
        nonlocal running
        if not running:
            # Second Ctrl+C: don't wait for the camera/Hailo call, exit now
            print("\nForce quitting.")
            os._exit(1)
        running = False
        print("\nStopping... (press Ctrl+C again to force quit)")
    signal.signal(signal.SIGINT, _quit)
    signal.signal(signal.SIGTERM, _quit)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)   # 3 = auto exposure on most UVC cameras
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {args.camera}")
    print(f"Camera running at {cap.get(cv2.CAP_PROP_FPS):.0f} fps requested/reported")
    for _ in range(30):          # let auto exposure / focus settle
        cap.read()

    hef = HEF(args.hef)
    in_name = hef.get_input_vstream_infos()[0].name
    out_name = hef.get_output_vstream_infos()[0].name

    last_snap = 0.0
    frames, t0 = 0, time.time()

    with VDevice() as target:
        cfg = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        network_group = target.configure(hef, cfg)[0]
        ng_params = network_group.create_params()
        in_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
        out_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)

        with InferVStreams(network_group, in_params, out_params) as pipeline:
            with network_group.activate(ng_params):
                try:
                    while running:
                        ok, frame = cap.read()
                        if not ok:
                            print("Camera read failed; stopping.")
                            break
                        fh, fw = frame.shape[:2]

                        img, scale, px, py = letterbox(frame)
                        results = pipeline.infer({in_name: np.expand_dims(img, 0)})
                        people = parse_people(results, out_name, args.conf,
                                              scale, px, py, fw, fh)
                        now = time.time()

                        if args.debug and frames % 30 == 0:
                            if frames == 0:
                                cv2.imwrite(os.path.join(args.out, "test_frame.jpg"), frame)
                            raw = results[out_name]
                            per_class = raw[0]
                            found = {}
                            for cid, arr in enumerate(per_class):
                                a = np.asarray(arr, dtype=np.float32).reshape(-1, 5)
                                if len(a):
                                    found[cid] = (len(a), round(float(a[:, 4].max()), 2))
                            person = np.asarray(per_class[PERSON_CLASS],
                                                dtype=np.float32).reshape(-1, 5)
                            best = float(person[:, 4].max()) if len(person) else 0.0
                            print(f"[debug] frame {fh}x{fw} brightness={frame.mean():.0f}/255 "
                                  f"| out type={type(raw).__name__} len={len(raw)} "
                                  f"classes={len(per_class)} "
                                  f"| person best={best:.2f} "
                                  f"| any class (count, best score): {found}")

                        if people and now - last_snap >= args.cooldown:
                            best = max(p[4] for p in people)
                            for (x1, y1, x2, y2, s) in people:
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(frame, f"person {s:.2f}", (x1, max(y1 - 6, 12)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            path = os.path.join(
                                args.out,
                                f"person_{stamp}_n{len(people)}_c{int(best * 100)}.jpg")
                            cv2.imwrite(path, frame)
                            last_snap = now
                            print(f"Saved {path}")

                        frames += 1
                        if frames % 100 == 0:
                            print(f"{frames / (time.time() - t0):.1f} FPS (end to end)")
                finally:
                    cap.release()


if __name__ == "__main__":
    main()
