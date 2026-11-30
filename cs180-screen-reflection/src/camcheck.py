"""Diagnose webcam access. Tries several indices + backends and reports which
can actually open AND return a non-black frame.

    python -m src.camcheck

If one works, set `capture.camera_index` in config.yaml to that index.
Common causes of failure: another app is using the camera (Zoom/Teams/Chrome/
the camera app), Windows camera privacy is off, or no webcam/driver.
"""
from __future__ import annotations

import cv2
import numpy as np

BACKENDS = [("CAP_DSHOW", cv2.CAP_DSHOW), ("CAP_MSMF", cv2.CAP_MSMF), ("default", 0)]


def probe(index: int, backend_flag: int):
    cap = cv2.VideoCapture(index, backend_flag) if backend_flag else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return "cannot open", None, None
    # try a few reads (first frames are often empty while the sensor warms up)
    frame = None
    for _ in range(10):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            break
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if frame is None:
        return "opened but no frame", (w, h), None
    bright = float(np.mean(frame))
    status = "OK" if bright > 2 else "OK but BLACK frame (privacy/cover?)"
    return status, (w, h), bright


def main():
    print("Probing cameras (indices 0-3 x backends)...\n")
    any_ok = False
    for index in range(4):
        for name, flag in BACKENDS:
            status, res, bright = probe(index, flag)
            if status.startswith("cannot open"):
                continue  # don't spam unopenable combos
            res_s = f"{res[0]}x{res[1]}" if res else "?"
            bright_s = f"mean={bright:.1f}" if bright is not None else ""
            print(f"  index {index}  {name:9s} -> {status}   {res_s}  {bright_s}")
            if status.startswith("OK") and "BLACK" not in status:
                any_ok = True
    print()
    if any_ok:
        print("At least one combo works. Put its INDEX in config.yaml -> "
              "capture.camera_index (the backend is chosen automatically).")
    else:
        print("No working camera found. Checklist:")
        print("  1. Close any app using the camera (Zoom, Teams, Chrome tab, "
              "Windows Camera app) - only ONE app can use it at a time.")
        print("  2. Windows Settings > Privacy & security > Camera: allow apps "
              "+ allow desktop apps.")
        print("  3. Check the webcam isn't physically covered / has no privacy shutter.")
        print("  4. Try unplugging/replugging a USB webcam, or reboot.")


if __name__ == "__main__":
    main()
