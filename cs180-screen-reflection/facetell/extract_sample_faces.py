"""Turn the FaceTell sample videos into masked face crops, using THEIR MaskRCNN wrapper.

    python -m facetell.extract_sample_faces --every 30          # 1 frame / second
    python -m facetell.extract_sample_faces --every 30 --limit 5   # quick timing test

Mirrors their get_videos.py + get_pictures_m.py (60 s per app, in their app order;
person mask from Mask R-CNN validated by a Haar face check; background zeroed;
cropped to the mask's box) with three deliberate differences:
  * never deletes or rewrites the source videos (their script removes each video),
  * reads frames straight from the category video instead of writing 60 s clips,
  * `--every` is configurable (theirs is 8); Mask R-CNN on CPU is slow.
Output layout is the one their test script expects:
    <out>/<Category>/<App>/<stem>_frame_<n>.png
Their super-resolution step (CAMixerSR) is NOT applied here.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .ft_common import CATEGORY_APPS, DEFAULT_ARTIFACT, their_maskrcnn

SEGMENT_SECONDS = 60


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    ap.add_argument("--out", type=Path, default=DEFAULT_ARTIFACT.parent / "faces")
    ap.add_argument("--every", type=int, default=30, help="keep one frame every N frames")
    ap.add_argument("--limit", type=int, default=0, help="stop after N saved frames (timing test)")
    ap.add_argument("--default-res", action="store_true",
                    help="let Mask R-CNN resize frames to its default 800px short side, exactly "
                         "as their script does (2-3x slower on CPU). Default: the video's own size.")
    args = ap.parse_args()
    args.native_res = not args.default_res

    # Ask Windows not to idle-sleep while this runs (released automatically on exit).
    # It cannot stop a sleep caused by closing the lid.
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass

    MaskRCNN = their_maskrcnn(args.artifact)
    seg = MaskRCNN()
    seg.eval()
    torch.set_grad_enabled(False)

    videos = sorted((args.artifact / "data" / "Sample Dataset").glob("*/*.mp4"))
    saved = skipped = 0
    t0 = time.time()
    for vp in videos:
        category = vp.parent.name
        apps = CATEGORY_APPS[category]
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        if args.native_res:
            seg.model.transform.min_size = (h,)
            seg.model.transform.max_size = max(h, w)
        per_seg = int(fps * SEGMENT_SECONDS)
        print(f"[{category}] {n} frames, {len(apps)} apps", flush=True)
        for idx in range(args.every, n + 1, args.every):
            seg_i = (idx - 1) // per_seg
            if seg_i >= len(apps):
                break                      # tail beyond the last full app minute
            app = apps[seg_i]
            out_dir = args.out / category / app
            out_path = out_dir / f"{vp.stem}_frame_{idx:06d}.png"
            if out_path.exists():
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx - 1)
            ok, frame = cap.read()
            if not ok:
                break
            tensor = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1))).float().div(255).unsqueeze(0)
            res = seg(tensor, frame)       # same call as their get_pictures_m.py (BGR tensor, as they do)
            if res is None:
                skipped += 1
                continue
            mask, _, left, right, top, bottom = res
            masked = (frame * np.transpose(mask, (1, 2, 0))).astype(np.uint8)
            crop = masked[top:bottom, left:right]
            if crop.size == 0:
                skipped += 1
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), crop)
            saved += 1
            if saved % 25 == 0:
                el = time.time() - t0
                print(f"  saved {saved}  skipped {skipped}  {el / saved:.2f}s/frame", flush=True)
            if args.limit and saved >= args.limit:
                break
        cap.release()
        if args.limit and saved >= args.limit:
            break
    print(f"done: saved {saved}, skipped (no face) {skipped}, {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
