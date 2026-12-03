"""protect_scene: keep a whole-scene edit, restore every original person.

Simulates a scene edit on a library photograph — a warm golden grade, a small
shift (as generators produce), and replicate-smeared borders — and checks that
the edit is kept, the people come back, grading moves their colour without
moving their identity, and the smeared border falls back to the original.
Run:  python tests/test_scene_protect.py
"""

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from PIL import Image

from server.protect import protect_scene, people_masks, detect_faces, embed

ROOT = pathlib.Path(__file__).resolve().parent.parent
failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    failures += 0 if ok else 1


orig = np.array(Image.open(ROOT / "public/scene-bank/spacelab-crew.jpg").convert("RGB"))
h, w = orig.shape[:2]

# The simulated edit: golden grade + 6 px shift + the shift's replicated border.
grade = np.clip(orig.astype(np.float32) * [1.14, 1.0, 0.72] + [16, 6, 0], 0, 255).astype(np.uint8)
M = np.float32([[1, 0, 6], [0, 1, 4]])
generated = cv2.warpAffine(grade, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

out, metrics, _masks, _base = protect_scene(orig, generated, grade=True)
out_exact, m_exact, _m2, _b2 = protect_scene(orig, generated, grade=False)

union = np.zeros((h, w), np.uint8)
for m, _ in people_masks(orig):
    union |= m.astype(np.uint8) * 255
inner = cv2.erode(union, np.ones((15, 15), np.uint8)) > 0
outside = cv2.dilate(union, np.ones((31, 31), np.uint8)) == 0

mad = lambda a, b, sel: float(np.abs(a.astype(np.int16) - b.astype(np.int16))[sel].mean())

check("alignment recovered the shift", metrics["alignment"]["method"] == "homography",
      str(metrics["alignment"].get("shift_px")))
check("the edit is kept outside the people", mad(out, orig, outside) > 8,
      f"MAD vs original {mad(out, orig, outside):.1f}")
check("ungraded people come back bit-near-exact", mad(out_exact, orig, inner) < 1.5,
      f"MAD {mad(out_exact, orig, inner):.1f}")
check("graded people take the edit's colour", mad(out, orig, inner) > 5,
      f"MAD {mad(out, orig, inner):.1f}")
sims = metrics["arcface_restored"]
check("grading leaves identity in place", len(sims) >= 2 and min(sims) > 0.95, str(sims))
# The warp's replicated border: protect_scene must hand those rows back to the
# original. People standing at the photo's edge are graded on purpose, so the
# check looks at the border away from them.
border = np.zeros((h, w), bool)
border[h - 3:, :] = True
border &= outside
check("no replicated-border smear survives", mad(out, orig, border) < 1.5,
      f"bottom rows (outside people) MAD {mad(out, orig, border):.2f}")

print("FAILED" if failures else "scene protect passed")
sys.exit(1 if failures else 0)
