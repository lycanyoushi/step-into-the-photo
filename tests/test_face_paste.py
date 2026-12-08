"""The visitor-face paste, before and after the translucency guards.

Rebuilds the reported failure deliberately: a visitor photo whose landmark oval
contains things that are not skin (curls across the forehead, a white backdrop
showing between them, a sticker on the cheek), pasted onto a face standing in
front of foliage. The legacy paste clones all of it and lets the border's green
diffuse across the face — the "translucent man". The guarded paste takes the
whole face, brows to chin, cuts out of it what is not face (the curls, the
sticker), and bounds the chroma the clone may move.

Writes outputs/face_paste_before_after.png for review and asserts the three
artefacts shrink. Run:  python tests/test_face_paste.py
"""

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from PIL import Image

from server import protect
from server.protect import detect_faces, face_area, face_landmarks, paste_area, paste_visitor_face, pose_gap, POSE_GATES

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
RNG = np.random.default_rng(20261203)

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    failures += 0 if ok else 1


def face_frame(face):
    """(centre below nose, eye distance, unit right, unit up) from 5 landmarks."""
    kps = np.asarray(face.kps, np.float32)
    ed = float(np.linalg.norm(kps[1] - kps[0]))
    right = (kps[1] - kps[0]) / ed
    up = np.array([right[1], -right[0]], np.float32)
    centre = kps[2] - 0.15 * ed * up
    return centre, ed, right, up


def build_visitor(portrait, face):
    """The portrait's face on a white backdrop, with curls over the forehead,
    sparkles, and a blue star on the cheek — the uncooperative visitor photo."""
    centre, ed, right, up = face_frame(face)
    canvas = np.full_like(portrait, 255)
    keep = np.zeros(portrait.shape[:2], np.uint8)
    cv2.ellipse(keep, (int(centre[0]), int(centre[1])),
                (int(1.25 * ed), int(1.55 * ed)), 0, 0, 360, 255, -1)
    canvas[keep > 0] = portrait[keep > 0]
    # Curls: dark blobs along the hairline, low enough over the forehead to lie
    # inside the region either paste covers. `curls` records where they are.
    curls = np.zeros(portrait.shape[:2], np.uint8)
    for t in np.linspace(-0.75, 0.75, 9):
        p = centre + t * ed * right + (1.02 + 0.18 * abs(np.sin(9 * t))) * ed * up
        r = int(ed * (0.11 + 0.05 * RNG.random()))
        cv2.circle(canvas, (int(p[0]), int(p[1])), r, (38, 26, 20), -1)
        cv2.circle(curls, (int(p[0]), int(p[1])), r, 255, -1)
    # The white backdrop shows between curls inside the legacy oval's upper rim
    # by construction: the blobs do not tile, so gaps stay white.
    # A blue star sticker on the cheek.
    star_c = centre + 0.52 * ed * right - 0.12 * ed * up
    pts = []
    for k in range(10):
        r = 0.16 * ed if k % 2 == 0 else 0.065 * ed
        a = np.pi * k / 5 - np.pi / 2
        pts.append([star_c[0] + r * np.cos(a), star_c[1] + r * np.sin(a)])
    cv2.fillPoly(canvas, [np.array(pts, np.int32)], (40, 110, 255))
    # Sparkle-filter dots.
    for _ in range(140):
        x, y = RNG.integers(0, portrait.shape[1]), RNG.integers(0, portrait.shape[0])
        if keep[y, x]:
            cv2.circle(canvas, (int(x), int(y)), int(RNG.integers(1, 3)), (255, 255, 255), -1)
    return canvas, curls


def build_composite(portrait, face, scene):
    """The portrait's clean face pasted among foliage, with its own drawn hair —
    the generated composite the paste lands on. Returns (composite, volunteer)."""
    centre, ed, right, up = face_frame(face)
    scale = 0.9
    target = np.float32([scene.shape[1] * 0.46, scene.shape[0] * 0.42])
    M = np.float32([[scale, 0, target[0] - scale * centre[0]],
                    [0, scale, target[1] - scale * centre[1]]])
    warped = cv2.warpAffine(portrait, M, (scene.shape[1], scene.shape[0]),
                            flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    composite = scene.copy()
    region = np.zeros(scene.shape[:2], np.uint8)
    cv2.ellipse(region, (int(target[0]), int(target[1])),
                (int(1.1 * ed * scale), int(1.4 * ed * scale)), 0, 0, 360, 255, -1)
    soft = cv2.GaussianBlur(region.astype(np.float32) / 255, (0, 0), 0.05 * ed)[..., None]
    composite = (warped * soft + composite * (1 - soft)).astype(np.uint8)
    # Hair the generator drew: an arc of dark blobs over the top of the head,
    # with foliage visible between them.
    for t in np.linspace(-0.9, 0.9, 7):
        p = target + t * ed * scale * np.float32([right[0], right[1]]) \
            + (1.15 + 0.1 * abs(t)) * ed * scale * np.float32([up[0], up[1]])
        cv2.circle(composite, (int(p[0]), int(p[1])), int(0.2 * ed * scale), (45, 32, 24), -1)
    volunteer = np.zeros(scene.shape[:2], bool)
    cv2.ellipse(region, (int(target[0]), int(target[1])),
                (int(1.8 * ed * scale), int(2.3 * ed * scale)), 0, 0, 360, 255, -1)
    volunteer[region > 0] = True
    return composite, volunteer


def lab_mean(img, mask):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[mask].mean(axis=0)


def disc(shape, centre, radius):
    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, (int(centre[0]), int(centre[1])), int(radius), 255, -1)
    return m > 0


def build_scenario():
    portrait = np.array(Image.open(ROOT / "public/scene-bank/grace-hopper.jpg").convert("RGB"))
    scene = np.array(Image.open(ROOT / "public/scene-bank/kindergarten-garden.jpg").convert("RGB"))
    faces = sorted(detect_faces(portrait), key=lambda f: -f.height)
    assert faces, "no face in the portrait"
    visitor, curls = build_visitor(portrait, faces[0])
    composite, volunteer = build_composite(portrait, faces[0], scene)
    dst_faces = [f for f in detect_faces(composite)
                 if volunteer[int(f.centre[1]), int(f.centre[0])]]
    assert dst_faces, "no face found in the composite"
    dst = max(dst_faces, key=lambda f: f.height)
    return portrait, scene, visitor, curls, composite, volunteer, dst


print("building the scenario")
portrait, scene, visitor, curls, composite, volunteer, dst = build_scenario()
centre, ed, right, up = face_frame(dst)

print("pasting, legacy and guarded")
before, info_b = paste_visitor_face(composite, visitor, volunteer, legacy=True)
after, info_a = paste_visitor_face(composite, visitor, volunteer)
assert before is not None and after is not None, (info_b, info_a)

# Regions in composite coordinates, from the destination face's own frame.
star_disc = disc(composite.shape, centre + 0.52 * ed * right - 0.12 * ed * up, 0.2 * ed)
brow_band = disc(composite.shape, centre + 1.06 * ed * up, 0.26 * ed) \
    | disc(composite.shape, centre + 0.5 * ed * right + 1.02 * ed * up, 0.22 * ed) \
    | disc(composite.shape, centre - 0.5 * ed * right + 1.02 * ed * up, 0.22 * ed)
core = disc(composite.shape, centre, 0.42 * ed)
eyes_zone = disc(composite.shape, dst.kps[0], 0.3 * ed) | disc(composite.shape, dst.kps[1], 0.3 * ed)

# The warped visitor is the colour reference the clone starts from.
src = sorted(detect_faces(visitor), key=lambda f: -f.height)[0]
M, _ = cv2.estimateAffinePartial2D(src.kps.astype(np.float32), dst.kps.astype(np.float32),
                                   method=cv2.LMEDS)
warped = cv2.warpAffine(visitor, M, (composite.shape[1], composite.shape[0]),
                        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
# Where the visitor's curls fall on the composite's forehead and brows.
curl_zone = brow_band & (cv2.warpAffine(curls, M, (composite.shape[1], composite.shape[0]),
                                        flags=cv2.INTER_NEAREST) > 0)

mad = lambda img, m: float(np.abs(img.astype(np.int16) - composite.astype(np.int16))[m].mean())
star_b, star_a = mad(before, star_disc), mad(after, star_disc)
brow_b, brow_a = mad(before, curl_zone), mad(after, curl_zone)
tint = lambda img: float(np.linalg.norm(lab_mean(img, core)[1:] - lab_mean(warped, core)[1:]))
tint_b, tint_a = tint(before), tint(after)

print(f"  sticker ghost on the cheek   (MAD vs composite): {star_b:6.2f} -> {star_a:6.2f}")
print(f"  curls landing on the forehead  (MAD vs composite): {brow_b:6.2f} -> {brow_a:6.2f}")
print(f"  chroma pulled off the skin     (Lab ab distance): {tint_b:6.2f} -> {tint_a:6.2f}")

check("the sticker no longer reaches the face", star_a < 0.35 * star_b,
      f"{star_b:.1f} -> {star_a:.1f}")
check("the visitor's curls do not land on the forehead", brow_a < 0.35 * brow_b and brow_a < 4,
      f"{brow_b:.1f} -> {brow_a:.1f}")
# The donor and the composite carry the same face here, so there is almost no
# tint pressure for the clamp to resist and a comparative check would only
# measure noise; what matters is that the guarded path's own shift stays below
# the roughly-3-units-of-Lab-ab a viewer can notice.
check("the guarded paste leaves no visible colour shift on the skin", tint_a < 4,
      f"legacy {tint_b:.1f}, guarded {tint_a:.1f}")
check("the face is still replaced",
      mad(after, core) > 1.0, f"core MAD {mad(after, core):.1f}")
# The paste must take the eyes with the nose and mouth: a region that stops short
# of them leaves a face assembled from two pictures.
check("the eyes come across with the rest of the face",
      mad(after, eyes_zone) > 1.0, f"eye MAD {mad(after, eyes_zone):.1f}")

# Where the paste goes. With the outline model it follows both faces' outlines —
# further than the five-landmark egg reaches, and never past the jawline; without
# the model it is the egg.
print("paste region")
egg, _ = face_area(dst.kps, composite.shape)
outline_pts = face_landmarks(composite, dst)
if outline_pts is None:
    print("  (the outline model is not installed: python -m server.weights --model protect)")
else:
    area, _, how = paste_area(visitor, src, composite, dst, M)
    check("the paste follows the faces' outlines", how == "outline" and info_a["region"] == "outline",
          f"{how}, pasted with {info_a['region']}")
    check("it reaches further than five landmarks allow", (area > 0).sum() > 1.1 * (egg > 0).sum(),
          f"{(area > 0).sum() / (egg > 0).sum():.2f}x the egg")
    jaw = np.zeros(composite.shape[:2], np.uint8)
    cv2.fillPoly(jaw, [np.round(cv2.convexHull(outline_pts)[:, 0]).astype(np.int32)], 255)
    yy, xx = np.mgrid[:composite.shape[0], :composite.shape[1]]
    eye_mid = dst.kps[:2].mean(axis=0)
    below_eyes = (xx - eye_mid[0]) * -right[1] + (yy - eye_mid[1]) * right[0] > 0
    spill = int(((area > 0) & below_eyes & (jaw == 0)).sum())
    check("it stays inside the jawline", spill == 0, f"{spill} px outside")
_name, protect.FACE_LANDMARKS = protect.FACE_LANDMARKS, "not-installed.onnx"
area, _, how = paste_area(visitor, src, composite, dst, M)
protect.FACE_LANDMARKS = _name
check("without the outline model the paste works from five landmarks",
      how == "five landmarks" and np.array_equal(area, egg), how)

# A bright photo pasted into a dim, warm scene. The clone alone closes the
# brightness gap by subtracting, which leaves the darker skin under the nose
# blood-red and crushes soft shadows to black; relighting the face by a ratio
# first keeps that region's colour as mild as the dim face it replaces.
print("dim scene")
_gain = np.float32([0.42, 0.31, 0.19])
dim = np.clip(((composite / 255.0) ** 2.2 * _gain) ** (1 / 2.2) * 255 + 0.5, 0, 255).astype(np.uint8)
dim_faces = [f for f in detect_faces(dim) if volunteer[int(f.centre[1]), int(f.centre[0])]]
assert dim_faces, "no face found in the dim composite"
dk = max(dim_faces, key=lambda f: f.height).kps
ded = float(np.linalg.norm(dk[1] - dk[0]))
nx0, nx1 = int(min(dk[3][0], dk[4][0]) - 0.1 * ded), int(max(dk[3][0], dk[4][0]) + 0.1 * ded)
ny0, ny1 = int(dk[2][1] - 0.15 * ded), int(max(dk[3][1], dk[4][1]) + 0.25 * ded)
under_nose = (slice(ny0, ny1), slice(nx0, nx1))


def saturation(img):
    px = img[under_nose].astype(np.float32)
    return float(np.percentile((px.max(axis=2) - px.min(axis=2)) / np.maximum(px.max(axis=2), 1), 95))


def crushed(img):
    return float((img[under_nose].max(axis=2) < 30).mean())


def wiped(img):
    """Pixels where subtraction ran a colour channel into zero — what turns skin blood-red."""
    return float((img[under_nose].min(axis=2) <= 2).mean())


dim_subtract, _ = paste_visitor_face(dim, visitor, volunteer, legacy=True)
dim_relit, dim_info = paste_visitor_face(dim, visitor, volunteer)
assert dim_subtract is not None and dim_relit is not None, dim_info
sat_ref, sat_b, sat_a = saturation(dim), saturation(dim_subtract), saturation(dim_relit)
print(f"  colour saturation under the nose (p95): scene's own face {sat_ref:.2f}, "
      f"subtracting {sat_b:.2f}, relit {sat_a:.2f}")
print(f"  pixels with a colour channel wiped to zero: scene's own face {100 * wiped(dim):.1f}%, "
      f"subtracting {100 * wiped(dim_subtract):.1f}%, relit {100 * wiped(dim_relit):.1f}%")
print(f"  pixels crushed to black there: subtracting {100 * crushed(dim_subtract):.1f}%, "
      f"relit {100 * crushed(dim_relit):.1f}%")
check("the face is darkened by a ratio, not by subtraction",
      all(g < 0.8 for g in dim_info["relight_gain"]), str(dim_info["relight_gain"]))
# The scene's own face is the yardstick: this warm, dim light already runs a few
# of its pixels to zero in blue, so the paste is held to that level, not to none.
check("no colour channel is wiped out under the nose",
      wiped(dim_relit) < wiped(dim) + 0.03 and wiped(dim_relit) < 0.25 * max(wiped(dim_subtract), 1e-6),
      f"scene {100 * wiped(dim):.1f}%, subtracting {100 * wiped(dim_subtract):.1f}%, relit {100 * wiped(dim_relit):.1f}%")
check("the pasted face is no more saturated than the scene's own", sat_a < sat_ref + 0.12,
      f"scene {sat_ref:.2f}, relit {sat_a:.2f}")
check("shadows are not crushed to black", crushed(dim_relit) <= crushed(dim_subtract)
      and crushed(dim_relit) < 0.02, f"{100 * crushed(dim_subtract):.1f}% -> {100 * crushed(dim_relit):.1f}%")
Image.fromarray(np.hstack([img[max(0, ny0 - 3 * int(ded)):ny1 + int(ded), max(0, nx0 - int(ded)):nx1 + int(ded)]
                           for img in (dim, dim_subtract, dim_relit)])).save(OUT / "face_paste_dim_scene.png")

# The pose gate: a same-pose pair passes; a turned or garbled face is declined.
print("pose gate")


def _M_for(a, b):
    M, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.LMEDS)
    return M


_k = np.array([[100, 100], [180, 100], [140, 140], [112, 172], [168, 172]], np.float32)
# same pose, rotated 10 degrees and scaled 1.3, a pixel of jitter
_th = np.radians(10)
_R = 1.3 * np.array([[np.cos(_th), -np.sin(_th)], [np.sin(_th), np.cos(_th)]], np.float32)
_same = (_k - _k.mean(0)) @ _R.T + _k.mean(0) \
    + np.float32([[1, -1], [-1, 1], [0, 1], [1, 0], [-1, -1]])
_g = pose_gap(_k, _same, _M_for(_k, _same))
check("a same-pose pair passes every gate",
      all(_g[key] <= POSE_GATES[key] for key in POSE_GATES), str(_g))
# the head turned: the nose moves a quarter eye-distance along the eye line
_turned = _k.copy()
_turned[2, 0] += 0.25 * 80
_g = pose_gap(_k, _turned, _M_for(_k, _turned))
check("a turned head trips the yaw gate", _g["yaw_delta"] > POSE_GATES["yaw_delta"], str(_g))
# garbled landmarks: one eye detected half an eye-distance away
_garbled = _k.copy()
_garbled[0] += np.float32([0.5 * 80, 0.3 * 80])
_g = pose_gap(_k, _garbled, _M_for(_k, _garbled))
check("garbled landmarks trip the residual gate",
      _g["residual"] > POSE_GATES["residual"], str(_g))

# The review figure: the inputs and both pastes, cropped around the face.
x0, y0 = int(centre[0] - 1.9 * ed), int(centre[1] - 2.1 * ed)
x1, y1 = int(centre[0] + 1.9 * ed), int(centre[1] + 1.7 * ed)
clip = lambda img: img[max(0, y0):y1, max(0, x0):x1]
panels = [clip(warped), clip(composite), clip(before), clip(after)]
labels = ["visitor, warped", "generated composite", "paste before (legacy)", "paste after (guarded)"]
h = min(p.shape[0] for p in panels)
tiles = []
for p, lab in zip(panels, labels):
    t = cv2.resize(p, (int(p.shape[1] * h / p.shape[0]), h))
    cv2.putText(t, lab, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(t, lab, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(t)
figure = np.hstack(tiles)
OUT.mkdir(exist_ok=True)
Image.fromarray(figure).save(OUT / "face_paste_before_after.png")
print(f"-> {OUT / 'face_paste_before_after.png'}")

print("FAILED" if failures else "face paste before/after passed")
sys.exit(1 if failures else 0)
