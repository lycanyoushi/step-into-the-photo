"""Protect the original people in a generative composite, and measure what that protects.

A generative editor (FLUX Kontext, Qwen-Image-Edit, ...) given the photograph, a
picture of the visitor and a prompt usually makes the visitor look right, but it
redraws the whole picture: the people who were already there drift too. Here the
model's picture is aligned back onto the original, the visitor is found in it,
and only the visitor plus a thin band around them is taken from the model.
Everywhere else, and over every original person the visitor does not cover, the
original pixels are kept exactly.

Then, for every original person, we measure how far they drifted with and without
that protection: ArcFace identity similarity on the face, and pixel difference over
the person. For the visitor we measure the opposite: how much the inserted person
looks like the photo of the visitor.

    python -m server.protect --scene s.jpg --visitor v.jpg --generated g.png --out outputs/protect/x
    python -m server.protect --scene s.jpg --visitor v.jpg --prompt "behind the woman" --model kontext

Needs: python -m server.weights --model protect   (DETR panoptic, SCRFD, ArcFace)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from server.weights import FACE_DETECT, FACE_ID, FACE_LANDMARKS, PEOPLE, weight_path

PERSON = 1  # COCO panoptic label id
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)

_sessions: dict[str, object] = {}


def _session(name):
    if name not in _sessions:
        import onnxruntime as ort
        path = weight_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"{name} is missing. Run: python -m server.weights --model protect")
        _sessions[name] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return _sessions[name]


def available():
    return all(weight_path(n).is_file() for n in (PEOPLE, FACE_DETECT, FACE_ID))


# --------------------------------------------------------------------------- people
def people_masks(rgb, threshold=0.8):
    """Person instances from DETR panoptic: list of (bool mask at image size, score)."""
    h, w = rgb.shape[:2]
    k = 800 / min(h, w)
    if max(h, w) * k > 1333:
        k = 1333 / max(h, w)
    H, W = max(32, round(h * k)), max(32, round(w * k))
    x = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    logits, _, masks = _session(PEOPLE).run(None, {"pixel_values": x, "pixel_mask": np.ones((1, 64, 64), np.int64)})
    logits = logits[0]
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    scores, labels = p[:, :-1].max(1), p[:, :-1].argmax(1)
    keep = np.where(scores > 0.85)[0]  # every confident segment, people and the rest
    if not len(keep):
        return []
    m = 1 / (1 + np.exp(-np.clip(masks[0][keep], -40, 40)))  # (K, H/4, W/4)
    owner = (scores[keep][:, None, None] * m).argmax(0)  # panoptic: each pixel to one segment
    out = []
    for j, q in enumerate(keep):
        if labels[q] != PERSON or scores[q] < threshold:
            continue
        own = (owner == j) & (m[j] > 0.5)
        if own.sum() < 20 or own.sum() < 0.6 * (m[j] > 0.5).sum():
            continue
        soft = cv2.resize(own.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        out.append((soft > 0.5, float(scores[q])))
    return out


# --------------------------------------------------------------------------- faces
@dataclass
class Face:
    box: np.ndarray  # x0, y0, x1, y1
    kps: np.ndarray  # 5 x 2
    score: float
    embedding: np.ndarray | None = field(default=None, repr=False)

    @property
    def centre(self):
        return (self.box[:2] + self.box[2:]) / 2

    @property
    def height(self):
        return float(self.box[3] - self.box[1])


def _scrfd(rgb, ox=0, oy=0, threshold=0.5):
    h, w = rgb.shape[:2]
    s = 640 / max(h, w)
    nh, nw = round(h * s), round(w * s)
    pad = np.zeros((640, 640, 3), np.float32)
    pad[:nh, :nw] = cv2.resize(rgb, (nw, nh))
    blob = ((pad - 127.5) / 128).transpose(2, 0, 1)[None].astype(np.float32)
    sess = _session(FACE_DETECT)
    outs = sess.run(None, {sess.get_inputs()[0].name: blob})
    boxes, kpss, scores = [], [], []
    for i, stride in enumerate((8, 16, 32)):
        sc, bb, kp = outs[i][:, 0], outs[i + 3] * stride, outs[i + 6] * stride
        n = 640 // stride
        cy, cx = np.mgrid[:n, :n]
        centres = np.repeat(np.stack([cx, cy], -1).reshape(-1, 2) * stride, 2, axis=0).astype(np.float32)
        keep = sc >= threshold
        c = centres[keep]
        b = bb[keep]
        boxes.append(np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], 1))
        kpss.append(c[:, None] + kp[keep].reshape(-1, 5, 2))
        scores.append(sc[keep])
    boxes = np.concatenate(boxes) / s + [ox, oy, ox, oy]
    kpss = np.concatenate(kpss) / s + [ox, oy]
    return boxes, kpss, np.concatenate(scores)


def detect_faces(rgb, threshold=0.5, min_size=12):
    """SCRFD on the whole picture and, for large pictures, on overlapping tiles too."""
    h, w = rgb.shape[:2]
    parts = [_scrfd(rgb, threshold=threshold)]
    if max(h, w) > 1100:
        th, tw = h // 2 + h // 6, w // 2 + w // 6
        for y in (0, h - th):
            for x in (0, w - tw):
                parts.append(_scrfd(rgb[y:y + th, x:x + tw], x, y, threshold))
    boxes = np.concatenate([p[0] for p in parts])
    kps = np.concatenate([p[1] for p in parts])
    scores = np.concatenate([p[2] for p in parts])
    if not len(boxes):
        return []
    xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
    idx = cv2.dnn.NMSBoxes(xywh, scores.tolist(), threshold, 0.4)
    faces = [Face(boxes[i], kps[i], float(scores[i])) for i in np.array(idx).reshape(-1)]
    return [f for f in faces if f.height >= min_size]


def embed(rgb, kps):
    """ArcFace embedding (unit vector) of the face at these 5 landmarks."""
    M, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS)
    if M is None:
        return None
    crop = cv2.warpAffine(rgb, M, (112, 112), borderValue=0)
    blob = ((crop.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    sess = _session(FACE_ID)
    e = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0]
    return e / (np.linalg.norm(e) + 1e-9)


def face_crop(rgb, face, size=112, margin=0.6):
    """A square crop around a face, for figures."""
    c, hgt = face.centre, face.height * (1 + margin)
    x0, y0 = int(c[0] - hgt / 2), int(c[1] - hgt / 2)
    x1, y1 = x0 + int(hgt), y0 + int(hgt)
    H, W = rgb.shape[:2]
    top, left = max(0, -y0), max(0, -x0)
    pad = cv2.copyMakeBorder(rgb, top, max(0, y1 - H), left, max(0, x1 - W), cv2.BORDER_CONSTANT)
    crop = pad[y0 + top: y1 + top, x0 + left: x1 + left]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA) if crop.size else np.zeros((size, size, 3), np.uint8)


# --------------------------------------------------------------------------- alignment
def align(generated, original):
    """Warp the generated picture into the original's frame (SIFT + RANSAC homography).

    The model may change resolution, crop a little or shift the whole scene; the new
    person is simply an outlier to RANSAC. Falls back to a plain resize."""
    h, w = original.shape[:2]
    g = cv2.resize(generated, (w, round(generated.shape[0] * w / generated.shape[1])), interpolation=cv2.INTER_AREA)
    info = {"method": "resize", "inliers": 0}
    try:
        sift = cv2.SIFT_create(4000)
        k = min(1.0, 1400 / max(h, w))
        small = lambda im: cv2.cvtColor(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        ka, da = sift.detectAndCompute(small(g), None)
        kb, db = sift.detectAndCompute(small(original), None)
        if da is not None and db is not None and len(ka) > 20 and len(kb) > 20:
            matches = cv2.BFMatcher().knnMatch(da, db, k=2)
            good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
            if len(good) >= 25:
                cv2.setRNGSeed(0)  # RANSAC: the same answer on every run
                src = np.float32([ka[m.queryIdx].pt for m in good]) / k
                dst = np.float32([kb[m.trainIdx].pt for m in good]) / k
                H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0 / k, maxIters=5000, confidence=0.999)
                n = int(inl.sum()) if inl is not None else 0
                # Reject wild fits: a re-render should be close to a similarity.
                if H is not None and n >= 20 and abs(np.linalg.det(H[:2, :2]) - 1) < 0.25:
                    err = np.linalg.norm(cv2.perspectiveTransform(src[inl.ravel() > 0][None], H)[0] - dst[inl.ravel() > 0], axis=1)
                    warped = cv2.warpPerspective(g, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    return warped, {"method": "homography", "inliers": n, "matches": len(good),
                                    "residual_px": round(float(np.median(err)), 2),
                                    "shift_px": [round(float(H[0, 2]), 1), round(float(H[1, 2]), 1)],
                                    "scale": round(float(np.sqrt(abs(np.linalg.det(H[:2, :2])))), 4),
                                    "H": H.tolist(), "warped_from": [int(g.shape[0]), int(g.shape[1])]}
    except cv2.error:
        pass
    return cv2.resize(generated, (w, h), interpolation=cv2.INTER_AREA), info


def match_tone(generated, original, mask):
    """Affine colour map generated -> original fitted on background pixels (mask True)."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 500:
        return generated.copy(), None
    pick = np.random.default_rng(0).choice(len(ys), min(len(ys), 60000), replace=False)
    a = generated[ys[pick], xs[pick]].astype(np.float32)
    b = original[ys[pick], xs[pick]].astype(np.float32)
    A = np.column_stack([a, np.ones(len(a), np.float32)])
    M, *_ = np.linalg.lstsq(A, b, rcond=None)
    out = np.column_stack([generated.reshape(-1, 3).astype(np.float32), np.ones(generated.shape[0] * generated.shape[1], np.float32)]) @ M
    return np.clip(out, 0, 255).reshape(generated.shape).astype(np.uint8), M


# --------------------------------------------------------------------------- compose
def pyramid_blend(a, b, alpha, levels=5):
    """Laplacian-pyramid blend: alpha=1 takes b. Hides seams from small colour drift."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    m = alpha.astype(np.float32)[..., None]
    ga, gb, gm = [a], [b], [m]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1])[..., None] if gm[-1].ndim == 3 else cv2.pyrDown(gm[-1]))
    out = ga[-1] * (1 - gm[-1]) + gb[-1] * gm[-1]
    for i in range(levels - 1, -1, -1):
        size = (ga[i].shape[1], ga[i].shape[0])
        la = ga[i] - cv2.pyrUp(ga[i + 1], dstsize=size)
        lb = gb[i] - cv2.pyrUp(gb[i + 1], dstsize=size)
        gmi = gm[i] if gm[i].ndim == 3 else gm[i][..., None]
        out = cv2.pyrUp(out, dstsize=size) + la * (1 - gmi) + lb * gmi
    return np.clip(out, 0, 255).astype(np.uint8)


def _overlap(a, b):
    inter = (a & b).sum()
    return inter / max(1, a.sum())


@dataclass
class Result:
    original: np.ndarray
    generated: np.ndarray        # aligned to the original
    protected: np.ndarray
    alpha: np.ndarray            # 0..1, where the generated picture was used
    volunteer: np.ndarray        # bool mask
    originals: list              # bool masks of the original people
    metrics: dict
    faces: dict = field(default_factory=dict, repr=False)


def protect(original, generated, visitor=None, band=0.012, tone=True):
    """original, generated, visitor: RGB uint8. band: fraction of the image diagonal."""
    h, w = original.shape[:2]
    gen, alignment = align(generated, original)

    orig_people = people_masks(original)
    gen_people = people_masks(gen)
    O = np.zeros((h, w), bool)
    for m, _ in orig_people:
        O |= m

    # The visitor's identity, if we have their photo.
    vis_emb = None
    if visitor is not None:
        vf = sorted(detect_faces(visitor), key=lambda f: -f.height)
        if vf:
            vis_emb = embed(visitor, vf[0].kps)

    gen_faces = detect_faces(gen)
    for f in gen_faces:
        f.embedding = embed(gen, f.kps)

    # Which generated people are new: mostly outside every original person, or
    # wearing the visitor's face.
    volunteer = np.zeros((h, w), bool)
    picked = []
    for i, (m, score) in enumerate(gen_people):
        new = 1 - _overlap(m, O)
        best = None
        for f in gen_faces:
            cx, cy = np.clip(f.centre.astype(int), [0, 0], [w - 1, h - 1])
            if m[cy, cx] and vis_emb is not None and f.embedding is not None:
                s = float(f.embedding @ vis_emb)
                best = s if best is None else max(best, s)
        # Face similarity alone is weak evidence: a redrawn original face can score
        # 0.3 against the visitor. It only decides when no person is clearly new
        # (the fallback below), and then picks a single best match.
        is_new = new > 0.5
        picked.append({"index": i, "new_fraction": round(float(new), 3),
                       "visitor_similarity": None if best is None else round(best, 3), "volunteer": bool(is_new)})
        if is_new:
            volunteer |= m

    # A model that rearranges the group to make room puts the visitor where an
    # original person stood, and may also change the visitor's face. Then take
    # the generated person whose face is the clear best match to the visitor.
    if not volunteer.any():
        ranked = sorted((p for p in picked if p["visitor_similarity"] is not None),
                        key=lambda p: -p["visitor_similarity"])
        if ranked and ranked[0]["visitor_similarity"] > 0.15 and (
                len(ranked) == 1 or ranked[0]["visitor_similarity"] - ranked[1]["visitor_similarity"] > 0.05):
            ranked[0]["volunteer"] = True
            ranked[0]["chosen_by"] = "best visitor face match"
            volunteer |= gen_people[ranked[0]["index"]][0]

    diag = float(np.hypot(h, w))
    r = max(2, int(round(band * diag)))
    if volunteer.any():
        # The segmenter's mask of the visitor arrives with small notches and
        # holes — a sliver of trouser missing where an original person's shoe
        # stood, a thin gap between fingers. Each such defect lands in
        # `protected_people` below and punches the original straight through
        # the visitor's body, which reads as a translucent limb. Close the
        # small notches and fill every enclosed hole: a person has none.
        v8 = volunteer.astype(np.uint8)
        v8 = cv2.morphologyEx(v8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        ff = v8.copy()
        cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
        v8[ff == 0] = 1
        volunteer = v8 > 0
    allowed = cv2.dilate(volunteer.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    protected_people = O & ~volunteer  # original people the visitor does not cover
    allowed &= ~protected_people
    alpha = cv2.GaussianBlur(allowed.astype(np.float32), (0, 0), max(1.0, r / 3))
    alpha[protected_people] = 0
    # The visitor's interior is opaque by definition; the feather belongs to the
    # band and the outline, never inside the body.
    core = cv2.erode(volunteer.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    alpha[core & ~protected_people] = 1.0
    alpha = np.clip(alpha, 0, 1)

    background = ~cv2.dilate((O | volunteer).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    source, tone_map = (match_tone(gen, original, background) if tone else (gen, None))
    out = pyramid_blend(original, source, alpha) if volunteer.any() else original.copy()
    exact = alpha <= 1e-3
    out[exact] = original[exact]  # outside the band: the original, pixel for pixel

    metrics = {
        "size": [w, h],
        "alignment": alignment,
        "band_px": r,
        "volunteer_found": bool(volunteer.any()),
        "volunteer_area_fraction": round(float(volunteer.mean()), 4),
        "changed_area_fraction": round(float((alpha > 1e-3).mean()), 4),
        "generated_people": picked,
        "tone_map": None if tone_map is None else np.round(tone_map, 4).tolist(),
    }
    metrics.update(measure(original, gen, out, orig_people, volunteer, gen_faces, vis_emb))
    return Result(original, gen, out, alpha, volunteer, [m for m, _ in orig_people], metrics)


# --------------------------------------------------------------------------- scene edits
def grade_to(original, reference, mask, bins=256):
    """Per-channel quantile map of `original` toward `reference`, inside `mask`.

    A histogram transfer rather than an affine fit, because an edit like golden
    hour bends the curve differently in shadows and highlights."""
    out = original.copy()
    sel = mask > 0
    if sel.sum() < 500:
        return out
    qs = np.linspace(0, 1, bins)
    for c in range(3):
        sq = np.quantile(original[..., c][sel].astype(np.float32), qs)
        rq = np.quantile(reference[..., c][sel].astype(np.float32), qs)
        out[..., c][sel] = np.clip(
            np.interp(original[..., c][sel].astype(np.float32), sq, rq), 0, 255).astype(np.uint8)
    return out


def protect_scene(original, generated, grade=True, feather=3.0):
    """Keep a whole-scene edit (a relight, a background swap), but restore every
    original person.

    The inverse of `protect`: there the model may touch only the visitor and a
    band; here it may touch everything EXCEPT the people. The generated picture
    is aligned onto the original, pixels outside the model's field after
    alignment fall back to the original (no replicated-border smear), and each
    original person is written back over the edit.

    With `grade`, the restored people take the edit's colour grade — a
    per-channel quantile map fitted from the people's original pixels to the
    model's rendering of those same people — so they stand in the new light
    while keeping their own geometry, texture and (measured) identity.

    Returns (image, metrics); metrics carry ArcFace original-vs-restored per
    face, which grading should leave near 1."""
    h, w = original.shape[:2]
    gen, alignment = align(generated, original)
    base = gen
    if "H" in alignment:
        gh, gw = alignment["warped_from"]
        valid = cv2.warpPerspective(np.full((gh, gw), 255, np.uint8),
                                    np.float64(alignment["H"]), (w, h)) > 127
        base = np.where(valid[..., None], gen, original)
    people = people_masks(original)
    union = np.zeros((h, w), np.uint8)
    for m, _ in people:
        union |= m.astype(np.uint8) * 255
    union = cv2.dilate(union, np.ones((9, 9), np.uint8))
    restored = grade_to(original, base, union) if grade else original
    soft = cv2.GaussianBlur(union.astype(np.float32) / 255, (0, 0), feather)[..., None]
    out = (restored * soft + base * (1 - soft)).astype(np.uint8)
    faces = []
    for f in detect_faces(original):
        cx, cy = np.clip(f.centre.astype(int), [0, 0], [w - 1, h - 1])
        if union[cy, cx]:
            a, b = embed(original, f.kps), embed(out, f.kps)
            if a is not None and b is not None:
                faces.append(round(float(a @ b), 3))
    metrics = {"size": [w, h], "alignment": {k: v for k, v in alignment.items() if k != "H"},
               "people": len(people), "restored_fraction": round(float((union > 0).mean()), 4),
               "graded": bool(grade), "arcface_restored": faces}
    return out, metrics, [m for m, _ in people], base


# --------------------------------------------------------------------------- visitor face
def face_region(kps, shape, feather=0.12, axes_scale=(0.95, 1.15)):
    """A soft inner-face mask (brows to chin, cheek to cheek) from 5 landmarks."""
    kps = np.asarray(kps, np.float32)
    eyes = kps[:2]
    ed = float(np.linalg.norm(eyes[1] - eyes[0]))
    angle = float(np.degrees(np.arctan2(eyes[1][1] - eyes[0][1], eyes[1][0] - eyes[0][0])))
    up = np.array([np.sin(np.radians(angle)), -np.cos(np.radians(angle))])  # towards the forehead
    centre = kps[2] - 0.15 * ed * up                                         # just below the nose
    axes = (int(round(axes_scale[0] * ed)), int(round(axes_scale[1] * ed)))
    mask = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(mask, (int(round(centre[0])), int(round(centre[1]))), axes, angle, 0, 360, 255, -1)
    k = max(1, int(feather * ed)) | 1
    return cv2.erode(mask, np.ones((k, k), np.uint8)), centre, ed


def _skin_trim(mask, warped, centre, ed, angle=0.0, tol=30.0, kps=None):
    """Keep only the oval pixels whose colour in the warped visitor photo is the
    visitor's own skin.

    The oval is placed by landmarks, so it does not know what it contains: a curl
    of hair across the forehead, the photo's backdrop showing between strands, or
    a sticker on the cheek all land inside it and would be cloned into the face.
    Skin is sampled where it is certain — a small core around the nose — and a
    pixel stays only while its colour sits within `tol` of that median in Lab.
    Eyes, brows and mouth differ from skin too, but they are the features the
    paste exists to carry, so enclosed non-skin regions are refilled — only where
    they belong: at the five landmarks (plus the brow line above the eyes). An
    enclosed region anywhere else on the face — a sticker on the cheek — is not a
    feature and stays removed."""
    core = np.zeros_like(mask)
    cv2.ellipse(core, (int(round(centre[0])), int(round(centre[1]))),
                (int(round(0.45 * ed)), int(round(0.55 * ed))), angle, 0, 360, 255, -1)
    lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)
    sample = lab[core > 0]
    if len(sample) < 25:
        return mask
    median = np.median(sample, axis=0)
    dist = np.linalg.norm(lab - median, axis=2)
    skin = ((dist < tol) & (mask > 0)).astype(np.uint8) * 255
    # A small close only: a wide one seals the thin arms of whatever was trimmed
    # (a sticker's points) back into the mask. Real feature gaps are refilled
    # selectively below instead.
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    skin[cv2.dilate((dist > tol + 18).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    skin |= core
    # Enclosed non-skin regions: flood the complement from the frame border; what
    # the flood cannot reach is surrounded by skin.
    inv = cv2.bitwise_not(skin)
    ff = inv.copy()
    h, w = skin.shape
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 0)
    holes = ff
    if kps is not None:
        # Keep a hole only where a facial feature belongs...
        feat = np.zeros_like(mask)
        kps = np.asarray(kps, np.float32)
        up = np.array([np.sin(np.radians(angle)), -np.cos(np.radians(angle))], np.float32)
        spots = [(kps[0], 0.30), (kps[1], 0.30),                     # eyes
                 (kps[0] + 0.28 * ed * up, 0.26), (kps[1] + 0.28 * ed * up, 0.26),  # brows
                 (kps[3], 0.24), (kps[4], 0.24),                     # mouth corners
                 ((kps[3] + kps[4]) / 2, 0.24)]                      # lips
        for p, r in spots:
            cv2.circle(feat, (int(round(p[0])), int(round(p[1]))), int(r * ed), 255, -1)
        holes = cv2.bitwise_and(holes, feat)
        # ...and only if it is COLOURED like one. Eyes, brows and lips are darker
        # or redder than the skin around them; nothing on a face is strongly
        # bluer or greener, so such a hole is an artefact (a sticker, a glint of
        # backdrop) that merely happens to sit near a landmark.
        n, labels = cv2.connectedComponents((holes > 0).astype(np.uint8), 8)
        for i in range(1, n):
            sel = labels == i
            dm = np.median(lab[sel], axis=0) - median
            if dm[2] < -25 or dm[1] < -25:
                holes[sel] = 0
    trimmed = cv2.bitwise_and(skin | holes, mask)
    # A trim that removed most of the oval means the sampling failed; keep the oval.
    return trimmed if trimmed.sum() > 0.35 * mask.sum() else mask


def pose_gap(src_kps, dst_kps, M):
    """How differently two faces are posed, from their 5 landmarks.

    A similarity transform can turn and scale a face in the picture plane, but
    it cannot turn a head: if the model drew the visitor looking another way,
    no similarity maps one set of landmarks onto the other. That shows up as
    fit residual, and as a change in where the nose sits relative to the eye
    line — `yaw` (nose off the eye midpoint, along the eye line, in units of
    eye distance) and `pitch` (nose drop below the eye line). All three are
    scale- and rotation-invariant."""
    src = np.asarray(src_kps, np.float32)
    dst = np.asarray(dst_kps, np.float32)

    def nose_frame(k):
        ed = float(np.linalg.norm(k[1] - k[0]))
        ex = (k[1] - k[0]) / ed
        mid = (k[0] + k[1]) / 2
        return (float(np.dot(k[2] - mid, ex) / ed),
                float(np.dot(k[2] - mid, np.array([-ex[1], ex[0]])) / ed))

    proj = (M[:, :2] @ src.T).T + M[:, 2]
    ed = float(np.linalg.norm(dst[1] - dst[0]))
    ys, ps = nose_frame(src)
    yd, pd = nose_frame(dst)
    return {"residual": round(float(np.linalg.norm(proj - dst, axis=1).mean() / ed), 3),
            "yaw_delta": round(abs(ys - yd), 3), "pitch_delta": round(abs(ps - pd), 3)}


# Measured on real pairs: a paste that worked read residual 0.045, yaw gap 0.015;
# frontal faces across the scene library sit within |yaw| 0.05 of each other,
# while visibly turned heads differ by 0.21-0.33.
POSE_GATES = {"residual": 0.085, "yaw_delta": 0.13, "pitch_delta": 0.18}


def paste_visitor_face(composite, visitor, volunteer, legacy=False):
    """Replace the generated visitor's inner face with the visitor's own face pixels.

    The visitor photo is warped by the similarity that maps its 5 face landmarks onto
    the generated face's, then Poisson-blended (seamless clone), so the colour and
    brightness follow the composite at the face's border while the features, skin
    detail and glasses are the visitor's own. Returns (image, info) or (None, reason).

    Three guards keep the clone from reading as translucent. The oval stops at the
    inner face rather than reaching into the hairline; pixels inside it that are not
    the visitor's skin (hair across the forehead, the photo's backdrop between
    strands, a sticker) are trimmed away before cloning; and the clone may move
    brightness freely but chroma only a little, so a colourful border — foliage,
    say — relights the face without tinting it. `legacy=True` runs the original
    behaviour, kept for comparison."""
    h, w = composite.shape[:2]
    vf = sorted(detect_faces(visitor), key=lambda f: -f.height)
    if not vf:
        return None, "no face found in the visitor photo"
    src = vf[0]
    on = [f for f in detect_faces(composite)
          if volunteer[min(h - 1, int(f.centre[1])), min(w - 1, int(f.centre[0]))]]
    if not on:
        return None, "no face found on the inserted visitor"
    dst = max(on, key=lambda f: f.height)
    return paste_face(composite, visitor, src, dst, legacy=legacy, dense="auto")


def landmarks106(img, face):
    """106 face landmarks (InsightFace 2d106det): jawline, brows, eyes, nose, lips.

    The face is cropped square at 1.5x its box, scaled to 192 px, and fed as raw
    0-255 RGB (the model normalises internally). Returns (106, 2) image coordinates,
    or None when the model is not installed."""
    if not weight_path(FACE_LANDMARKS).is_file():
        return None
    x0, y0, x1, y1 = face.box
    size = 192
    k = size / (max(x1 - x0, y1 - y0) * 1.5)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    M = np.float32([[k, 0, size / 2 - cx * k], [0, k, size / 2 - cy * k]])
    crop = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    sess = _session(FACE_LANDMARKS)
    out = sess.run(None, {sess.get_inputs()[0].name: crop.astype(np.float32).transpose(2, 0, 1)[None]})[0]
    pts = (out.reshape(-1, 2) + 1) * (size // 2)
    return cv2.transform(pts[None].astype(np.float32), cv2.invertAffineTransform(M))[0]


SHAPE_GAP = 0.02  # face-shape change (RMS landmark residual / eye distance) above which the mesh is used


def shape_gap(src_pts, dst_pts, eye_distance):
    """How much the destination face differs in SHAPE from the source, after the
    best move-rotate-resize: RMS of the 106-landmark residual over the eye distance.
    A face the model only moved or scaled measures about 0.01 (landmark jitter);
    faces Gemini redrew measured 0.018-0.054."""
    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    if M is None:
        return None
    res = np.linalg.norm(cv2.transform(src_pts[None], M)[0] - dst_pts, axis=1)
    return float(np.sqrt((res ** 2).mean()) / max(eye_distance, 1e-6))


def _triangles(pts, shape):
    """Delaunay triangles over `pts`, as index triples (OpenCV's Subdiv2D)."""
    h, w = shape[:2]
    sub = cv2.Subdiv2D((0, 0, w, h))
    clipped = np.clip(pts, [0, 0], [w - 1, h - 1])
    for x, y in clipped:
        sub.insert((float(x), float(y)))
    tris = []
    for t in sub.getTriangleList():
        corners = t.reshape(3, 2)
        if (corners < 0).any() or (corners[:, 0] >= w).any() or (corners[:, 1] >= h).any():
            continue
        idx = [int(np.argmin(np.linalg.norm(clipped - c, axis=1))) for c in corners]
        if len(set(idx)) == 3:
            tris.append(idx)
    return tris


def _mesh_warp(source, src_pts, dst_pts, base):
    """Piecewise-affine warp: each triangle of the source face onto the matching
    triangle of the destination face. Outside the mesh, `base` (the similarity warp)
    stays."""
    out = base.copy()
    h, w = base.shape[:2]
    for tri in _triangles(dst_pts, base.shape):
        s, d = src_pts[tri].astype(np.float32), dst_pts[tri].astype(np.float32)
        x, y, bw, bh = cv2.boundingRect(d)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw + 1), min(h, y + bh + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        M = cv2.getAffineTransform(s, d - np.float32([x0, y0]))
        patch = cv2.warpAffine(source, M, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(m, np.int32(np.round(d - [x0, y0])), 1, lineType=cv2.LINE_8)
        region = out[y0:y1, x0:x1]
        region[m > 0] = patch[m > 0]
    return out


def paste_face(composite, source, src, dst, legacy=False, trim=True, dense=False):
    """Paste the face `src` (a Face in `source`) onto the face `dst` in `composite`.

    Shared by the visitor's face and, in faces-only protection, every original
    person's face: align on the 5 landmarks, decline a turned head, trim the oval
    to the source's skin, Poisson-blend with bounded chroma. Returns (image, info)
    or (None, reason).

    `dense=True` uses 106 landmarks when the model is installed: the source face is
    warped triangle by triangle onto the destination face, so eyes, nose, mouth and
    jawline land on the destination head instead of only on average, and the paste
    is cut along the face outline (jaw and brows) rather than a fixed oval. A 5-point
    similarity cannot follow a face the model drew wider or longer; at the oval's
    edge the two face shapes then blend and the face looks warped. Measured on a
    real Gemini composite of seven people, identity rose from 0.81 to 0.85.

    It is off by default, and used for original people in faces-only protection.
    For the visitor's face it is not: where the destination face is already the
    source's shape (tests/test_face_paste.py builds exactly that), the 106-point
    model's few pixels of jitter only add error, and the clone spreads it as a
    colour shift (4.5 Lab-ab against 0.5).

    `trim=False` skips the skin trim. It exists for a face from ANOTHER photo (the
    visitor's backdrop, hair or stickers); an original person's face comes from the
    same photograph it returns to, and on a grainy photo the per-pixel skin test
    rejects scattered pixels, leaving a speckle of the AI's pixels in the face."""
    h, w = composite.shape[:2]
    visitor = source
    M, _ = cv2.estimateAffinePartial2D(src.kps.astype(np.float32), dst.kps.astype(np.float32), method=cv2.LMEDS)
    if M is None:
        return None, "the face landmarks could not be matched"
    # A head the model drew turned cannot take a frontal photo's face: the paste
    # would land half on imagined geometry. Decline rather than produce that.
    gap = pose_gap(src.kps, dst.kps, M)
    if not legacy:
        for key, limit in POSE_GATES.items():
            if gap[key] > limit:
                what = {"residual": "a different pose (landmark fit residual",
                        "yaw_delta": "the head turned (yaw differs by",
                        "pitch_delta": "the head tilted (pitch differs by"}[key]
                return None, (f"the model drew {what} {gap[key]}, limit {limit}); "
                              "kept the model's face instead")
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    warped = cv2.warpAffine(visitor, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    # The oval comes from the landmarks of the face on the inserted person, so it is
    # theirs by construction. It is not intersected with the person mask, which is
    # coarse (quarter resolution) and often misses part of a face under a hat; a
    # ragged mask makes the Poisson clone keep the generated face.
    mask, centre, ed = face_region(dst.kps, composite.shape,
                                   axes_scale=(0.95, 1.15) if legacy else (0.82, 0.98))
    eyes = dst.kps[:2]
    angle = float(np.degrees(np.arctan2(eyes[1][1] - eyes[0][1], eyes[1][0] - eyes[0][0])))
    meshed, gap_shape = False, None
    if dense and not legacy:
        sp, dp = landmarks106(visitor, src), landmarks106(composite, dst)
        if sp is not None and dp is not None:
            gap_shape = shape_gap(sp, dp, ed)
        # dense="auto": only when the model actually changed the face's shape. When
        # it did not, the 5-point fit is already exact and the mesh's few pixels of
        # landmark jitter only add error (a colour shift once cloned).
        if dense == "auto" and (gap_shape is None or gap_shape <= SHAPE_GAP):
            sp = dp = None
        if sp is not None and dp is not None:
            warped = _mesh_warp(visitor, sp, dp, warped)
            hull = np.zeros(mask.shape, np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(np.int32(np.round(dp))), 255)
            # Cut along the face outline, a little inside the jawline, so the real
            # face shape replaces the model's instead of blending with it.
            k = max(3, int(0.08 * ed)) | 1
            mask = cv2.erode(hull, np.ones((k, k), np.uint8))
            meshed = True
    if not legacy and trim:
        mask = _skin_trim(mask, warped, centre, ed, angle, kps=dst.kps)
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return None, "the face region is too small"
    # seamlessClone places the mask's bounding-box centre at `center`.
    cx, cy = (xs.min() + xs.max() + 1) // 2, (ys.min() + ys.max() + 1) // 2
    # OpenCV's seamlessClone overwrites the mask it is given, so give it a copy.
    out = cv2.seamlessClone(warped, composite, mask.copy(), (int(cx), int(cy)), cv2.NORMAL_CLONE)
    if not legacy:
        # The clone's solution is warped + a smooth offset field. Brightness in that
        # field is the relighting the paste exists for; chroma is the border's colour
        # cast diffusing inward — a green wash from foliage — so the luma offset is
        # kept whole and the chroma offset is bounded.
        occ = cv2.cvtColor(out.astype(np.float32) / 255, cv2.COLOR_RGB2YCrCb)
        wcc = cv2.cvtColor(warped.astype(np.float32) / 255, cv2.COLOR_RGB2YCrCb)
        delta = occ - wcc
        chroma = np.abs(delta[:, :, 1:]).max(axis=2)
        delta[:, :, 1:] = np.clip(delta[:, :, 1:], -12 / 255, 12 / 255)
        bounded = cv2.cvtColor(np.clip(wcc + delta, 0, 1), cv2.COLOR_YCrCb2RGB)
        bounded = np.clip(bounded * 255 + 0.5, 0, 255).astype(np.uint8)
        # Rewrite only the pixels the clamp actually changed.
        bitten = (mask > 0) & (chroma > 12 / 255)
        out[bitten] = bounded[bitten]
    # Keep everything outside a soft face mask exactly as it was.
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0),
                            max(1.0, (0.06 if legacy else 0.05) * ed))[..., None]
    out = (out * soft + composite * (1 - soft)).astype(np.uint8)
    return out, {"visitor_face_px": round(src.height), "composite_face_px": round(dst.height),
                 "scale": round(scale, 3), "upscaled": scale > 1.05, "pose_gap": gap, "mesh": meshed,
                 "shape_gap": None if gap_shape is None else round(gap_shape, 4)}


# --------------------------------------------------------------------------- measure
def _psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-9 else round(10 * np.log10(255 ** 2 / mse), 2)


def measure(original, generated, protected, orig_people, volunteer, gen_faces, vis_emb):
    """Per original person: ArcFace similarity and pixel change, unprotected vs protected."""
    h, w = original.shape[:2]
    orig_faces = detect_faces(original)
    people = []
    for i, (m, score) in enumerate(orig_people):
        visible = m & ~volunteer
        row = {"person": i + 1, "area_fraction": round(float(m.mean()), 4),
               "covered_by_visitor": round(float((m & volunteer).sum() / max(1, m.sum())), 3)}
        if visible.sum() > 50:
            o = original[visible].astype(np.float32)
            g = generated[visible].astype(np.float32)
            p = protected[visible].astype(np.float32)
            row["pixel_mad_generative"] = round(float(np.abs(g - o).mean()), 2)
            row["pixel_mad_protected"] = round(float(np.abs(p - o).mean()), 2)
            row["psnr_generative"] = _psnr(generated[visible], original[visible])
            row["psnr_protected"] = _psnr(protected[visible], original[visible])
            row["changed_pixels_generative"] = round(float((np.abs(g - o).max(1) > 12).mean()), 3)
            row["changed_pixels_protected"] = round(float((np.abs(p - o).max(1) > 12).mean()), 3)
        # This person's face: the biggest detected face whose centre is on them.
        on = [f for f in orig_faces if m[min(h - 1, int(f.centre[1])), min(w - 1, int(f.centre[0]))]]
        if on:
            f = max(on, key=lambda f: f.height)
            e0 = embed(original, f.kps)
            row["face_px"] = round(f.height)
            # The generative model may have moved the face a little: re-find it.
            best, iou_best = None, 0.0
            for gf in gen_faces:
                iou = _box_iou(f.box, gf.box)
                if iou > iou_best:
                    best, iou_best = gf, iou
            covered = volunteer[min(h - 1, int(f.centre[1])), min(w - 1, int(f.centre[0]))]
            row["face_covered"] = bool(covered)
            if best is not None and iou_best > 0.3 and best.embedding is not None:
                row["arcface_generative"] = round(float(e0 @ best.embedding), 4)
            else:
                row["arcface_generative"] = None  # the face was not found again: it changed or vanished
            ep = embed(protected, f.kps)
            row["arcface_protected"] = round(float(e0 @ ep), 4) if ep is not None else None
        people.append(row)

    visitor = {}
    if vis_emb is not None:
        def best_on(img, faces_):
            sims = []
            for f in faces_:
                c = f.centre.astype(int)
                if volunteer[min(h - 1, c[1]), min(w - 1, c[0])]:
                    e = f.embedding if f.embedding is not None else embed(img, f.kps)
                    sims.append(float(e @ vis_emb))
            return round(max(sims), 4) if sims else None
        visitor["arcface_generative"] = best_on(generated, gen_faces)
        pf = detect_faces(protected)
        for f in pf:
            f.embedding = embed(protected, f.kps)
        visitor["arcface_protected"] = best_on(protected, pf)

    faces = [p for p in people if p.get("arcface_protected") is not None and not p.get("face_covered")]
    summary = {}
    if faces:
        gen_s = [p["arcface_generative"] if p["arcface_generative"] is not None else 0.0 for p in faces]
        summary = {
            "faces": len(faces),
            "mean_arcface_generative": round(float(np.mean(gen_s)), 4),
            "mean_arcface_protected": round(float(np.mean([p["arcface_protected"] for p in faces])), 4),
            "min_arcface_generative": round(float(np.min(gen_s)), 4),
            "faces_lost_by_generative": sum(p["arcface_generative"] is None for p in faces),
        }
    mads = [p for p in people if "pixel_mad_generative" in p]
    if mads:
        summary["mean_pixel_mad_generative"] = round(float(np.mean([p["pixel_mad_generative"] for p in mads])), 2)
        summary["mean_pixel_mad_protected"] = round(float(np.mean([p["pixel_mad_protected"] for p in mads])), 2)
    return {"original_people": people, "visitor": visitor, "summary": summary}


def _box_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


# --------------------------------------------------------------------------- figures
def overlay(result):
    """The original with the region taken from the model tinted, and original people outlined."""
    img = result.original.astype(np.float32)
    a = result.alpha[..., None]
    tint = np.array([255, 120, 40], np.float32)
    img = img * (1 - 0.45 * a) + tint * 0.45 * a
    img = img.astype(np.uint8)
    for m in result.originals:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (60, 200, 255), max(1, img.shape[1] // 500))
    return img


def face_strip(result):
    """For each original face: original | generative | protected, labelled with ArcFace."""
    if result.faces.get("people_strip") is not None:  # faces-only mode builds its own
        return result.faces["people_strip"]
    rows = []
    faces = detect_faces(result.original)
    for p in result.metrics["original_people"]:
        if p.get("arcface_protected") is None:
            continue
        m = result.originals[p["person"] - 1]
        h, w = m.shape
        on = [f for f in faces if m[min(h - 1, int(f.centre[1])), min(w - 1, int(f.centre[0]))]]
        if not on:
            continue
        f = max(on, key=lambda f: f.height)
        tiles = [face_crop(im, f, 160) for im in (result.original, result.generated, result.protected)]
        labels = ["original", f"generative {p['arcface_generative'] if p['arcface_generative'] is not None else 'lost'}",
                  f"protected {p['arcface_protected']}"]
        for t, lab in zip(tiles, labels):
            cv2.rectangle(t, (0, 0), (160, 18), (0, 0, 0), -1)
            cv2.putText(t, lab, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack(tiles))
    # The visitor's row: their photo | the model's version | their own face pasted.
    visitor = result.faces.get("strip")
    if visitor is not None:
        if rows:
            rows.append(np.full((6, visitor.shape[1], 3), 255, np.uint8))
        rows.append(visitor)
    return np.vstack(rows) if rows else None


def save(result, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w = lambda name, im: cv2.imwrite(str(out / name), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    w("original.png", result.original)
    w("generative_aligned.png", result.generated)
    w("protected.png", result.protected)
    w("region.png", overlay(result))
    strip = face_strip(result)
    if strip is not None:
        w("faces.png", strip)
    if result.faces.get("background_heat") is not None:
        w("background_change.png", result.faces["background_heat"])
    (out / "metrics.json").write_text(json.dumps(result.metrics, indent=2))
    return out


def read_rgb(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def print_summary(m):
    s = m.get("summary", {})
    print(f"alignment: {m['alignment']}")
    print(f"volunteer found: {m['volunteer_found']}  (taken from the model: {m['changed_area_fraction'] * 100:.1f}% of the picture)")
    print(f"{'person':>6} {'face px':>7} {'ArcFace gen':>11} {'ArcFace prot':>12} {'MAD gen':>8} {'MAD prot':>8}")
    for p in m["original_people"]:
        print(f"{p['person']:>6} {p.get('face_px', '-'):>7} {str(p.get('arcface_generative', '-')):>11} "
              f"{str(p.get('arcface_protected', '-')):>12} {str(p.get('pixel_mad_generative', '-')):>8} "
              f"{str(p.get('pixel_mad_protected', '-')):>8}")
    if m.get("visitor"):
        print(f"visitor resemblance (ArcFace): generative {m['visitor'].get('arcface_generative')}, "
              f"protected {m['visitor'].get('arcface_protected')}")
    if s:
        print(f"summary: {s}")
    bg = m.get("background")
    if bg and bg.get("generative"):
        print(f"background vs original ({'restored' if bg['restored'] else 'kept from the AI'}): "
              f"AI {bg['generative']}  ->  result {bg['protected']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--visitor")
    ap.add_argument("--generated", help="an already generated picture (skips the API)")
    ap.add_argument("--prompt", default="", help="where to put the visitor, e.g. 'behind the woman'")
    ap.add_argument("--model", default="kontext", choices=["kontext", "qwen", "openai", "gemini"])
    ap.add_argument("--region", default="head", choices=["head", "face"],
                    help="faces mode: restore each original person's whole head (default) or inner face only")
    ap.add_argument("--keep-ai-background", action="store_true",
                    help="faces mode: keep the AI's background instead of restoring the original's")
    ap.add_argument("--denoise", type=float, default=6,
                    help="faces mode: grain removal on each original face before pasting (0 = off)")
    ap.add_argument("--mode", default="faces", choices=["faces", "people"],
                    help="faces: keep the AI picture, restore every face (default); "
                         "people: keep only the visitor from the AI, restore whole original people")
    ap.add_argument("--band", type=float, default=0.012, help="band around the visitor, fraction of the diagonal")
    ap.add_argument("--no-tone", action="store_true", help="do not colour-match the model's picture")
    ap.add_argument("--no-visitor-face", action="store_true", help="do not paste the visitor's own face")
    ap.add_argument("--scene-mode", action="store_true",
                    help="the edit is of the SCENE (a relight, a background swap): keep it "
                         "everywhere, restore every original person")
    ap.add_argument("--no-grade", action="store_true",
                    help="scene mode: restore the people bit-exact instead of taking the edit's colour grade")
    ap.add_argument("--out", default="outputs/protect")
    a = ap.parse_args()
    scene = read_rgb(a.scene)
    visitor = read_rgb(a.visitor) if a.visitor else None
    if a.generated:
        generated = read_rgb(a.generated)
    else:
        from server.fal import generate
        if visitor is None:
            ap.error("--visitor is needed to generate")
        generated, info = generate(scene, visitor, a.prompt, a.model)
        print(f"generated with {info['endpoint']} ({info.get('seconds', '?')} s{', cached' if info.get('cached') else ''})")
    if a.scene_mode:
        out_dir = Path(a.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_img, metrics, _masks, _base = protect_scene(scene, generated, grade=not a.no_grade)
        cv2.imwrite(str(out_dir / "protected.png"), cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
        print(f"scene edit kept, {metrics['people']} people restored "
              f"({'graded to the edit' if metrics['graded'] else 'bit-exact'}); "
              f"ArcFace original vs restored: {metrics['arcface_restored']}")
        print(f"-> {out_dir}")
        return
    if a.mode == "faces":
        result = protect_faces(scene, generated, None if a.no_visitor_face else visitor,
                               denoise=a.denoise, region=a.region, background=not a.keep_ai_background)
        out = save(result, a.out)
        print_summary(result.metrics)
        print(f"visitor face: {result.metrics.get('visitor_face')}")
        print(f"-> {out}")
        return
    result = protect(scene, generated, visitor, band=a.band, tone=not a.no_tone)
    if visitor is not None and not a.no_visitor_face:
        add_visitor_face(result, visitor)
    out = save(result, a.out)
    if result.faces.get("pasted") is not None:
        cv2.imwrite(str(out / "protected_face.png"), cv2.cvtColor(result.faces["pasted"], cv2.COLOR_RGB2BGR))
        if result.faces.get("strip") is not None:
            cv2.imwrite(str(out / "visitor_face.png"), cv2.cvtColor(result.faces["strip"], cv2.COLOR_RGB2BGR))
    print_summary(result.metrics)
    vf = result.metrics.get("visitor_face")
    if vf:
        print(f"visitor face pasted from their photo: {vf}")
    print(f"-> {out}")


# --------------------------------------------------------------------------- whole head
def _person_of(masks, face):
    """The person mask under this face's centre, or None."""
    h, w = masks[0].shape if masks else (0, 0)
    cx, cy = int(np.clip(face.centre[0], 0, w - 1)), int(np.clip(face.centre[1], 0, h - 1))
    on = [m for m in masks if m[cy, cx]]
    return max(on, key=lambda m: m.sum()) if on else None


def _head_mask(person, face, lm):
    """The head: the person's mask above the chin and within a head-wide band,
    the connected part that holds the face (hair, ears, jaw). uint8 0/255."""
    h, w = person.shape
    fh = face.height
    chin = float(lm[:, 1].max()) if lm is not None else float(face.box[3])
    cx = float(face.centre[0])
    band = np.zeros((h, w), np.uint8)
    x0, x1 = int(max(0, cx - 1.15 * fh)), int(min(w, cx + 1.15 * fh))
    y1 = int(min(h, chin + 0.1 * fh))
    band[:y1, x0:x1] = 1
    head = (person & (band > 0)).astype(np.uint8)
    n, labels = cv2.connectedComponents(head, 8)
    c = labels[int(np.clip(face.centre[1], 0, h - 1)), int(np.clip(cx, 0, w - 1))]
    if c == 0:
        return None
    head = (labels == c).astype(np.uint8) * 255
    return cv2.morphologyEx(head, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def _match_colour(src, ref, sel):
    """Shift src's Lab mean and spread to ref's, measured over sel."""
    if sel.sum() < 200:
        return src
    a = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    for c in range(3):
        ma, sa = a[..., c][sel].mean(), a[..., c][sel].std() + 1e-3
        mb, sb = b[..., c][sel].mean(), b[..., c][sel].std() + 1e-3
        a[..., c] = (a[..., c] - ma) * float(np.clip(sb / sa, 0.7, 1.4)) + mb
    return cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _tps_fit(ctrl, disp, reg=1e-3):
    """Thin-plate spline through control points `ctrl` with displacements `disp`."""
    n = len(ctrl)
    d = np.linalg.norm(ctrl[:, None] - ctrl[None], axis=2)
    K = np.where(d > 0, d * d * np.log(d + 1e-12), 0) + reg * np.eye(n)
    Pm = np.hstack([np.ones((n, 1)), ctrl])
    A = np.zeros((n + 3, n + 3))
    A[:n, :n], A[:n, n:], A[n:, :n] = K, Pm, Pm.T
    b = np.zeros((n + 3, 2))
    b[:n] = disp
    return np.linalg.solve(A, b)


def _tps_eval(ctrl, coef, pts):
    n = len(ctrl)
    d = np.linalg.norm(pts[:, None] - ctrl[None], axis=2)
    U = np.where(d > 0, d * d * np.log(d + 1e-12), 0)
    return U @ coef[:n] + np.hstack([np.ones((len(pts), 1)), pts]) @ coef[n:]


BEND_MIN = 0.04  # median jaw pull, in face heights, below which the head is not bent


def _bend_field(M, lm_s, lm_d, dst, shape):
    """A smooth displacement (in destination pixels) that keeps the real head's
    shape and bends only its lower outline onto the model's jaw.

    Pinned (no displacement): every landmark above the mouth, so the eyes, brows,
    nose and everything above them stay exactly as the similarity put them, and a
    ring over the top of the head (hair). Pulled: the outline landmarks below the
    mouth, each to where the model drew that point, plus a row under the chin that
    carries the chin's pull down into the neck. A thin-plate spline interpolates;
    pulls are capped at 0.15 face heights so a bad landmark cannot distort a face.
    Returns (dx, dy, box) over a bounding box, or None when there is nothing to bend."""
    fh = dst.height
    placed = cv2.transform(lm_s[None].astype(np.float32), M)[0]  # real landmarks, similarity-placed
    mouth_y = float(dst.kps[3:5, 1].mean())
    hull = cv2.convexHull(lm_d.astype(np.float32), returnPoints=False).ravel()
    lower = [i for i in hull if lm_d[i, 1] > mouth_y]
    if len(lower) < 3:
        return None
    pull = lm_d[lower] - placed[lower]
    mag = np.linalg.norm(pull, axis=1, keepdims=True)
    pull = pull * np.minimum(1.0, 0.15 * fh / np.maximum(mag, 1e-6))
    # Bend only a jaw the model really reshaped. Measured on a real Gemini composite,
    # jaws moved 0.015-0.039 face heights; the seam there was already at the model's
    # own level without bending, and bending them only added landmark noise
    # (identity 0.93 -> 0.92, jaw contrast slightly up).
    if float(np.median(mag)) < BEND_MIN * fh:
        return None
    keep = [i for i in range(len(lm_d)) if placed[i, 1] < mouth_y - 0.05 * fh]
    c = dst.centre
    ring = np.array([[c[0] + 1.6 * fh * np.cos(a), c[1] - 1.6 * fh * np.sin(a)]
                     for a in np.linspace(0.1, np.pi - 0.1, 7)], np.float32)
    chin_i = lower[int(np.argmax(lm_d[lower, 1]))]
    neck = np.array([[lm_d[chin_i, 0] + dx * fh, lm_d[chin_i, 1] + 0.3 * fh] for dx in (-0.4, 0, 0.4)], np.float32)
    ctrl = np.vstack([placed[keep], ring, placed[lower], neck + 0 * pull[0]]).astype(np.float64)
    disp = np.vstack([np.zeros((len(keep) + len(ring), 2)), pull,
                      np.repeat(pull[lower.index(chin_i)][None], len(neck), 0)])
    scale = fh
    coef = _tps_fit(ctrl / scale, disp / scale)
    h, w = shape[:2]
    x0, x1 = int(max(0, c[0] - 2 * fh)), int(min(w, c[0] + 2 * fh))
    y0, y1 = int(max(0, c[1] - 2 * fh)), int(min(h, c[1] + 1.6 * fh))
    step = 4
    gy, gx = np.mgrid[y0:y1:step, x0:x1:step]
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
    d = _tps_eval(ctrl / scale, coef, grid / scale) * scale
    dx = cv2.resize(d[:, 0].reshape(gx.shape).astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    dy = cv2.resize(d[:, 1].reshape(gx.shape).astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return dx, dy, (x0, y0, x1, y1), float(np.median(mag) / fh)


def _warp_bent(img, M, field, shape, interp=cv2.INTER_CUBIC):
    """The similarity warp of `img`, with the bend field applied inside its box."""
    h, w = shape[:2]
    out = cv2.warpAffine(img, M, (w, h), flags=interp, borderMode=cv2.BORDER_REFLECT)
    if field is None:
        return out
    dx, dy, (x0, y0, x1, y1), _ = field
    Minv = cv2.invertAffineTransform(M)
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    qx, qy = gx - dx, gy - dy  # where the bent pixel comes from, in similarity-placed coordinates
    mx = Minv[0, 0] * qx + Minv[0, 1] * qy + Minv[0, 2]
    my = Minv[1, 0] * qx + Minv[1, 1] * qy + Minv[1, 2]
    out[y0:y1, x0:x1] = cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), interp,
                                  borderMode=cv2.BORDER_REFLECT)
    return out


def paste_head(composite, source, src, dst, src_person, dst_person, bend=True):
    """Paste a person's whole head (hair, ears, face shape, jaw) from `source` onto
    their redrawn head in `composite`.

    Aligned on the 5 landmarks by a similarity only, so the real head keeps its own
    shape rather than being blended with the model's. The pasted region covers the
    real head and the model's head, so none of the model's hair shows around it;
    colours are matched to the model's grading (Lab mean and spread over the overlap)
    and the edge is feathered, fading out at the neck. A Poisson clone is not used:
    over a head-sized region its border sits on background and tints the face.
    Returns (image, info, alpha) or (None, reason, None)."""
    h, w = composite.shape[:2]
    M, _ = cv2.estimateAffinePartial2D(src.kps.astype(np.float32), dst.kps.astype(np.float32),
                                       method=cv2.LMEDS)
    if M is None:
        return None, "the face landmarks could not be matched", None
    gap = pose_gap(src.kps, dst.kps, M)
    for key, limit in POSE_GATES.items():
        if gap[key] > limit:
            return None, f"the model drew the head at a different angle ({key} {gap[key]}, limit {limit})", None
    lm_s = landmarks106(source, src)
    head_s = _head_mask(src_person, src, lm_s)
    if head_s is None:
        return None, "no head outline found in the original", None
    lm_d = landmarks106(composite, dst)
    head_d = _head_mask(dst_person, dst, lm_d) if dst_person is not None else None
    # Keep the head's shape, bend its edges: above the mouth the similarity stands;
    # the jaw outline is pulled onto the model's, so the real chin meets the model's
    # neck even when the model drew the head shifted or tilted on the body.
    field = _bend_field(M, lm_s, lm_d, dst, composite.shape) if bend and lm_s is not None and lm_d is not None else None
    warped = _warp_bent(source, M, field, composite.shape)
    head_w = _warp_bent(head_s, M, field, composite.shape, cv2.INTER_NEAREST)
    region = head_w.copy() if head_d is None else cv2.bitwise_or(head_w, head_d)
    fh = dst.height
    # Nothing below the (model's) chin: the neck and body stay the model's.
    chin = float(lm_d[:, 1].max()) if lm_d is not None else float(dst.box[3])
    region[int(min(h, chin + 0.12 * fh)):] = 0
    if region.sum() == 0:
        return None, "empty head region", None
    overlap = (head_w > 0) & (region > 0) & ((head_d > 0) if head_d is not None else True)
    matched = _match_colour(warped, composite, overlap)
    alpha = cv2.GaussianBlur((region > 0).astype(np.float32), (0, 0), max(1.5, 0.035 * fh))
    # Fade out over the jaw-to-neck strip so the real chin meets the model's neck.
    ys = np.arange(h, dtype=np.float32)[:, None]
    t = np.clip((ys - (chin - 0.05 * fh)) / (0.17 * fh), 0, 1)
    alpha *= 1 - t * t * (3 - 2 * t)
    out = (matched * alpha[..., None] + composite * (1 - alpha[..., None])).astype(np.uint8)
    return out, {"head_px": int((region > 0).sum()), "scale": round(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), 3),
                 "pose_gap": gap, "bend": None if field is None else round(field[3], 4)}, alpha


# --------------------------------------------------------------------------- faces only
def _match_faces(orig_faces, gen_faces):
    """Pair each original face with its redrawn version in the aligned AI picture.

    A model asked not to move anyone mostly keeps faces in place, but not always,
    and it redraws them: identity alone (often 0.4-0.7 after a redraw) and position
    alone both mislead. Score every pair on both and take the best pairs greedily."""
    pairs = []
    for i, o in enumerate(orig_faces):
        for j, g in enumerate(gen_faces):
            if o.embedding is None or g.embedding is None:
                continue
            sim = float(o.embedding @ g.embedding)
            moved = float(np.linalg.norm(o.centre - g.centre)) / max(o.height, g.height)
            # Same place and still recognisable, or clearly the same person anywhere.
            if (moved < 1.0 and sim > 0.15) or sim > 0.35:
                pairs.append((sim - 0.25 * min(moved, 3.0), i, j, sim, moved))
    pairs.sort(reverse=True)
    used_o, used_g, out = set(), set(), {}
    for _, i, j, sim, moved in pairs:
        if i in used_o or j in used_g:
            continue
        used_o.add(i)
        used_g.add(j)
        out[i] = (j, sim, moved)
    return out


def _labelled(label, tile):
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(tile, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def _denoised(img, face, strength, reach=1.3):
    """A copy of `img` with sensor grain removed around one face.

    A phone photo taken in dim light carries colour grain; the AI picture it is
    pasted into is smooth. Pasted as is, the grain reads as speckle, and the
    Poisson relight tints it into red dots. Non-local-means at `strength` 6 takes
    the grain off and keeps the features (ArcFace drops about 0.01-0.05)."""
    if strength <= 0:
        return img
    out = img.copy()
    cx, cy = face.centre.astype(int)
    r = int(face.height * reach)
    y0, y1 = max(0, cy - r), min(img.shape[0], cy + r)
    x0, x1 = max(0, cx - r), min(img.shape[1], cx + r)
    out[y0:y1, x0:x1] = cv2.fastNlMeansDenoisingColored(img[y0:y1, x0:x1], None, strength, strength, 7, 21)
    return out


def protect_faces(original, generated, visitor=None, min_face=16, denoise=6, dense=True, region="head", bend=True,
                  background=True):
    """Faces-only protection: keep the AI's whole picture, restore every face.

    The generated picture is aligned onto the original and kept as it is: bodies,
    poses, the visitor, the background and the light. Only faces are replaced:
    each original person's face from the original photo, wherever the model put
    that person, and the visitor's face from their own photo. Every paste uses
    `paste_face` (landmark alignment, head-turn gate, skin trim, Poisson blend).
    `denoise` takes the sensor grain off each original face first (0 = off).
    `region="head"` (default) restores each original person's whole head, hair to
    jaw, so their real head shape comes back instead of being mixed with the model's;
    `region="face"` restores the inner face only. A head that cannot be outlined, or
    that the model turned, falls back to the inner face.
    `background=True` also puts the original background back everywhere outside
    the people (in either picture), with the model's people regraded to the
    original light; the background's change is measured either way.

    Returns a Result whose `protected` is the final picture."""
    h, w = original.shape[:2]
    gen, alignment = align(generated, original)
    base = gen
    if "H" in alignment:  # outside the model's field after alignment: the original
        gh, gw = alignment["warped_from"]
        valid = cv2.warpPerspective(np.full((gh, gw), 255, np.uint8),
                                    np.float64(alignment["H"]), (w, h)) > 127
        base = np.where(valid[..., None], gen, original)

    orig_faces = [f for f in detect_faces(original) if f.height >= min_face]
    gen_faces = [f for f in detect_faces(base) if f.height >= min_face]
    for f in orig_faces:
        f.embedding = embed(original, f.kps)
    for f in gen_faces:
        f.embedding = embed(base, f.kps)
    match = _match_faces(orig_faces, gen_faces)
    orig_people = [m for m, _ in people_masks(original)]
    gen_people = [m for m, _ in people_masks(base)]

    out = base.copy()
    masks, people = [], []
    for i, o in enumerate(orig_faces):
        row = {"person": i + 1, "face_px": round(o.height), "covered_by_visitor": 0,
               "pixel_mad_generative": None, "pixel_mad_protected": None}
        if i not in match:
            row.update(arcface_generative=None, arcface_protected=None, pasted=False,
                       reason="not found in the AI picture (removed, hidden or redrawn beyond recognition)")
            people.append(row)
            continue
        j, sim, moved = match[i]
        g = gen_faces[j]
        row.update(arcface_generative=round(sim, 4), arcface_protected=round(sim, 4), moved_faces=round(moved, 2))
        source = _denoised(original, o, denoise, reach=2.2 if region == "head" else 1.3)
        if region == "head":
            sp, gp = _person_of(orig_people, o), _person_of(gen_people, g)
            info = "no outline for this person"
            if sp is not None:
                pasted, info, head_alpha = paste_head(out, source, o, g, sp, gp, bend=bend)
                if pasted is not None:
                    out = pasted
                    masks.append((head_alpha * 255).astype(np.uint8))
                    row.update(pasted=True, region="head", bend=info.get("bend"))
                    people.append(row)
                    continue
            row["head_declined"] = info
        pasted, info = paste_face(out, source, o, g, trim=False, dense=dense)
        if pasted is None:
            row.update(pasted=False, reason=info)
        else:
            out = pasted
            masks.append(face_region(g.kps, out.shape, axes_scale=(0.82, 0.98))[0])
            row.update(pasted=True, region="face")
        people.append(row)

    # The visitor: the unmatched AI face that looks most like their photo.
    visitor_metrics, visitor_face, visitor_tiles = {}, {}, None
    taken = {j for j, _, _ in match.values()}
    if visitor is not None:
        vf = sorted(detect_faces(visitor), key=lambda f: -f.height)
        spare = [g for j, g in enumerate(gen_faces) if j not in taken and g.embedding is not None]
        if not vf:
            visitor_face = {"pasted": False, "reason": "no face found in the visitor photo"}
        elif not spare:
            visitor_face = {"pasted": False, "reason": "no new face in the AI picture"}
        else:
            v = vf[0]
            v.embedding = embed(visitor, v.kps)
            g = max(spare, key=lambda f: float(f.embedding @ v.embedding))
            before = round(float(g.embedding @ v.embedding), 4)
            visitor_metrics = {"arcface_generative": before, "arcface_protected": before}
            pasted, info = paste_face(out, visitor, v, g, dense="auto")
            if pasted is None:
                visitor_face = {"pasted": False, "reason": info, "arcface_before": before}
            else:
                out = pasted
                masks.append(face_region(g.kps, out.shape, axes_scale=(0.82, 0.98))[0])
                e = embed(out, g.kps)
                after = round(float(e @ v.embedding), 4) if e is not None else None
                visitor_face = {"pasted": True, "arcface_before": before, "arcface_after": after,
                                **{k: val for k, val in info.items() if k != "pose_gap"}}
                visitor_metrics["arcface_protected"] = after
            visitor_tiles = (v, g)

    # The background: measure how much the model changed it, and optionally put it back.
    faces_alpha = np.zeros((h, w), np.uint8)
    for m in masks:
        faces_alpha = np.maximum(faces_alpha, m)
    zone = people_zone((h, w), orig_people + gen_people, extra=faces_alpha)
    bg_ai, heat_ai = background_change(original, base, zone)
    keep = np.zeros((h, w), np.float32)
    if background:
        out, keep = restore_background(original, out, zone)
        if visitor_tiles is not None and visitor_face.get("pasted"):
            v, g = visitor_tiles
            e = embed(out, g.kps)
            after = round(float(e @ v.embedding), 4) if e is not None else None
            visitor_face["arcface_after"] = visitor_metrics["arcface_protected"] = after
    bg_out, _ = background_change(original, out, zone)

    # Identity after, measured in the final picture at each person's redrawn face.
    rows, crops = [], []
    for row in people:
        i = row["person"] - 1
        if i not in match:
            continue
        o, g = orig_faces[i], gen_faces[match[i][0]]
        if row.get("pasted"):
            e = embed(out, g.kps)
            row["arcface_protected"] = round(float(e @ o.embedding), 4) if e is not None else None
        crops.append({"person": row["person"], "face_px": row["face_px"],
                      "arcface_generative": row["arcface_generative"], "arcface_protected": row["arcface_protected"],
                      "original": face_crop(original, o, 192), "generative": face_crop(base, g, 192),
                      "protected": face_crop(out, g, 192)})
        rows.append(np.hstack([_labelled("original", face_crop(original, o, 160)),
                               _labelled(f"AI {row['arcface_generative']}", face_crop(base, g, 160)),
                               _labelled(f"restored {row['arcface_protected']}", face_crop(out, g, 160))]))
    if visitor_tiles is not None:
        v, g = visitor_tiles
        if rows:
            rows.append(np.full((6, 480, 3), 255, np.uint8))
        rows.append(np.hstack([_labelled("visitor photo", face_crop(visitor, v, 160)),
                               _labelled(f"AI {visitor_metrics['arcface_generative']}", face_crop(base, g, 160)),
                               _labelled(f"own face {visitor_metrics['arcface_protected']}", face_crop(out, g, 160))]))

    alpha = np.zeros((h, w), np.float32)
    for m in masks:
        alpha = np.maximum(alpha, m.astype(np.float32) / 255)
    measured = [p for p in people if p.get("arcface_protected") is not None]
    summary = {}
    if measured:
        summary = {
            "faces": len(measured),
            "faces_pasted": sum(bool(p.get("pasted")) for p in people),
            "mean_arcface_generative": round(float(np.mean([p["arcface_generative"] for p in measured])), 4),
            "mean_arcface_protected": round(float(np.mean([p["arcface_protected"] for p in measured])), 4),
            "faces_lost_by_generative": sum(p["arcface_generative"] is None for p in people),
        }
    metrics = {
        "mode": "faces", "region": region, "size": [w, h], "denoise": denoise, "mesh_for_original_faces": dense,
        "alignment": {k: v for k, v in alignment.items() if k not in ("H", "warped_from")},
        "volunteer_found": bool(visitor_metrics),
        # From the AI: everything but the pasted faces and the restored background.
        "changed_area_fraction": round(float(((alpha <= 0.5) & (keep < 0.5)).mean()), 4),
        "background": {"restored": bool(background), "generative": bg_ai, "protected": bg_out,
                       "people_zone_fraction": round(float((zone > 0).mean()), 4),
                       "changed_threshold_delta_e": BG_DELTA_E},
        "band_px": 0, "original_people": people, "visitor": visitor_metrics,
        "visitor_face": visitor_face, "summary": summary,
    }
    res = Result(original, base, out, alpha, np.zeros((h, w), bool), [], metrics)
    if rows:
        res.faces["people_strip"] = np.vstack(rows)
    res.faces["crops"] = crops
    if heat_ai is not None:
        res.faces["background_heat"] = background_heat(original, heat_ai, zone)
    return res


def add_visitor_face(result, visitor):
    """Paste the visitor's own face onto the protected composite and measure it."""
    pasted, info = paste_visitor_face(result.protected, visitor, result.volunteer)
    if pasted is None:
        result.metrics["visitor_face"] = {"pasted": False, "reason": info}
        return
    vf = max(detect_faces(visitor), key=lambda f: f.height)
    ev = embed(visitor, vf.kps)
    h, w = pasted.shape[:2]
    on = [f for f in detect_faces(pasted) if result.volunteer[min(h - 1, int(f.centre[1])), min(w - 1, int(f.centre[0]))]]
    sim = None
    if on:
        f = max(on, key=lambda f: f.height)
        sim = round(float(embed(pasted, f.kps) @ ev), 4)
        tiles = [face_crop(visitor, vf, 160), face_crop(result.protected, f, 160), face_crop(pasted, f, 160)]
        labels = ["visitor photo", f"generated {result.metrics['visitor'].get('arcface_protected')}", f"own face {sim}"]
        for t, lab in zip(tiles, labels):
            cv2.rectangle(t, (0, 0), (160, 18), (0, 0, 0), -1)
            cv2.putText(t, lab, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        result.faces["strip"] = np.hstack(tiles)
    result.faces["pasted"] = pasted
    result.metrics["visitor_face"] = {"pasted": True, "arcface_after": sim,
                                      "arcface_before": result.metrics["visitor"].get("arcface_protected"), **info}




# --------------------------------------------------------------------------- background
BG_DELTA_E = 10.0  # Lab colour difference (after a light blur) above which a background pixel counts as changed


def people_zone(shape, masks, extra=None, grow=0.012):
    """Everyone in either picture, grown by `grow` of the diagonal (DETR outlines are
    coarse), plus any `extra` mask such as the pasted faces. Everything else is background."""
    h, w = shape[:2]
    zone = np.zeros((h, w), np.uint8)
    for m in masks:
        zone[m] = 255
    if extra is not None:
        zone[extra > 0] = 255
    r = max(3, int(grow * np.hypot(h, w))) | 1
    return cv2.dilate(zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))


def _small(img, long_side=1600):
    k = min(1.0, long_side / max(img.shape[:2]))
    return img if k == 1 else cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def background_change(original, img, zone):
    """How much `img` differs from `original` outside the people `zone`.

    ssim: structural similarity of the luminance (1 = same detail and layout);
    delta_e: mean Lab colour difference (about 2 is barely visible, 10 obvious);
    changed_fraction: share of background pixels whose colour moved more than
    BG_DELTA_E; psnr in dB. Measured at up to 1600 px, after a light blur so JPEG
    and sensor grain do not count as change. Returns (metrics, per-pixel delta E)."""
    a, b = _small(original), _small(img)
    bg = _small(zone) == 0
    if bg.sum() < 1000:
        return None, None
    la = cv2.cvtColor(cv2.GaussianBlur(a, (0, 0), 1.2), cv2.COLOR_RGB2LAB).astype(np.float32)
    lb = cv2.cvtColor(cv2.GaussianBlur(b, (0, 0), 1.2), cv2.COLOR_RGB2LAB).astype(np.float32)
    la[..., 0] *= 100 / 255
    lb[..., 0] *= 100 / 255
    de = np.linalg.norm(la - lb, axis=2)
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)
    ma, mb = blur(ga), blur(gb)
    va, vb, cov = blur(ga * ga) - ma * ma, blur(gb * gb) - mb * mb, blur(ga * gb) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    # The same after taking out one global colour grade (fitted on the background):
    # what is left is content the model redrew, not just a different light.
    g = b.copy()
    for c in range(3):
        g[..., c] = np.clip(_quantile_map(b[..., c][bg].astype(np.float32), a[..., c][bg].astype(np.float32),
                                          b[..., c].astype(np.float32)), 0, 255).astype(np.uint8)
    lg = cv2.cvtColor(cv2.GaussianBlur(g, (0, 0), 1.2), cv2.COLOR_RGB2LAB).astype(np.float32)
    lg[..., 0] *= 100 / 255
    de_content = np.linalg.norm(la - lg, axis=2)
    return {
        "ssim": round(float(ssim[bg].mean()), 4),
        "delta_e": round(float(de[bg].mean()), 2),
        "changed_fraction": round(float((de[bg] > BG_DELTA_E).mean()), 4),
        "content_delta_e": round(float(de_content[bg].mean()), 2),
        "content_changed_fraction": round(float((de_content[bg] > BG_DELTA_E).mean()), 4),
        "psnr": float(_psnr(a[bg], b[bg])),
    }, de_content


def _quantile_map(src_vals, ref_vals, values, bins=256):
    qs = np.linspace(0, 1, bins)
    return np.interp(values, np.quantile(src_vals, qs), np.quantile(ref_vals, qs))


def restore_background(original, composite, zone, harmonise=True, feather=0.006):
    """Put the original background back everywhere outside the people `zone`.

    With `harmonise`, the people the model drew (and the faces pasted into its
    picture) are first carried from the model's colour grade to the original's:
    a per-channel quantile map fitted on the background, where both pictures show
    the same things, so the people sit in the original light again instead of the
    model's. Returns (image, weight of the original 0..1)."""
    h, w = original.shape[:2]
    out = composite.copy()
    bg = zone == 0
    if harmonise and bg.sum() > 1000:
        step = max(1, int(np.sqrt(bg.sum() / 200_000)))  # fit on a sample: enough for 256 quantiles
        sample = bg[::step, ::step]
        sel = zone > 0
        for c in range(3):
            src = composite[::step, ::step, c][sample].astype(np.float32)
            ref = original[::step, ::step, c][sample].astype(np.float32)
            out[..., c][sel] = np.clip(_quantile_map(src, ref, composite[..., c][sel].astype(np.float32)),
                                       0, 255).astype(np.uint8)
    # The fade sits outside the zone: shrink the background by two blur radii, then blur.
    s = max(1.0, feather * np.hypot(h, w))
    r = int(2 * s) | 1
    shrunk = cv2.erode((zone == 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    keep = cv2.GaussianBlur(shrunk.astype(np.float32), (0, 0), s)
    keep[zone > 0] = 0
    out = (original.astype(np.float32) * keep[..., None] + out.astype(np.float32) * (1 - keep[..., None]))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), keep


def background_heat(original, de, zone):
    """The original, greyed, with background change in heat colours and the people zone hatched."""
    a = _small(original)
    g = cv2.cvtColor(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32) * 0.55
    t = np.clip(de / 30.0, 0, 1)
    heat = cv2.cvtColor(cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    a_ = (np.clip(de / BG_DELTA_E, 0, 1) * 0.8)[..., None]
    img = g * (1 - a_) + heat.astype(np.float32) * a_
    z = _small(zone) > 0
    yy, xx = np.mgrid[:z.shape[0], :z.shape[1]]
    hatch = z & (((xx + yy) // 6) % 2 == 0)
    img[z] = img[z] * 0.5 + 60
    img[hatch] = img[hatch] * 0.6 + np.array([40, 110, 200]) * 0.4
    return img.astype(np.uint8)

if __name__ == "__main__":
    main()
