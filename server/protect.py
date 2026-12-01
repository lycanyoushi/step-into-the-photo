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

from server.weights import FACE_DETECT, FACE_ID, PEOPLE, weight_path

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
                                    "scale": round(float(np.sqrt(abs(np.linalg.det(H[:2, :2])))), 4)}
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
    allowed = cv2.dilate(volunteer.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    protected_people = O & ~volunteer  # original people the visitor does not cover
    allowed &= ~protected_people
    alpha = cv2.GaussianBlur(allowed.astype(np.float32), (0, 0), max(1.0, r / 3))
    alpha[protected_people] = 0
    alpha[volunteer] = np.maximum(alpha[volunteer], 0.0)  # keep the blur at the outline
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


# --------------------------------------------------------------------------- visitor face
def face_region(kps, shape, feather=0.12):
    """A soft inner-face mask (brows to chin, cheek to cheek) from 5 landmarks."""
    kps = np.asarray(kps, np.float32)
    eyes = kps[:2]
    ed = float(np.linalg.norm(eyes[1] - eyes[0]))
    angle = float(np.degrees(np.arctan2(eyes[1][1] - eyes[0][1], eyes[1][0] - eyes[0][0])))
    up = np.array([np.sin(np.radians(angle)), -np.cos(np.radians(angle))])  # towards the forehead
    centre = kps[2] - 0.15 * ed * up                                         # just below the nose
    axes = (int(round(0.95 * ed)), int(round(1.15 * ed)))
    mask = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(mask, (int(round(centre[0])), int(round(centre[1]))), axes, angle, 0, 360, 255, -1)
    k = max(1, int(feather * ed)) | 1
    return cv2.erode(mask, np.ones((k, k), np.uint8)), centre, ed


def paste_visitor_face(composite, visitor, volunteer):
    """Replace the generated visitor's inner face with the visitor's own face pixels.

    The visitor photo is warped by the similarity that maps its 5 face landmarks onto
    the generated face's, then Poisson-blended (seamless clone), so the colour and
    brightness follow the composite at the face's border while the features, skin
    detail and glasses are the visitor's own. Returns (image, info) or (None, reason)."""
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
    M, _ = cv2.estimateAffinePartial2D(src.kps.astype(np.float32), dst.kps.astype(np.float32), method=cv2.LMEDS)
    if M is None:
        return None, "the face landmarks could not be matched"
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    warped = cv2.warpAffine(visitor, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    # The oval comes from the landmarks of the face on the inserted person, so it is
    # theirs by construction. It is not intersected with the person mask, which is
    # coarse (quarter resolution) and often misses part of a face under a hat; a
    # ragged mask makes the Poisson clone keep the generated face.
    mask, centre, ed = face_region(dst.kps, composite.shape)
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return None, "the face region is too small"
    # seamlessClone places the mask's bounding-box centre at `center`.
    cx, cy = (xs.min() + xs.max() + 1) // 2, (ys.min() + ys.max() + 1) // 2
    # OpenCV's seamlessClone overwrites the mask it is given, so give it a copy.
    out = cv2.seamlessClone(warped, composite, mask.copy(), (int(cx), int(cy)), cv2.NORMAL_CLONE)
    # Keep everything outside a soft face mask exactly as it was.
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), max(1.0, 0.06 * ed))[..., None]
    out = (out * soft + composite * (1 - soft)).astype(np.uint8)
    return out, {"visitor_face_px": round(src.height), "composite_face_px": round(dst.height),
                 "scale": round(scale, 3), "upscaled": scale > 1.05}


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--visitor")
    ap.add_argument("--generated", help="an already generated picture (skips the API)")
    ap.add_argument("--prompt", default="", help="where to put the visitor, e.g. 'behind the woman'")
    ap.add_argument("--model", default="kontext", choices=["kontext", "qwen"])
    ap.add_argument("--band", type=float, default=0.012, help="band around the visitor, fraction of the diagonal")
    ap.add_argument("--no-tone", action="store_true", help="do not colour-match the model's picture")
    ap.add_argument("--no-visitor-face", action="store_true", help="do not paste the visitor's own face")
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


if __name__ == "__main__":
    main()
