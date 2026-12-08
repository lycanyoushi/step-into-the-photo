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

Needs: python -m server.weights --model protect   (DETR panoptic, SCRFD, ArcFace,
and the 106-point face landmarks the face paste uses when they are installed)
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
    if not crop.size:
        return np.zeros((size, size, 3), np.uint8)
    # Area averaging when shrinking; cubic when a small face has to be enlarged.
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if crop.shape[0] >= size else cv2.INTER_CUBIC)


def _face_on(mask, faces):
    """The biggest face whose centre lies on this person's mask, or None."""
    h, w = mask.shape
    on = [f for f in faces if mask[min(h - 1, max(0, int(f.centre[1]))), min(w - 1, max(0, int(f.centre[0])))]]
    return max(on, key=lambda f: f.height) if on else None


def donor_faces(photo, rel=0.5, min_px=24):
    """The faces a visitor photo offers, biggest first, each with its ArcFace embedding.

    A photo of three friends offers three; someone small in the background (under
    half the biggest face) is not a person being added."""
    faces = sorted(detect_faces(photo), key=lambda f: -f.height)
    if not faces:
        return []
    faces = [f for f in faces if f.height >= max(min_px, rel * faces[0].height)]
    for f in faces:
        f.embedding = embed(photo, f.kps)
    return faces


def pair_faces(donors, targets, floor=0.15, leftover=True):
    """Which face in the picture belongs to which donor face: {donor index: target index}.

    Greedy one-to-one on ArcFace similarity, best pairs first, so each person's
    face goes onto the figure the model drew for THEM. A model can draw a face too
    loosely to score, so one donor and one target left over are paired by
    elimination — unless `leftover` is False, for when the targets may include
    someone who is not one of the donors at all."""
    scored = sorted(((float(d.embedding @ t.embedding), a, b)
                     for a, d in enumerate(donors) for b, t in enumerate(targets)
                     if d.embedding is not None and t.embedding is not None), reverse=True)
    pairs, used = {}, set()
    for s, a, b in scored:
        if s < floor:
            break
        if a in pairs or b in used:
            continue
        pairs[a] = b
        used.add(b)
    left_d = [a for a in range(len(donors)) if a not in pairs]
    left_t = [b for b in range(len(targets)) if b not in used]
    if leftover and len(left_d) == 1 and len(left_t) == 1:
        pairs[left_d[0]] = left_t[0]
    return pairs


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
    volunteer: np.ndarray        # bool mask of the NEW people (the visitors)
    originals: list              # bool masks of the original people
    metrics: dict
    faces: dict = field(default_factory=dict, repr=False)
    checks: list = field(default_factory=list, repr=False)    # per original person: their face, before and after
    visitors: list = field(default_factory=list, repr=False)  # per added person: donor face, face in the picture


# An original person counts as MOVED by the model when their face is recognisably
# theirs in the generated picture but no longer where it was: the two face boxes
# barely overlap, or one is much bigger than the other. A redraw that merely
# drifts a face by a few pixels stays far inside these limits.
RESTAGE = {"similarity": 0.35, "box_iou": 0.25, "scale": 0.7}


def find_moved(orig_people, orig_faces, gen_people, gen_faces, donors, valid):
    """Original people the model moved or resized instead of leaving where they stood.

    Asked to add people, a model often re-stages the whole group: it steps the
    original person back and shrinks them to line everyone up. Writing that
    person's original pixels back where they used to stand then mixes two
    different arrangements — a large original figure with the new people small
    behind it. For these people the model's arrangement is kept and only their
    real face is put back (see `protect`).

    Returns {original index: {"face": theirs in the original, "draft": theirs in
    the generated picture, "gen": index of their generated figure, "similarity"}}."""
    h, w = valid.shape
    moved, taken = {}, set()
    for i, (m, _) in enumerate(orig_people):
        f = _face_on(m, orig_faces)
        if f is None or f.embedding is None:
            continue
        scored = [(float(f.embedding @ g.embedding), g) for g in gen_faces if g.embedding is not None]
        if not scored:
            continue
        sim, g = max(scored, key=lambda t: t[0])
        if sim < RESTAGE["similarity"]:
            continue
        # The generated face must be theirs and nobody else's.
        rivals = [o for o in orig_faces if o is not f and o.embedding is not None] + \
                 [d for d in donors if d.embedding is not None]
        if any(float(o.embedding @ g.embedding) >= sim for o in rivals):
            continue
        ratio = g.height / max(1e-6, f.height)
        if _box_iou(f.box, g.box) >= RESTAGE["box_iou"] and RESTAGE["scale"] <= ratio <= 1 / RESTAGE["scale"]:
            continue  # still where they stood: their own pixels go back, exactly
        cx, cy = np.clip(g.centre.astype(int), [0, 0], [w - 1, h - 1])
        j = next((k for k, (gm, _) in enumerate(gen_people) if gm[cy, cx] and k not in taken), None)
        if j is None:
            continue
        # Where they used to stand must have the model's picture behind it.
        if (m & ~valid).sum() > 0.02 * max(1, m.sum()):
            continue
        taken.add(j)
        moved[i] = {"face": f, "draft": g, "gen": j, "similarity": sim}
    return moved


def _solid(mask):
    """Close small notches in a person mask and fill every enclosed hole.

    The segmenter's mask arrives with small defects — a sliver of trouser missing
    where an original person's shoe stood, a thin gap between fingers. Each one
    would punch the original straight through the figure, which reads as a
    translucent limb. A person has no holes."""
    if not mask.any():
        return mask
    h, w = mask.shape
    v8 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    ff = v8.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    v8[ff == 0] = 1
    return v8 > 0


def protect(original, generated, visitor=None, band=0.012, tone=True):
    """original, generated, visitor: RGB uint8. band: fraction of the image diagonal.

    Each original person is handled one of two ways. Left where they stood by the
    model: their own pixels are written back, exactly. Moved or resized by the
    model (`find_moved`): the model's arrangement is kept — its drawing of them,
    and its picture where they used to stand — and their real face, from the
    original photograph, is pasted onto it."""
    h, w = original.shape[:2]
    gen, alignment = align(generated, original)
    # Where the warped picture has no data of its own, show the original rather
    # than smeared border pixels, and never take anything from there.
    valid = np.ones((h, w), bool)
    if "H" in alignment:
        gh, gw = alignment["warped_from"]
        valid = cv2.warpPerspective(np.full((gh, gw), 255, np.uint8),
                                    np.float64(alignment["H"]), (w, h)) > 127
        gen = np.where(valid[..., None], gen, original)

    orig_people = people_masks(original)
    gen_people = people_masks(gen)
    orig_faces = detect_faces(original)
    for f in orig_faces:
        f.embedding = embed(original, f.kps)

    # The identities being added, if we have their photo (there may be several).
    donors = donor_faces(visitor) if visitor is not None else []
    vis_emb = donors[0].embedding if donors else None

    gen_faces = detect_faces(gen)
    for f in gen_faces:
        f.embedding = embed(gen, f.kps)

    moved = find_moved(orig_people, orig_faces, gen_people, gen_faces, donors, valid)
    moved_gen = {v["gen"]: i for i, v in moved.items()}
    O = np.zeros((h, w), bool)         # original people still where they stood
    released = np.zeros((h, w), bool)  # where a moved person used to stand
    for i, (m, _) in enumerate(orig_people):
        if i in moved:
            released |= m
        else:
            O |= m

    # Which generated people are new: mostly outside every original person, or
    # wearing a visitor's face.
    volunteer = np.zeros((h, w), bool)
    picked = []
    for i, (m, score) in enumerate(gen_people):
        new = 1 - _overlap(m, O)
        if i in moved_gen:
            picked.append({"index": i, "new_fraction": round(float(new), 3), "visitor_similarity": None,
                           "volunteer": False, "original_person_moved": moved_gen[i] + 1})
            continue
        best = None
        for f in gen_faces:
            cx, cy = np.clip(f.centre.astype(int), [0, 0], [w - 1, h - 1])
            if m[cy, cx] and f.embedding is not None:
                for d in donors:
                    if d.embedding is not None:
                        s = float(f.embedding @ d.embedding)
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
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    volunteer = _solid(volunteer)
    # Everything kept from the model: the new people, the moved people as the
    # model drew them, and its picture of the place each moved person left (a
    # little wider than their mask, which is coarse and misses hair and edges).
    keep = volunteer.copy()
    for v in moved.values():
        keep |= gen_people[v["gen"]][0]
    keep = _solid(keep)
    free = keep | (cv2.dilate(released.astype(np.uint8), ring) > 0)
    allowed = cv2.dilate(free.astype(np.uint8), ring) > 0
    protected_people = O & ~keep  # original people, in place, that nobody new covers
    allowed &= ~protected_people & valid
    alpha = cv2.GaussianBlur(allowed.astype(np.float32), (0, 0), max(1.0, r / 3))
    alpha[protected_people | ~valid] = 0
    # A figure's interior is opaque by definition; the feather belongs to the
    # band and the outline, never inside the body.
    core = cv2.erode(free.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    alpha[core & ~protected_people & valid] = 1.0
    alpha = np.clip(alpha, 0, 1)

    background = ~cv2.dilate((O | released | keep).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & valid
    source, tone_map = (match_tone(gen, original, background) if tone else (gen, None))
    out = pyramid_blend(original, source, alpha) if (alpha > 1e-3).any() else original.copy()
    exact = alpha <= 1e-3
    out[exact] = original[exact]  # outside the band: the original, pixel for pixel

    # The moved people stand as the model drew them; give each their real face
    # back, taken from the original photograph.
    for v in moved.values():
        pasted, info = paste_face(out, original, v["face"], v["draft"])
        v["restored"], v["info"] = pasted is not None, info
        if pasted is not None:
            out = pasted

    metrics = {
        "size": [w, h],
        "alignment": alignment,
        "band_px": r,
        "volunteer_found": bool(volunteer.any()),
        "volunteer_area_fraction": round(float(volunteer.mean()), 4),
        "changed_area_fraction": round(float((alpha > 1e-3).mean()), 4),
        "people_moved": len(moved),
        "generated_people": picked,
        "tone_map": None if tone_map is None else np.round(tone_map, 4).tolist(),
    }
    metrics.update(measure(original, gen, out, orig_people, volunteer, gen_faces, vis_emb, moved))
    checks = []
    for i, (m, _) in enumerate(orig_people):
        f = moved[i]["face"] if i in moved else _face_on(m, orig_faces)
        if f is not None and f.height >= 16:
            checks.append({"person": i + 1, "face": f, "moved": i in moved,
                           "draft": moved[i]["draft"] if i in moved else None})
    return Result(original, gen, out, alpha, volunteer, [m for m, _ in orig_people], metrics, checks=checks)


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


def face_area(kps, shape, half_width=0.95, top=0.50, chin=1.65, widest=0.25):
    """The face from above the brows to the chin, as a mask, from 5 landmarks.

    Two half ellipses sharing their widest line — the cheekbones, a little below
    the eyes: a short one up to the forehead above the brows, a long one down to
    the chin. Across, it is measured in eye distances; down, in the eye-to-mouth
    distance, so a face seen slightly from above or below is still covered from
    brow to chin.

    It takes in the eyes whole, with the brows and the lenses of any glasses. The
    narrower oval used before (`face_region`) passed through the eyes and the
    frames, so a paste through it joined one picture's nose and mouth to the
    other's eyes, with the glasses broken at the join.

    Returns (mask, eye distance)."""
    kps = np.asarray(kps, np.float32)
    eyes = kps[:2]
    ed = float(np.linalg.norm(eyes[1] - eyes[0]))
    right = (eyes[1] - eyes[0]) / ed
    down = np.array([-right[1], right[0]], np.float32)
    mid = eyes.mean(axis=0)
    # A smile lifts the mouth corners and a tilted head foreshortens the face, so
    # the eye-to-mouth distance is trusted only within the range real faces show.
    v = float(np.clip(np.dot(kps[3:].mean(axis=0) - mid, down) / 1.1, 0.95 * ed, 1.2 * ed))
    centre = mid + widest * v * down
    th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    x = half_width * ed * np.cos(th)
    y = np.where(np.sin(th) > 0, (chin - widest) * v, (top + widest) * v) * np.sin(th)
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(centre + x[:, None] * right + y[:, None] * down).astype(np.int32)], 255)
    # The Poisson clone needs a margin between the mask and the picture's edge.
    mask[:2], mask[-2:], mask[:, :2], mask[:, -2:] = 0, 0, 0, 0
    return mask, ed


def face_landmarks(rgb, face):
    """The face's 106 landmarks (InsightFace 2d106det), or None.

    Where the detector gives five points, this gives the outline: the edge of the
    face from temple down round the chin to the other temple, and the brows, eyes,
    nose and mouth. None when the model is not installed, and when its answer
    disagrees with the detector's five points (a face it could not read); the
    caller then works from the five."""
    if not weight_path(FACE_LANDMARKS).is_file():
        return None
    kps = np.asarray(face.kps, np.float32)
    box = np.asarray(face.box, np.float32)
    centre = (box[:2] + box[2:]) / 2
    # The model wants the face upright, filling two thirds of a 192-pixel square.
    angle = np.arctan2(kps[1][1] - kps[0][1], kps[1][0] - kps[0][0])
    s = 192 / (1.5 * max(box[2] - box[0], box[3] - box[1], 1.0))
    cos, sin = s * np.cos(-angle), s * np.sin(-angle)
    M = np.float32([[cos, -sin, 96 - (cos * centre[0] - sin * centre[1])],
                    [sin, cos, 96 - (sin * centre[0] + cos * centre[1])]])
    crop = cv2.warpAffine(rgb, M, (192, 192), flags=cv2.INTER_LINEAR, borderValue=0)
    sess = _session(FACE_LANDMARKS)
    # Pixel values go in as they are: the network normalises them itself.
    out = sess.run(None, {sess.get_inputs()[0].name: crop.astype(np.float32).transpose(2, 0, 1)[None]})[0]
    pts = cv2.transform((out.reshape(1, -1, 2) + 1) * 96, cv2.invertAffineTransform(M))[0]
    ed = float(np.linalg.norm(kps[1] - kps[0]))
    if max(float(np.min(np.linalg.norm(pts - k, axis=1))) for k in kps) > 0.25 * ed:
        return None
    return pts


landmarks106 = face_landmarks  # the name the whole-head code uses


OUTLINE_TOP = 0.9     # eye distances above the eyes: just under a typical hairline
OUTLINE_INSET = 0.08  # eye distances the paste stays inside both outlines


def outline_area(points, kps, shape, top=OUTLINE_TOP):
    """The whole face as a mask, from its 106 landmarks: everything inside the
    jawline, and the forehead up to `top` eye distances above the eyes.

    The landmarks stop at the brows, so the forehead is a half ellipse standing on
    the eye line, as wide as the face is there. Hair that hangs into it is not
    known here; `face_mask` cuts it out afterwards."""
    kps = np.asarray(kps, np.float32)
    eyes = kps[:2]
    ed = float(np.linalg.norm(eyes[1] - eyes[0]))
    right = (eyes[1] - eyes[0]) / ed
    down = np.array([-right[1], right[0]], np.float32)
    mid = eyes.mean(axis=0)
    hull = cv2.convexHull(np.asarray(points, np.float32))[:, 0]
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(hull).astype(np.int32)], 255)
    x, y = (hull - mid) @ right, (hull - mid) @ down
    level = x[y < 0.35 * ed]
    if top > 0 and len(level) >= 2:
        left, across = float(level.min()), float(level.max())
        th = np.linspace(np.pi, 2 * np.pi, 48)
        cap = mid + ((left + across) / 2 + (across - left) / 2 * np.cos(th))[:, None] * right \
            + (top * ed * np.sin(th))[:, None] * down
        cv2.fillPoly(mask, [np.round(cap).astype(np.int32)], 255)
    return mask


def paste_area(source, src, composite, dst, M, points=None, meshed=False):
    """Where a face paste may go, in the composite: (mask, eye distance, how).

    With the outline model, it is the part of the picture inside BOTH faces'
    outlines — the photo's face, carried over by `M`, and the face it lands on —
    drawn in a little so the seam runs over skin in both. That is the real jawline
    and most of the forehead, where the five-landmark egg (`face_area`) has to
    stay well inside any face it might meet. `how` says which was used:
    "outline", or "five landmarks" when the model is missing or could not read
    one of the faces, or the two outlines barely overlap.

    `points` are the two faces' 106 landmarks when the caller already has them
    (source's, destination's; either may be None). `meshed` says the source was
    warped onto the destination's landmarks (`_mesh_warp`): the two outlines are
    then one, and the region stops at the brows, because the mesh does — above
    them the source is still only similarity-placed, and the two would not join.
    `how` is then "mesh outline"."""
    egg, ed = face_area(dst.kps, composite.shape)
    a, b = points if points is not None else (face_landmarks(source, src), face_landmarks(composite, dst))
    if a is None or b is None:
        return egg, ed, "five landmarks"
    if meshed:
        both = outline_area(b, dst.kps, composite.shape, top=0)
    else:
        M = np.asarray(M, np.float32)
        a = cv2.transform(a[None], M)[0]
        ka = cv2.transform(np.asarray(src.kps, np.float32)[None], M)[0]
        both = outline_area(a, ka, composite.shape) & outline_area(b, dst.kps, composite.shape)
    k = max(3, int(round(2 * OUTLINE_INSET * ed))) | 1
    both = cv2.erode(both, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # The Poisson clone needs a margin between the mask and the picture's edge.
    both[:2], both[-2:], both[:, :2], both[:, -2:] = 0, 0, 0, 0
    if meshed:
        return both, ed, "mesh outline"
    if both.sum() < 0.6 * egg.sum():
        return egg, ed, "five landmarks"
    return both, ed, "outline"


def _not_face(img, region, kps, ed, tol=28.0):
    """The pixels of `region` that are plainly not this face in `img` (0/1 mask).

    Two things only:

      * something THICK that comes in from the rim — a fringe over the forehead,
        hair down the cheeks, a beard's edge, a coloured backdrop beside the face;
      * a solid blob in a colour no face has (strongly blue or green) — a sticker
        on the cheek. Not around the eyes: lenses throw blue and green reflections.

    Everything else belongs to the face whatever its colour: eyes, brows, lips,
    nostrils, stubble, a mole, glasses — and skin the light has changed. Skin in
    shadow and skin blown out by a window both keep the skin's hue and only lose
    saturation, so colour is judged by the distance from the line between grey
    and the skin's own chroma, and lightness counts only when it is under half
    the skin's (hair). Skin is sampled where it is certain, around the nose."""
    kps = np.asarray(kps, np.float32)
    core = np.zeros_like(region)
    cv2.circle(core, (int(round(kps[2][0])), int(round(kps[2][1]))), max(2, int(round(0.45 * ed))), 255, -1)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 1:] -= 128
    inside = region > 0
    sample = lab[(core > 0) & inside]
    if len(sample) < 25:
        return np.zeros_like(region)
    skin = np.median(sample, axis=0)
    s, p = skin[1:], lab[..., 1:]
    along = np.clip((p @ s) / max(float(s @ s), 1e-3), 0, 1.25)[..., None]
    off = np.linalg.norm(p - along * s, axis=2)
    foreign = (((lab[..., 0] < 0.45 * skin[0]) | (off > tol)) & inside & ~(core > 0)).astype(np.uint8)

    def disc(frac):
        k = max(3, int(round(frac * ed))) | 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    cut = np.zeros_like(foreign)
    # Thick regions touching the rim. Opening removes whatever is thinner than a
    # sixth of the eye distance — glasses frames, brows, lash and lip lines, stray
    # hairs — so those can never be what connects a region to the rim.
    thick = cv2.morphologyEx(foreign, cv2.MORPH_OPEN, disc(0.16))
    rim = inside & ~(cv2.erode(region, np.ones((5, 5), np.uint8)) > 0)
    n, labels = cv2.connectedComponents(thick, 8)
    for i in range(1, n):
        sel = labels == i
        if (sel & rim).any():
            cut[sel] = 1
    # Solid blobs in a colour no face has, away from the eyes.
    eyes = np.zeros_like(foreign)
    for q in kps[:2]:
        cv2.circle(eyes, (int(round(q[0])), int(round(q[1]))), int(round(0.42 * ed)), 1, -1)
    n, labels = cv2.connectedComponents(cv2.morphologyEx(foreign, cv2.MORPH_OPEN, disc(0.06)), 8)
    for i in range(1, n):
        sel = labels == i
        dm = np.median(lab[sel], axis=0) - skin
        if (dm[2] < -25 or dm[1] < -25) and not (sel & (eyes > 0)).any():
            cut[sel] = 1
    if not cut.any():
        return cut
    # The openings shaved the edges of what was found; grow each region back to
    # its full extent, and a little past it so no fringe of it survives.
    return cv2.dilate(cut, disc(0.20)) & cv2.dilate(foreign, disc(0.07))


def face_mask(region, images, kps, ed):
    """The part of `region` that is face in EVERY one of `images`, in one piece.

    The region is placed by landmarks, so it does not know what it contains. It is
    checked in both pictures of a paste — the photo the face comes from and the
    picture it goes onto — and what is plainly not face in either is cut away
    (`_not_face`): the donor's fringe must not land on a bare forehead, and a bare
    forehead must not land on the fringe the model drew.

    An earlier version kept only skin-coloured pixels. Glasses frames cross the
    whole face, so they split it, and a nose lit from one side is not
    skin-coloured, so it was dropped; what remained was a ragged patch."""
    cut = np.zeros_like(region)
    for img in images:
        cut |= _not_face(img, region, kps, ed)
    if not cut.any():
        return region
    k = max(3, int(round(0.10 * ed))) | 1
    mask = ((region > 0) & ~(cut > 0)).astype(np.uint8)
    # One piece: smooth the edge and keep the part that holds the nose. A hole is
    # left as a hole — it is a sticker that was cut out.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels = cv2.connectedComponents(mask, 8)
    h, w = mask.shape
    cx, cy = (int(round(v)) for v in np.asarray(kps, np.float32)[2])
    if n > 2 and 0 <= cy < h and 0 <= cx < w and labels[cy, cx] > 0:
        mask = (labels == labels[cy, cx]).astype(np.uint8)
    mask = mask * 255
    # A cut that removed most of the region means the sampling failed; keep it whole.
    return mask if mask.sum() > 0.4 * region.sum() else region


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


def relight(donor, composite, mask, ed=None):
    """Scale the donor face to the brightness and colour of the face it replaces.

    Light multiplies. A face photographed in bright light and pasted into a dim
    hall has to get darker by a RATIO — every pixel to the same fraction of what
    it was. Left alone, the Poisson clone closes the gap by SUBTRACTING the same
    amount everywhere instead: harmless on a bright cheek, but on the darker,
    slightly red skin under the nose it removes nearly all the green and blue and
    leaves the red (a blood-coloured patch), and it crushes soft shadows to black.

    So the gap is closed here first, in linear light, with a gain per channel taken
    from the two faces inside the paste — the model has already lit its own face
    for the scene, which makes it the reference. The clone is then left with a
    small correction, which subtraction handles well.

    One gain for the whole face fixes the level but carries the donor photo's own
    lighting across: a face photographed beside a window arrives with one bright
    half, one dark half and a nose shadow, in a scene lit from the front. So,
    given the eye distance `ed`, the gain also varies over the face: the ratio of
    the two faces' local averages, over a neighbourhood about the size of an eye.
    Where the light falls then follows the scene, while everything finer — the
    edges that make the features, the skin's texture — is still the photo's.
    Measured on real pairs, the ArcFace match to the person's photo is the same
    to within 0.02 whether the neighbourhood is this or the whole face. The local
    gain stays within a factor of the whole-face gain: it relights, not repaints.

    Returns (relit image, whole-face gain per channel)."""
    inside = mask > 0
    lin = lambda x: (x.astype(np.float32) / 255) ** 2.2
    a, b = lin(donor), lin(composite)
    gain = np.median(b[inside], axis=0) / np.maximum(np.median(a[inside], axis=0), 1e-3)
    gain = np.clip(gain, 0.15, 6.0).astype(np.float32)
    ratio = np.broadcast_to(gain, a.shape)
    if ed and RELIGHT_SPAN:
        m = inside.astype(np.float32)
        s = RELIGHT_SPAN * ed
        weight = np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)[..., None]
        mean = lambda x: cv2.GaussianBlur(x * m[..., None], (0, 0), s) / weight
        local = (mean(b) + 2e-3) / (mean(a) + 2e-3)
        ratio = np.where(inside[..., None], np.clip(local, gain / RELIGHT_RANGE, gain * RELIGHT_RANGE), gain)
    return np.clip((a * ratio) ** (1 / 2.2) * 255 + 0.5, 0, 255).astype(np.uint8), gain


RELIGHT_SPAN = 0.12   # in eye distances; None keeps one gain for the whole face
RELIGHT_RANGE = 4.0   # how far the local gain may stray from the whole-face gain


# Whether an added person's face is also mesh-warped onto the face the model drew
# (`paste_face`, dense). Off: the mesh gives the real face the drawn face's shape,
# and on a real gpt-image picture of three added people, "auto" took their match to
# their own photos from 0.86 / 0.88 / 0.84 to 0.79 / 0.88 / 0.78.
VISITOR_MESH = False


def paste_visitor_face(composite, visitor, volunteer, legacy=False):
    """Paste the visitor photo's biggest face onto the biggest face of the inserted
    person (`volunteer` is their mask). See `paste_face`. Returns (image, info) or
    (None, reason)."""
    h, w = composite.shape[:2]
    vf = sorted(detect_faces(visitor), key=lambda f: -f.height)
    if not vf:
        return None, "no face found in the visitor photo"
    on = [f for f in detect_faces(composite)
          if volunteer[min(h - 1, int(f.centre[1])), min(w - 1, int(f.centre[0]))]]
    if not on:
        return None, "no face found on the inserted visitor"
    return paste_face(composite, visitor, vf[0], max(on, key=lambda f: f.height), legacy=legacy, dense=VISITOR_MESH)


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
    """Replace the face at `dst` in `composite` with the face at `src` in `source`.

    Shared by the added people's faces (from the visitor photo) and, where the model
    redrew or moved someone, an original person's face (from the original photo).
    `src` and `dst` are `Face`s. The source photo is warped by the similarity that
    maps its 5 face landmarks onto the destination's, relit to the destination's
    lighting (`relight`), then Poisson-blended (seamless clone), so colour and
    brightness follow the composite at the face's border while the features, skin
    detail and glasses are the person's own. A head the model turned is declined.
    Returns (image, info) or (None, reason).

    The face goes across whole (`paste_area`): everything inside both faces'
    outlines, jawline to upper forehead, or brows to chin when only five landmarks
    are to be had. A region that stops short of the eyes leaves a face assembled
    from two. Three guards keep the clone from reading as translucent. What is
    plainly not face in either picture (thick hair or backdrop coming in from the
    rim, a sticker) is cut out of the region before cloning, leaving one solid
    piece (`face_mask`); the face is relit by a ratio first, so the clone has
    little left to correct; and the clone may move brightness freely but chroma
    only a little, so a colourful border — foliage, say — relights the face
    without tinting it.

    `dense=True` also warps the source face triangle by triangle onto the
    destination's 106 landmarks, when that model is installed, so eyes, nose, mouth
    and jawline land exactly on the destination head; the paste then follows that
    one outline and stops at the brows, where the mesh ends. A similarity cannot
    follow a face the model drew wider or longer. Measured on a real Gemini
    composite of seven people, identity rose from 0.81 to 0.85. `dense="auto"`
    does so only when the model changed the face's shape (`shape_gap` above
    SHAPE_GAP): on a face it only moved or scaled, the landmarks' few pixels of
    jitter add error and no benefit.

    `trim=False` skips the `face_mask` cut. The cut exists for a face from ANOTHER
    photo (the visitor's backdrop, hair or stickers); an original person's face
    comes from the same photograph it returns to.

    `legacy=True` runs the original behaviour (a plain oval, no guards), kept for
    comparison."""
    h, w = composite.shape[:2]
    M, _ = cv2.estimateAffinePartial2D(src.kps.astype(np.float32), dst.kps.astype(np.float32), method=cv2.LMEDS)
    if M is None:
        return None, "the face landmarks could not be matched"
    # A head the model drew turned cannot take a frontal photo's face: the paste
    # would land half on imagined geometry. Decline rather than produce that.
    gap = pose_gap(src.kps, dst.kps, M)
    if not legacy:
        for key, limit in POSE_GATES.items():
            if gap[key] > limit:
                what = {"residual": "the AI drew the face in a different pose",
                        "yaw_delta": "the AI turned the head sideways",
                        "pitch_delta": "the AI tilted the head up or down"}[key]
                return None, f"{what} (measured {gap[key]}, limit {limit})"
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    warped = cv2.warpAffine(source, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    # The region comes from the landmarks of the face on the inserted person, so it
    # is theirs by construction. It is not intersected with the person mask, which
    # is coarse (quarter resolution) and often misses part of a face under a hat; a
    # ragged mask makes the Poisson clone keep the generated face.
    how, meshed, gap_shape = "legacy oval", False, None
    if legacy:
        mask, _, ed = face_region(dst.kps, composite.shape)
    else:
        sp, dp = face_landmarks(source, src), face_landmarks(composite, dst)
        if dense and sp is not None and dp is not None:
            gap_shape = shape_gap(sp, dp, float(np.linalg.norm(dst.kps[1] - dst.kps[0])))
            if dense != "auto" or (gap_shape is not None and gap_shape > SHAPE_GAP):
                warped = _mesh_warp(source, sp, dp, warped)
                meshed = True
        mask, ed, how = paste_area(source, src, composite, dst, M, points=(sp, dp), meshed=meshed)
        if trim:
            mask = face_mask(mask, [warped, composite], dst.kps, ed)
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return None, "the face region is too small"
    gain = np.ones(3, np.float32)
    if not legacy:
        warped, gain = relight(warped, composite, mask, ed)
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
    return out, {"source_face_px": round(src.height), "composite_face_px": round(dst.height),
                 "scale": round(scale, 3), "upscaled": scale > 1.05, "pose_gap": gap,
                 "relight_gain": [round(float(g), 3) for g in gain], "region": how, "mesh": meshed,
                 "shape_gap": None if gap_shape is None else round(gap_shape, 4)}


# --------------------------------------------------------------------------- measure
def _psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-9 else round(10 * np.log10(255 ** 2 / mse), 2)


def measure(original, generated, protected, orig_people, volunteer, gen_faces, vis_emb, moved=None):
    """Per original person: ArcFace similarity and pixel change, unprotected vs protected.

    `moved` (from `find_moved`) marks the people the model re-staged. They are no
    longer where they stood, so pixel differences against the original mean
    nothing; their identity is measured where they stand now."""
    h, w = original.shape[:2]
    orig_faces = detect_faces(original)
    people = []
    for i, (m, score) in enumerate(orig_people):
        visible = m & ~volunteer
        row = {"person": i + 1, "area_fraction": round(float(m.mean()), 4),
               "covered_by_visitor": round(float((m & volunteer).sum() / max(1, m.sum())), 3)}
        mv = (moved or {}).get(i)
        if mv is not None:
            e0 = mv["face"].embedding
            ep = embed(protected, mv["draft"].kps)
            row.update(face_px=round(mv["face"].height), moved=True, face_covered=False,
                       face_restored=bool(mv.get("restored")),
                       arcface_generative=round(float(mv["similarity"]), 4),
                       arcface_protected=None if e0 is None or ep is None else round(float(e0 @ ep), 4))
            if not mv.get("restored"):
                row["reason"] = mv.get("info")
            people.append(row)
            continue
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
            "min_arcface_protected": round(float(np.min([p["arcface_protected"] for p in faces])), 4),
            "faces_lost_by_generative": sum(p["arcface_generative"] is None for p in faces),
        }
    summary["people_moved"] = sum(bool(p.get("moved")) for p in people)
    summary["moved_faces_restored"] = sum(bool(p.get("moved") and p.get("face_restored")) for p in people)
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
        result = protect_faces(scene, generated, visitor, denoise=a.denoise, region=a.region,
                               background=not a.keep_ai_background, visitor_face=not a.no_visitor_face)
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


DENOISE_FLOOR = 0.95  # grain removal may cost a face this much of its identity (ArcFace) and no more


def _degrained(img, face, strength, reach=1.3):
    """`_denoised` at the greatest strength, up to `strength`, that leaves the face
    itself. Returns (image, strength used).

    The filter works over a fixed number of pixels, so what is grain on a face 400
    pixels tall is the features themselves on one of 130. Measured on such a face,
    in a clean photo, strength 6 took its ArcFace match to itself down to 0.89 and
    strength 3 to 0.95. So the strength is halved until the match is DENOISE_FLOOR
    or better — the cost the full strength has on the photos it was set for."""
    h = float(strength)
    while h >= 1:
        out = _denoised(img, face, h, reach)
        e = embed(out, face.kps)
        if face.embedding is None or e is None or float(e @ face.embedding) >= DENOISE_FLOOR:
            return out, h
        h /= 2
    return img, 0.0


def protect_faces(original, generated, visitor=None, min_face=16, denoise=6, dense=True, region="head", bend=True,
                  background=True, visitor_face=True):
    """Faces-only protection: keep the AI's whole picture, restore every face.

    The generated picture is aligned onto the original and kept as it is: bodies,
    poses, the added people, the background and the light. Only faces are replaced:
    each original person's face from the original photo, wherever the model put
    that person, and every added person's face from the visitor photo — which may
    show several people; each face in it goes onto the new figure the model drew
    for that person (`donor_faces`, `pair_faces`). With `visitor_face=False` the
    added people are still paired and measured, and keep the model's faces.
    Face pastes use `paste_face` (landmark alignment, head-turn gate, relight,
    Poisson blend).
    `denoise` takes the sensor grain off each original face first (0 = off), at
    that strength or the greatest below it that the face can take (`_degrained`).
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
        source, row["denoise"] = _degrained(original, o, denoise, reach=2.2 if region == "head" else 1.3)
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
            masks.append(face_area(g.kps, out.shape)[0])
            row.update(pasted=True, region="face")
        people.append(row)

    # The added people: every face in the visitor photo, each on the new AI face
    # most like it. A face the model drew too loosely to score is paired by
    # elimination only when every original person has been accounted for —
    # otherwise the face left over may be one of theirs.
    taken = {j for j, _, _ in match.values()}
    added = []  # (receipt row, face in the visitor photo, AI face or None)
    if visitor is not None:
        donors = donor_faces(visitor)
        spare = [g for j, g in enumerate(gen_faces) if j not in taken and g.embedding is not None]
        pairs = pair_faces(donors, spare, leftover=len(match) == len(orig_faces))
        for a, v in enumerate(donors):
            g = spare[pairs[a]] if a in pairs else None
            entry = {"visitor": a + 1, "pasted": False, "arcface_before": None, "arcface_after": None}
            if g is None:
                entry["reason"] = ("no new face in the AI picture" if not spare
                                   else "the AI did not draw this person, or drew them unrecognisably")
            else:
                if v.embedding is not None:
                    entry["arcface_before"] = round(float(g.embedding @ v.embedding), 4)
                if not visitor_face:
                    entry["reason"] = "“Use the added people’s real faces” is unticked"
                else:
                    pasted, info = paste_face(out, visitor, v, g, dense=VISITOR_MESH)
                    if pasted is None:
                        entry["reason"] = info
                    else:
                        out = pasted
                        masks.append(face_area(g.kps, out.shape)[0])
                        entry.update(pasted=True, **info)
            added.append((entry, v, g))

    # The background: measure how much the model changed it, and optionally put it back.
    faces_alpha = np.zeros((h, w), np.uint8)
    for m in masks:
        faces_alpha = np.maximum(faces_alpha, m)
    zone = people_zone((h, w), orig_people + gen_people, extra=faces_alpha)
    bg_ai, heat_ai = background_change(original, base, zone)
    keep = np.zeros((h, w), np.float32)
    if background:
        out, keep = restore_background(original, out, zone)
    bg_out, _ = background_change(original, out, zone)

    # Identity after, measured in the final picture at each person's redrawn face.
    # `checks` is the page's face check (see `face_checks`); `rows`, the CLI's strip.
    rows, checks = [], []
    for row in people:
        i = row["person"] - 1
        o = orig_faces[i]
        g = gen_faces[match[i][0]] if i in match else None
        if g is not None and row.get("pasted"):
            e = embed(out, g.kps)
            row["arcface_protected"] = round(float(e @ o.embedding), 4) if e is not None else None
        status = "missing" if g is None else f"restored_{row['region']}" if row.get("pasted") else "ai_face"
        checks.append({"label": f"Person {row['person']}", "kind": "original", "status": status,
                       "note": row.get("reason"), "face_px": row["face_px"],
                       "before": face_crop(original, o, 256),
                       "draft": None if g is None else face_crop(base, g, 256),
                       "result": None if g is None else face_crop(out, g, 256),
                       "score_draft": row["arcface_generative"], "score_result": row["arcface_protected"]})
        if g is None:
            continue
        rows.append(np.hstack([_labelled("original", face_crop(original, o, 160)),
                               _labelled(f"AI {row['arcface_generative']}", face_crop(base, g, 160)),
                               _labelled(f"restored {row['arcface_protected']}", face_crop(out, g, 160))]))
    for n, (entry, v, g) in enumerate(added, 1):
        if entry["pasted"]:
            e = embed(out, g.kps)
            entry["arcface_after"] = (None if e is None or v.embedding is None
                                      else round(float(e @ v.embedding), 4))
        shown = entry["arcface_after"] if entry["pasted"] else entry["arcface_before"]
        checks.append({"label": f"Added person {n}" if len(added) > 1 else "Added person", "kind": "visitor",
                       "status": "pasted" if entry["pasted"] else ("missing" if g is None else "ai_face"),
                       "note": entry.get("reason"), "face_px": None if g is None else round(g.height),
                       "before": face_crop(visitor, v, 256),
                       "draft": None if g is None else face_crop(base, g, 256),
                       "result": None if g is None else face_crop(out, g, 256),
                       "score_draft": entry["arcface_before"], "score_result": shown})
        if g is None:
            continue
        if rows and n == 1:
            rows.append(np.full((6, 480, 3), 255, np.uint8))
        rows.append(np.hstack([_labelled("visitor photo", face_crop(visitor, v, 160)),
                               _labelled(f"AI {entry['arcface_before']}", face_crop(base, g, 160)),
                               _labelled(f"{'own face' if entry['pasted'] else 'AI face kept'} {shown}",
                                         face_crop(out, g, 160))]))
    visitor_rows = [entry for entry, _, _ in added]
    visitor_metrics = {}
    if visitor_rows and visitor_rows[0]["arcface_before"] is not None:
        first = visitor_rows[0]
        visitor_metrics = {"arcface_generative": first["arcface_before"],
                           "arcface_protected": first["arcface_after"] if first["pasted"] else first["arcface_before"]}
    if visitor_rows:
        visitor_face_row = visitor_rows[0]
    elif visitor is not None:
        visitor_face_row = {"pasted": False, "reason": "no face was found in the photo of the person to add"}
    else:
        visitor_face_row = {}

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
        "volunteer_found": any(g is not None for _, _, g in added),
        # From the AI: everything but the pasted faces and the restored background.
        "changed_area_fraction": round(float(((alpha <= 0.5) & (keep < 0.5)).mean()), 4),
        "background": {"restored": bool(background), "generative": bg_ai, "protected": bg_out,
                       "people_zone_fraction": round(float((zone > 0).mean()), 4),
                       "changed_threshold_delta_e": BG_DELTA_E},
        "band_px": 0, "original_people": people, "visitor": visitor_metrics,
        "visitor_face": visitor_face_row, "visitors": visitor_rows, "summary": summary,
    }
    # Result.alpha is where the picture is the model's drawing (the page's "Changed
    # areas"): here, everything that is neither a restored face nor restored background.
    res = Result(original, base, out, (1 - alpha) * (1 - keep), np.zeros((h, w), bool), [], metrics)
    res.visitors = [{**entry, "donor": v, "target": g} for entry, v, g in added]
    if rows:
        res.faces["people_strip"] = np.vstack(rows)
    res.faces["checks"] = checks
    if heat_ai is not None:
        res.faces["background_heat"] = background_heat(original, heat_ai, zone)
    return res


def add_visitor_face(result, visitor, paste=True):
    """Give every added person their own face, from the visitor photo, and measure it.

    The photo may show several people. Each face in it is paired with the figure
    the model drew for that person (`pair_faces`) and pasted there (`paste_face`),
    unless the model posed the head differently. With `paste=False` the pairing
    and the measurements are still made, and every face stays the model's.

    Fills `result.visitors` (one entry per face in the photo), `result.faces`
    ("pasted": the picture with the faces in, "strip": a labelled figure) and
    `result.metrics` ("visitors": all of them, "visitor_face": the biggest)."""
    donors = donor_faces(visitor)
    if not donors:
        result.metrics["visitor_face"] = {"pasted": False, "reason": "no face was found in the photo of the person to add"}
        result.metrics["visitors"] = []
        return
    h, w = result.protected.shape[:2]
    targets = [f for f in detect_faces(result.protected)
               if result.volunteer[min(h - 1, max(0, int(f.centre[1]))), min(w - 1, max(0, int(f.centre[0])))]]
    for f in targets:
        f.embedding = embed(result.protected, f.kps)
    pairs = pair_faces(donors, targets)
    current, rows, strips = result.protected, [], []
    for a, donor in enumerate(donors):
        entry = {"visitor": a + 1, "pasted": False, "arcface_before": None, "arcface_after": None}
        target = targets[pairs[a]] if a in pairs else None
        if target is None:
            entry["reason"] = "the AI did not draw this person, or drew them unrecognisably"
        else:
            if donor.embedding is not None and target.embedding is not None:
                entry["arcface_before"] = round(float(donor.embedding @ target.embedding), 4)
            if not paste:
                entry["reason"] = "“Use the added people’s real faces” is unticked"
            else:
                pasted, info = paste_face(current, visitor, donor, target, dense=VISITOR_MESH)
                if pasted is None:
                    entry["reason"] = info
                else:
                    after = embed(pasted, target.kps)
                    entry.update(pasted=True, **info)
                    if after is not None and donor.embedding is not None:
                        entry["arcface_after"] = round(float(after @ donor.embedding), 4)
                    tiles = [face_crop(visitor, donor, 160), face_crop(current, target, 160), face_crop(pasted, target, 160)]
                    labels = ["their photo", f"AI draft {entry['arcface_before']}", f"own face {entry['arcface_after']}"]
                    for t, lab in zip(tiles, labels):
                        cv2.rectangle(t, (0, 0), (160, 18), (0, 0, 0), -1)
                        cv2.putText(t, lab, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                    strips.append(np.hstack(tiles))
                    current = pasted
        rows.append(entry)
        result.visitors.append({**entry, "donor": donor, "target": target})
    if any(r["pasted"] for r in rows):
        result.faces["pasted"] = current
        result.faces["strip"] = np.vstack(strips)
    result.metrics["visitors"] = rows
    result.metrics["visitor_face"] = rows[0]


def face_checks(result, final=None, visitor=None, size=256):
    """Before / AI draft / result, per person, for the page's face check.

    Every tile is cropped around that person's OWN face in that picture, so the
    face fills each tile the same way even when the model moved the person. One
    dict per person: label, kind ("original" | "visitor"), status, note, the
    three crops (RGB arrays, or None) and the two identity scores (vs. the real
    face: the original photograph's, or the visitor photo's).

    status — original people:  kept (their own pixels), covered (a new person
    stands in front of the face), moved (model re-staged them; real face put
    back), moved_ai_face (re-staged, and the real face could not be used).
    Added people: pasted (their real face), ai_face (the model's face kept),
    missing (not found in the picture). Faces-only protection (`protect_faces`)
    builds its own list, where an original person is restored_head, restored_face,
    ai_face or missing."""
    if result.faces.get("checks") is not None:
        return result.faces["checks"]
    if final is None:
        final = result.faces.get("pasted")
        final = result.protected if final is None else final
    rows = []
    by_person = {p["person"]: p for p in result.metrics["original_people"]}
    for c in result.checks:
        p, f = by_person[c["person"]], c["face"]
        at = c["draft"] if c["moved"] else f
        if c["moved"]:
            status = "moved" if p.get("face_restored") else "moved_ai_face"
        else:
            status = "covered" if p.get("face_covered") else "kept"
        rows.append({"label": f"Person {c['person']}", "kind": "original", "status": status,
                     "note": p.get("reason"), "face_px": round(f.height),
                     "before": face_crop(result.original, f, size),
                     "draft": face_crop(result.generated, at, size),
                     "result": face_crop(final, at, size),
                     "score_draft": p.get("arcface_generative"), "score_result": p.get("arcface_protected")})
    many = len(result.visitors) > 1
    for n, v in enumerate(result.visitors, 1):
        t = v["target"]
        rows.append({"label": f"Added person {n}" if many else "Added person", "kind": "visitor",
                     "status": "pasted" if v["pasted"] else ("missing" if t is None else "ai_face"),
                     "note": v.get("reason"), "face_px": None if t is None else round(t.height),
                     "before": None if visitor is None else face_crop(visitor, v["donor"], size),
                     "draft": None if t is None else face_crop(result.protected, t, size),
                     "result": None if t is None else face_crop(final, t, size),
                     "score_draft": v.get("arcface_before"),
                     "score_result": v.get("arcface_after") if v["pasted"] else v.get("arcface_before")})
    return rows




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
