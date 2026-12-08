"""Check server/protect.py on a simulated generative composite (no API needed).

The "model" here pastes a visitor into the picnic photograph, then does what a real
generative editor tends to do to the rest of the picture: re-renders it slightly
shifted and scaled, regrades the colour, adds noise and JPEG loss, and subtly
redraws every original face. Protection must find the visitor, keep the original
people's pixels exactly, and so restore their ArcFace similarity, while keeping the
visitor as the model drew them. Faces-only protection (`protect_faces`) runs on the
same picture: it must keep the model's drawing, put every real head back on it, give
the added person their own face, and put the original background back.

    python tests/test_protect.py            # writes outputs/protect/selftest/
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server import protect as P  # noqa: E402


def simulated_generation(scene, visitor, rng):
    h, w = scene.shape[:2]
    # The visitor: their largest person mask, scaled to an adult's height here.
    people = P.people_masks(visitor)
    m = max(people, key=lambda p: p[0].sum())[0]
    ys, xs = np.nonzero(m)
    crop, cm = visitor[ys.min():ys.max() + 1, xs.min():xs.max() + 1], m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    target_h = int(0.55 * h)
    k = target_h / crop.shape[0]
    crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cm = cv2.resize(cm.astype(np.float32), (crop.shape[1], crop.shape[0])) > 0.5
    x0, y0 = int(0.80 * w) - crop.shape[1] // 2, int(0.86 * h) - crop.shape[0]
    x0 = min(max(0, x0), w - crop.shape[1])
    y0 = max(0, y0)
    crop, cm = crop[: h - y0], cm[: h - y0]
    out = scene.copy()
    region = out[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]]
    region[cm] = crop[cm]
    pasted = np.zeros((h, w), bool)
    pasted[y0:y0 + cm.shape[0], x0:x0 + cm.shape[1]] = cm

    # Redraw every original face a little: a smooth warp plus smoothing.
    for f in P.detect_faces(scene):
        c, s = f.centre, f.height
        x_a, y_a = int(max(0, c[0] - s)), int(max(0, c[1] - s))
        x_b, y_b = int(min(w, c[0] + s)), int(min(h, c[1] + s))
        patch = out[y_a:y_b, x_a:x_b]
        ph, pw = patch.shape[:2]
        gy, gx = np.mgrid[:ph, :pw].astype(np.float32)
        amp = 0.06 * s
        dx = amp * np.sin(gy / (0.35 * s) + rng.uniform(0, 6))
        dy = amp * np.sin(gx / (0.4 * s) + rng.uniform(0, 6))
        warped = cv2.remap(patch, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        warped = cv2.bilateralFilter(warped, 7, 30, 5)
        fade = np.clip(1 - np.hypot(gx - pw / 2, gy - ph / 2) / (0.9 * s), 0, 1)[..., None]
        out[y_a:y_b, x_a:x_b] = (warped * fade + patch * (1 - fade)).astype(np.uint8)

    # Re-render: small scale and shift, colour regrade, noise, JPEG.
    M = np.float32([[1.015, 0, -8], [0, 1.015, 5]])
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    pasted = cv2.warpAffine(pasted.astype(np.uint8), M, (w, h)) > 0
    out = 255 * ((out / 255.0) ** 0.92) * np.array([1.04, 1.0, 0.95])
    out = np.clip(out + rng.normal(0, 2.0, out.shape), 0, 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    out = cv2.cvtColor(cv2.imdecode(jpg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    # The generated picture lives in its own frame; undo M to get the truth in the original's.
    truth = cv2.warpAffine(pasted.astype(np.uint8), cv2.invertAffineTransform(M), (w, h)) > 0
    return out, truth


def main():
    rng = np.random.default_rng(3)
    scene = P.read_rgb(ROOT / "public/families/park-picnic.jpg")
    visitor = P.read_rgb(ROOT / "public/scene-bank/grace-hopper.jpg")
    generated, truth = simulated_generation(scene, visitor, rng)
    result = P.protect(scene, generated, visitor)
    out = P.save(result, ROOT / "outputs/protect/selftest")
    m = result.metrics
    P.print_summary(m)

    iou = (result.volunteer & truth).sum() / max(1, (result.volunteer | truth).sum())
    outside = result.alpha <= 1e-3
    faces = [p for p in m["original_people"] if p.get("arcface_protected") is not None and not p["face_covered"]]
    checks = {
        "aligned with a homography": m["alignment"]["method"] == "homography",
        f"visitor found (IoU {iou:.2f} with the truth)": iou > 0.6,
        "outside the band the original is untouched": np.array_equal(result.protected[outside], scene[outside]),
        "at least two original faces measured": len(faces) >= 2,
        "protection restores identity (ArcFace >= 0.99)": all(p["arcface_protected"] >= 0.99 for p in faces),
        "the generative model drifted them (ArcFace < 0.97)": all((p["arcface_generative"] or 0) < 0.97 for p in faces),
        "original people's pixels unchanged (MAD < 1)": m["summary"]["mean_pixel_mad_protected"] < 1,
        "visitor kept as the model drew them": (m["visitor"].get("arcface_protected") or 0)
                                               >= (m["visitor"].get("arcface_generative") or 0) - 0.05,
    }
    print()
    for k, ok in checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {k}")
    print(f"-> {out}")

    # Faces-only protection of the same picture.
    faces_only = P.protect_faces(scene, generated, visitor)
    fm = faces_only.metrics
    P.save(faces_only, ROOT / "outputs/protect/selftest-faces")
    people, added, bg = fm["original_people"], fm["visitors"], fm["background"]
    rows = P.face_checks(faces_only)
    first = max(P.detect_faces(scene), key=lambda f: f.height)
    first.embedding = P.embed(scene, first.kps)
    cleaned, strength = P._degrained(scene, first, 6)
    kept = float(P.embed(cleaned, first.kps) @ first.embedding)
    faces_checks = {
        f"every original face is found again and restored ({sum(bool(p.get('pasted')) for p in people)} of {len(people)})":
            len(people) >= 2 and all(p.get("pasted") for p in people),
        f"their identity comes back ({[p['arcface_generative'] for p in people]} -> {[p['arcface_protected'] for p in people]})":
            all(p["arcface_protected"] >= 0.9 and p["arcface_protected"] > p["arcface_generative"] + 0.1 for p in people),
        f"grain removal stays inside its identity budget (strength {strength}, match {kept:.3f})":
            strength == 0 or kept >= P.DENOISE_FLOOR,
        f"the added person gets their own face ({added[0].get('arcface_after') if added else None})":
            len(added) == 1 and added[0]["pasted"] and added[0]["arcface_after"] >= 0.85,
        f"the original background is put back (similarity {bg['generative']['ssim']} -> {bg['protected']['ssim']})":
            bg["protected"]["ssim"] >= 0.99 > bg["generative"]["ssim"],
        f"the map of AI-drawn areas leaves the restored background out ({100 * fm['changed_area_fraction']:.0f}% from the AI)":
            fm["changed_area_fraction"] < 0.5 and abs(float(faces_only.alpha.mean()) - fm["changed_area_fraction"]) < 0.05,
        "the face check lists everyone, original and added":
            [r["status"] for r in rows] == ["restored_head"] * len(people) + ["pasted"],
    }
    print("faces only")
    for k, ok in faces_checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {k}")
    if not all(checks.values()) or not all(faces_checks.values()):
        raise SystemExit("protect selftest FAILED")
    print("protect selftest passed")


if __name__ == "__main__":
    main()
