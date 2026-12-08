"""Who is who, and who moved — the decisions `protect` makes before it composes.

Two rules, checked here on hand-built faces (no models, no images):

  pair_faces   a photo of several people being added: each face must go onto
               the figure the model drew for THAT person, not onto whichever
               figure is biggest.
  find_moved   an original person the model moved or resized must not have
               their old pixels written back where they used to stand; one the
               model left alone must.

Run:  python tests/test_people_logic.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from server.protect import Face, find_moved, pair_faces

RNG = np.random.default_rng(20261207)
failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    failures += 0 if ok else 1


def identity():
    v = RNG.normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def drawn(v, likeness):
    """A model's drawing of identity `v`: cosine similarity `likeness` to it."""
    n = RNG.normal(size=512).astype(np.float32)
    n -= (n @ v) * v
    n /= np.linalg.norm(n)
    return (likeness * v + np.sqrt(1 - likeness ** 2) * n).astype(np.float32)


def face(cx, cy, height, emb):
    half = height / 2
    box = np.float32([cx - 0.4 * height, cy - half, cx + 0.4 * height, cy + half])
    kps = np.float32([[cx - 0.2 * height, cy - 0.1 * height], [cx + 0.2 * height, cy - 0.1 * height],
                      [cx, cy + 0.05 * height], [cx - 0.15 * height, cy + 0.25 * height],
                      [cx + 0.15 * height, cy + 0.25 * height]])
    return Face(box, kps, 0.9, emb)


def body(shape, cx, cy, height):
    """A person mask: a box from just above the face down to the bottom of the frame."""
    m = np.zeros(shape, bool)
    m[max(0, int(cy - height)):, max(0, int(cx - 1.2 * height)):int(cx + 1.2 * height)] = True
    return m


# ------------------------------------------------------------------ pair_faces
print("pair_faces")
a, b, c = identity(), identity(), identity()
donors = [face(100, 100, 80, a), face(300, 100, 70, b), face(500, 100, 70, c)]
# The model drew them in another order, each only loosely like their photo.
targets = [face(700, 400, 60, drawn(c, 0.55)), face(200, 400, 66, drawn(a, 0.53)), face(450, 400, 60, drawn(b, 0.50))]
check("each face goes to its own figure, whatever the order", pair_faces(donors, targets) == {0: 1, 1: 2, 2: 0},
      str(pair_faces(donors, targets)))
# One drawn too loosely to recognise: the two that score pair first, the last pair is by elimination.
loose = [face(700, 400, 60, drawn(c, 0.55)), face(200, 400, 66, drawn(a, 0.05)), face(450, 400, 60, drawn(b, 0.50))]
check("an unrecognisable last figure is paired by elimination", pair_faces(donors, loose) == {1: 2, 2: 0, 0: 1},
      str(pair_faces(donors, loose)))
# Two unrecognisable: guessing which is which would put a face on the wrong person.
vague = [face(700, 400, 60, drawn(c, 0.55)), face(200, 400, 66, drawn(a, 0.05)), face(450, 400, 60, drawn(b, 0.04))]
check("two unrecognisable figures are left alone", pair_faces(donors, vague) == {2: 0}, str(pair_faces(donors, vague)))
check("one person added, one figure: paired even when drawn loosely",
      pair_faces([face(100, 100, 80, a)], [face(400, 400, 60, drawn(a, 0.08))]) == {0: 0})
check("more people in the photo than figures drawn", pair_faces(donors, targets[:1]) == {2: 0},
      str(pair_faces(donors, targets[:1])))

# ------------------------------------------------------------------ find_moved
print("find_moved")
shape = (1000, 800)
valid = np.ones(shape, bool)
man, friend = identity(), identity()
orig_face = face(400, 300, 130, man)
orig_people = [(body(shape, 400, 300, 130), 0.99)]


def moved_for(gen_face, gen_mask, donors_=(), valid_=valid, orig_faces=None, people=None):
    return find_moved(people or orig_people, orig_faces or [orig_face], [(gen_mask, 0.99)], [gen_face],
                      list(donors_), valid_)


# Redrawn in place: the face drifts a few pixels, as every generative redraw does.
kept = face(404, 297, 126, drawn(man, 0.73))
check("a face redrawn in place is not 'moved'", moved_for(kept, body(shape, 404, 297, 126)) == {})
# Stepped back to line up with newcomers: same spot, about half the size.
back = face(410, 330, 70, drawn(man, 0.73))
got = moved_for(back, body(shape, 410, 330, 70))
check("a person shrunk to half size is 'moved'", list(got) == [0] and got[0]["draft"] is back, str(list(got)))
# Walked to the other side of the frame at the same size.
across = face(650, 300, 128, drawn(man, 0.7))
check("a person shifted across the frame is 'moved'", list(moved_for(across, body(shape, 650, 300, 128))) == [0])
# A different face where they stood (a newcomer in front): nothing to go on.
stranger = face(410, 330, 70, drawn(friend, 0.8))
check("a stranger's face is not mistaken for them", moved_for(stranger, body(shape, 410, 330, 70)) == {})
# The small face is a better match to someone being ADDED than to the original person.
lookalike = face(410, 330, 70, drawn(man, 0.4))
rival = face(100, 100, 80, lookalike.embedding.copy())
check("a figure that matches an added person better is theirs", moved_for(lookalike, body(shape, 410, 330, 70),
                                                                          donors_=[rival]) == {})
# The model's picture does not reach the place they left: their pixels must stay.
cut = valid.copy()
cut[:, 300:] = False
check("no AI picture behind their old place: left alone", moved_for(back, body(shape, 410, 330, 70), valid_=cut) == {})
# Two original people; only one of them was moved.
other = face(150, 300, 120, friend)
both = [(body(shape, 400, 300, 130) & ~body(shape, 150, 300, 120), 0.99), (body(shape, 150, 300, 120), 0.99)]
got = find_moved(both, [orig_face, other],
                 [(body(shape, 610, 330, 70), 0.99), (body(shape, 152, 302, 118), 0.99)],
                 [face(610, 330, 70, drawn(man, 0.7)), face(152, 302, 118, drawn(friend, 0.75))], [], valid)
check("in a group, only the person who moved is flagged", list(got) == [0], str(list(got)))

print("FAILED" if failures else "people logic passed")
sys.exit(1 if failures else 0)
