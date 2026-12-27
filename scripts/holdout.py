"""Two-mask visual hull and independent top-view check on an aligned voxel grid.

Volumes have axes (X,Y,Z). Image columns/rows point along (-X,-Z) for
front, (+Y,-Z) for side and (-X,+Y) for top. No resizing or registration.
"""
import json
from pathlib import Path

import numpy as np


def fit_hull(front, side):
    """Use only the two training silhouettes. The top view is never an input."""
    if any(m.ndim != 2 or m.dtype != np.bool_ for m in (front, side)):
        raise ValueError("Require two binary masks")
    if front.shape[0] != side.shape[0] or front.size * side.shape[1] > 64_000_000:
        raise ValueError("Require matched row grids and <=64M voxels.")
    if not front.any() or not np.array_equal(front.any(1), side.any(1)):
        raise ValueError("Silhouettes disagree on occupied rows or are empty.")
    volume = front[::-1, ::-1].T[:, None, :] & side[::-1, :].T[None, :, :]
    volume.setflags(write=False)
    return volume


def project(volume, view):
    if view == "front":
        return volume.any(axis=1).T[::-1, ::-1]
    if view == "side":
        return volume.any(axis=0).T[::-1, :]
    if view == "top":
        return volume.any(axis=2).T[:, ::-1]
    raise ValueError("Unknown projection")


def compare(predicted, observed):
    """XOR count over the entire image. Excess and missing are directional."""
    if (predicted.shape != observed.shape or predicted.ndim != 2
            or any(a.dtype != np.bool_ for a in (predicted, observed))):
        raise ValueError("Use binary projections on the same grid, without resampling.")
    excess = int(np.count_nonzero(predicted & ~observed))
    missing = int(np.count_nonzero(observed & ~predicted))
    return dict(pixels=int(observed.size), different=excess+missing, excess=excess, missing=missing)


def example():
    """Fixed synthetic pair. Generate the held-out top projections only after fitting."""
    box = np.zeros((9, 8, 7), dtype=bool)
    box[1:7, 2:7, 1:5] = True
    cut = box.copy()
    cut[5:7, 4:7, 1:5] = False
    front, side = project(cut, "front"), project(cut, "side")
    fitted = fit_hull(front, side)
    # Same inputs imply the same frozen prediction for both specimens.
    for view, mask in (("front", front), ("side", side)):
        np.testing.assert_array_equal(project(box, view), mask)
    specimens = {"cut": cut, "box": box}
    scores = {k: {v: compare(project(fitted, v), project(ref, v))
                  for v in ("front", "side", "top")} for k, ref in specimens.items()}
    return dict(shape=list(box.shape), fitted=np.argwhere(fitted).tolist(),
                specimens={k: np.argwhere(ref).tolist() for k, ref in specimens.items()},
                scores=scores)


def verify_example():
    demo = example()
    for name, results in demo["scores"].items():
        for view, pixels in (("front", 63), ("side", 56), ("top", 72)):
            n = 6 if (name, view) == ("cut", "top") else 0
            expected = dict(pixels=pixels, different=n, excess=n, missing=0)
            if results[view] != expected:
                raise AssertionError((name, view, results[view]))
    # The standalone page must use these exact synthetic coordinates and scores.
    html = Path(__file__).resolve().parents[1] / "examples" / "holdout.html"
    embedded = html.read_text(encoding="utf-8").split(
        '<script id="sample" type="application/json">', 1)[1].split("</script>", 1)[0]
    if json.loads(embedded) != demo:
        raise AssertionError("The bundled demo differs from the synthetic fixture")
    return demo["scores"]


if __name__ == "__main__":
    print(json.dumps(verify_example(), indent=2))
