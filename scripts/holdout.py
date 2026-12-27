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
    """Four synthetic specimens. Generate the held-out top projections only after fitting."""
    box = np.zeros((9, 8, 7), dtype=bool)
    box[1:7, 2:7, 1:5] = True
    cut = box.copy()
    cut[5:7, 4:7, 1:5] = False
    step = box.copy()
    step[5:7, 4:7, 3:5] = False
    hollow = box.copy()
    hollow[2:6, 3:6, 2:4] = False
    front, side = project(cut, "front"), project(cut, "side")
    fitted = fit_hull(front, side)
    specimens = {"cut": cut, "step": step, "hollow": hollow, "box": box}
    # All four samples must share the two inputs and the one frozen prediction.
    for ref in specimens.values():
        for view, mask in (("front", front), ("side", side)):
            np.testing.assert_array_equal(project(ref, view), mask)
    scores = {k: {v: compare(project(fitted, v), project(ref, v))
                  for v in ("front", "side", "top")} for k, ref in specimens.items()}
    # Only a synthetic specimen provides the full reference volume. Keep these
    # per-layer counts out of compare() and the two-mask CLI's holdout.json.
    truth = {}
    for name, ref in specimens.items():
        layers = np.count_nonzero(fitted != ref, axis=(0, 1))
        truth[name] = dict(layers=layers.tolist(), excess=int((fitted & ~ref).sum()),
                           missing=int((ref & ~fitted).sum()))
    return dict(shape=list(box.shape), fitted=np.argwhere(fitted).tolist(), truth=truth,
                specimens={k: np.argwhere(ref).tolist() for k, ref in specimens.items()},
                scores=scores)


def verify_example(*, include_truth=False):
    demo = example()
    expected_layers = {"cut": [6,6,6,6], "step": [0,0,6,6],
                       "hollow": [0,12,12,0], "box": [0,0,0,0]}
    if set(demo["scores"]) != set(expected_layers) or len(demo["fitted"]) != 120:
        raise AssertionError("Unexpected fixture or envelope")
    for name, results in demo["scores"].items():
        layers = expected_layers[name]
        if demo["truth"][name] != dict(layers=[0,*layers,0,0], excess=sum(layers), missing=0):
            raise AssertionError(("synthetic volume difference", name))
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
    if include_truth:
        return dict(projections=demo["scores"], synthetic_truth=demo["truth"])
    return demo["scores"]


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--truth", action="store_true",
                     help="Include differences from the four known synthetic volumes only")
    print(json.dumps(verify_example(include_truth=cli.parse_args().truth), indent=2))
