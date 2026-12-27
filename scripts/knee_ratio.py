"""Illustrative knee template with eight within-view projection constraints.

fit_knee(spec) -> (parts, rows). See synthetic_knee() for all required keys.
Each view is one rectified orthographic image with square pixels. Each value
is a positive length in pixels or [[x1, y1], [x2, y2]] in that image. Use
opposing extrema of the indicated bone, excluding other bones. Width is
horizontal in front, bilateral and axial views. Depth is horizontal in
lateral and vertical in axial. Height is vertical in lateral. Endpoints are
projected onto the indicated image axis, not measured along the diagonal.

The views can have different scales. No absolute length, projection angle,
pose, joint gap or unmeasured anatomy is recovered. Output is a schematic
in arbitrary RAS units (+X right, +Y anterior, +Z superior). The positive
scale bounds, priors and warning thresholds are illustration choices only.
"""
import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear
from skimage.measure import marching_cubes


def synthetic_knee():
    """Invented screen measurements, including a pair of horizontal spans."""
    return {
        "front": {"femur_right_width": [[50, 95], [350, 95]],
                  "tibia_right_width": [[80, 132], [320, 132]]},
        "bilateral": {"femur_right_width": 240, "tibia_right_width": 192,
                      "femur_left_width": 210, "tibia_left_width": 207},
        "lateral": {"femur_right_depth": 250, "tibia_right_depth": 180,
                    "patella_right_depth": 82, "patella_right_height": 140},
        "axial": {"patella_right_depth": 76, "patella_right_width": 130},
    }


# The order of the columns is shared by the design matrix and the mesh fit.
SCALES = ("femur_right_width", "tibia_right_width", "femur_left_width",
          "tibia_left_width", "femur_right_depth", "tibia_right_depth",
          "patella_right_depth", "patella_right_height", "patella_right_width")
PENALTIES = (0.06, 0.06, 0.06, 0.06, 0.08, 0.08, 0.06, 0.08, 0.08)
VIEWS = {"front": "右膝正位", "bilateral": "双膝正位", "lateral": "右膝侧位", "axial": "右髌骨轴位"}
# view, numerator column, denominator column, label
RATIOS = (
    ("front", 1, 0, "右胫骨宽 / 右股骨宽"),
    ("bilateral", 1, 0, "右胫骨宽 / 右股骨宽"),
    ("bilateral", 3, 2, "左胫骨宽 / 左股骨宽"),
    ("bilateral", 2, 0, "左股骨宽 / 右股骨宽"),
    ("bilateral", 3, 1, "左胫骨宽 / 右胫骨宽"),
    ("lateral", 5, 4, "右胫骨前后径 / 右股骨前后径"),
    ("lateral", 6, 7, "右髌骨前后径 / 高"),
    ("axial", 6, 8, "右髌骨前后径 / 宽"),
)
AXIS = {"width": 0, "depth": 1, "height": 2}
NAMES = {"femur": ("股骨", "#f2debb"), "tibia": ("胫骨", "#a6d4df"),
         "fibula": ("腓骨", "#81b6bd"), "patella": ("髌骨", "#e6a078")}


def _targets(spec):
    if not isinstance(spec, dict) or spec.keys() != VIEWS.keys():
        raise ValueError("Expected front, bilateral, lateral and axial views.")
    lengths = {}
    for view, values in spec.items():
        cols = {c for v, i, j, _ in RATIOS if view == v for c in (i, j)}
        if not isinstance(values, dict) or values.keys() != {SCALES[c] for c in cols}:
            raise ValueError(f"Check measurement names in {view}.")
        for c in cols:
            key = SCALES[c]
            value = values[key]
            if isinstance(value, list):
                if (len(value) != 2 or any(not isinstance(p, list) or len(p) != 2 for p in value)
                        or any(type(n) not in (int, float) or not 0 <= n <= 1e7 for p in value for n in p)):
                    raise ValueError(f"Expected two finite pixel points for {view}/{key}.")
                vertical = key.endswith("height") or (view == "axial" and key.endswith("depth"))
                value = abs(value[1][int(vertical)] - value[0][int(vertical)])
            if type(value) not in (int, float) or not 1e-6 <= value <= 1e7:
                raise ValueError(f"Expected a finite positive pixel span for {view}/{key}.")
            lengths[view, c] = value
    return np.array([lengths[v, i] / lengths[v, j] for v, i, j, _ in RATIOS])


def _union(a, b, radius=4.0):
    """Rounded union of two implicit fields (positive inside)."""
    blend = np.maximum(radius - np.abs(a - b), 0)
    return np.maximum(a, b) + blend**2 / (4 * radius)


def _template(bone):
    # A single analytic field per bone keeps the two condyles and flared
    # shaft connected, without requiring a mesh library or external atlas.
    bounds = {"femur": ((-47, 48), (-45, 39), (-3, 124)),
              "tibia": ((-45, 45), (-39, 36), (-128, 10)),
              "fibula": ((21, 57), (-30, 11), (-128, -5)),
              "patella": ((-30, 30), (23, 62), (-4, 61))}
    step = 1.7 if bone in ("femur", "tibia") else 1.25
    box = bounds[bone]
    x, y, z = np.ogrid[tuple(slice(lo, hi, step) for lo, hi in box)]

    def oval(cx, cy, cz, rx, ry, rz, power=2):
        d = abs((x-cx)/rx)**power + abs((y-cy)/ry)**power + abs((z-cz)/rz)**power
        return min(rx, ry, rz) * (1 - d**(1/power))

    def shaft(profile):
        # z, lateral and anterior offsets, transverse and AP radii
        levels = np.array(profile)
        low, high = levels[0, 0], levels[-1, 0]
        sections = PchipInterpolator(levels[:, 0], levels[:, 1:], axis=0)
        cx, cy, rx, ry = sections(z.ravel().clip(low, high)).T
        side = np.minimum(rx, ry) * (1 - np.hypot((x-cx)/rx, (y-cy)/ry))
        return np.minimum(side, np.minimum(z-low, high-z))

    if bone == "femur":
        medial = oval(-21, -4, 24, 19, 32, 21, 2.35)
        lateral = oval(21, -3, 25, 19.5, 33, 21, 2.35)
        # Keep the posterior intercondylar notch. Join the fronts higher up.
        bridge = oval(0, 10, 30, 31, 17, 17)
        body = shaft([(26, 0, 0, 34, 19), (42, 1, 1, 30, 21),
                      (65, 3, 2, 19, 16), (92, 6, 1, 14, 14), (118, 10, -1, 13, 14)])
        field = _union(_union(medial, lateral, 2), _union(bridge, body, 8), 7)
    elif bone == "tibia":
        body = shaft([(-122, 3, 1, 12, 13), (-89, 1, 1, 13, 15),
                      (-52, 0, 2, 16, 18), (-31, 0, 0, 24, 21), (-14, 0, -2, 33, 21)])
        plateau = _union(oval(-17, -3, -13, 20, 26, 9, 3.1),
                         oval(17, -4, -13, 20, 23, 9, 3.1), 5)
        ridge = oval(0, -3, -6, 7, 11, 8)
        tubercle = oval(0, 18, -36, 8, 7, 17)
        field = _union(_union(body, plateau, 6), _union(ridge, tubercle), 4)
    elif bone == "fibula":
        body = shaft([(-122, 34, -6, 5, 6), (-67, 37, -9, 5, 5),
                      (-39, 42, -13, 5, 6), (-22, 44, -15, 7, 7)])
        field = _union(body, oval(45, -15, -23, 9, 10, 11))
    else:
        # Rounded superior base, narrower inferior pole and posterior ridge.
        u = (z - 28)/22
        field = 1 - u*u - (x/(22*(1 + .25*u)))**2
        field = field - ((y - 42 + 1.8*np.exp(-(x/6)**2) - 2*u)/10)**2

    vertices, faces, _, _ = marching_cubes(field, 0, spacing=(step,)*3,
                                            gradient_direction="ascent", allow_degenerate=False)
    return vertices + np.array([lo for lo, _ in box]), faces


def _parts(compact):
    parts = []
    for bone, (label, color) in NAMES.items():
        vertices, faces = _template(bone)
        if compact:
            import trimesh
            mesh = trimesh.Trimesh(vertices, faces, process=False)
            mesh = mesh.simplify_quadric_decimation(face_count=1200)
            if not mesh.is_volume or mesh.euler_number != 2 or mesh.body_count != 1:
                raise ValueError("Template simplification failed. Retry without compact mode.")
            vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        for side, prefix, sign in (("right", "右", 1), ("left", "左", -1)):
            base = vertices.copy()
            base[:, 0] = (base[:, 0] + 64) * sign
            axes = [title for key, title in (("width", "宽"), ("depth", "前后径"), ("height", "高"))
                    if f"{bone}_{side}_{key}" in SCALES]
            method = "按投影比例调整" + "、".join(axes) if axes else "示意形态，未测量"
            parts.append(dict(name=f"{bone}_{side}", label=prefix+label, color=color, base=base,
                              fit=base.copy(), faces=(faces if sign == 1 else faces[:, ::-1]).copy(),
                              method=method))
    return {part["name"]: part for part in parts}


def _measure(parts, state):
    spans = []
    for key in SCALES:
        name, dim = key.rsplit("_", 1)
        spans.append(np.ptp(parts[name][state][:, AXIS[dim]]))
    return np.array([spans[i] / spans[j] for _, i, j, _ in RATIOS])


def fit_knee(spec, *, compact=False):
    """Return (parts, rows) with corresponding base/fit vertices and dimensionless ratios.

    The log-scale system shares one variable per observed bone axis across
    all views. Unobserved dimensions stay fixed. Warn on appreciable
    disagreement. Reject gross conflicts or a non-improving aggregate.
    compact=True simplifies each template *before* measuring and fitting.
    """
    target = _targets(spec)
    parts = _parts(compact)
    before = _measure(parts, "base")
    design = np.zeros((len(RATIOS), len(SCALES)))
    for row, (_, i, j, _) in enumerate(RATIOS):
        design[row, i], design[row, j] = 1, -1
    rhs = np.log(target/before)
    result = lsq_linear(np.vstack([design, np.diag(np.sqrt(PENALTIES))]),
                        np.r_[rhs, np.zeros(len(SCALES))], bounds=np.log([.82, 1.2]))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Unable to fit the schematic.")
    for key, factor in zip(SCALES, np.exp(result.x)):
        name, dim = key.rsplit("_", 1)
        values = parts[name]["fit"][:, AXIS[dim]]
        pivot = (values.min() + values.max()) / 2
        values[:] = pivot + factor*(values - pivot)

    # Maintain the schematic clearances. These translations are guesses.
    for side, sign in (("right", 1), ("left", -1)):
        tibia, fibula = parts["tibia_"+side], parts["fibula_"+side]
        fibula["fit"][:, 0] += sign * (np.ptp(tibia["fit"][:, 0]) - np.ptp(tibia["base"][:, 0])) / 2
    patella, femur = parts["patella_right"], parts["femur_right"]
    patella["fit"][:, 1] += (femur["fit"][:, 1].max() - femur["base"][:, 1].max()
                             + patella["base"][:, 1].min() - patella["fit"][:, 1].min())

    after = _measure(parts, "fit")
    error = np.log(target/after)
    if not np.isfinite(error).all() or np.max(abs(error)) > np.log(1.40):
        raise ValueError("Incompatible spans. Check the view, axes and bone labels.")
    initial = np.linalg.norm(rhs)
    if initial > 1e-10 and initial - np.linalg.norm(error) <= 1e-12:
        raise ValueError("No aggregate improvement. Check for conflicting measurements.")
    if np.max(abs(error)) > np.log(1.03):
        warnings.warn("Some projected spans disagree. Inspect all target and achieved ratios.", stacklevel=2)
    rows = [dict(label=label, view=VIEWS[view], before=float(b), target=float(t), after=float(a))
            for (view, _, _, label), b, t, a in zip(RATIOS, before, target, after)]
    return list(parts.values()), rows
