"""Experimental offline adapter for one specific, independently obtained 3 mm model.

No downloads or telemetry. Only for structural visualization with trusted files.
This is not the upstream inference pipeline and has no clinical validation.
"""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform
import torch
from torch import nn
from dynamic_network_architectures.architectures.unet import PlainConvUNet

from anatomy import folder, read_ct

# Published TotalSegmentator total 3 mm archive, fold 0. The archive directory
# and the dataset name in the plans can differ. Match on contents, not names.
FILES = {
    "plans.json": "56a77544a7a1523f33ec21cc6060b68855ad73f351c764c0d62c3b25761610b0",
    "dataset.json": "e804e08ad8912e3a6f541741c8c78799d75acbd3f4f3f18ff5f211bbd3da961a",
    "fold_0/checkpoint_final.pth": "54d7634ce6294da418b4eb2a23b3fe55bc3821d1c6856a007156a439dd2e6b83",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_net(path):
    for name, expected in FILES.items():
        if digest(path / name) != expected:
            raise ValueError("Unsupported model files. Use the upstream tool to create masks.")
    plans = json.loads((path / "plans.json").read_text())
    labels = json.loads((path / "dataset.json").read_text())["labels"]
    # Only the fixed 3-D PlainConvUNet in the pinned plans is supported.
    model = PlainConvUNet(
        input_channels=1, n_stages=5, features_per_stage=[32, 64, 128, 256, 320],
        conv_op=nn.Conv3d, kernel_sizes=[3]*5, strides=[1, 2, 2, 2, 2],
        n_conv_per_stage=2, num_classes=len(labels), n_conv_per_stage_decoder=2,
        conv_bias=True, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True}, deep_supervision=False)
    permitted = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
                 np.dtypes.Float64DType, np.dtypes.Float32DType]
    with torch.serialization.safe_globals(permitted):
        data = torch.load(path / "fold_0/checkpoint_final.pth", weights_only=True, map_location="cpu")
    model.load_state_dict(data["network_weights"], strict=True)
    return model.eval(), plans["foreground_intensity_properties_per_channel"]["0"], labels


def model_grid(shape, affine):
    # A world-aligned RAS lattice covering even oblique voxel centres.
    ends = list(product(*[(0, n-1) for n in shape]))
    world = nib.affines.apply_affine(affine, ends)
    size = np.ceil(np.ptp(world, axis=0)/3) + 1
    if not np.isfinite(size).all() or min(size) < 2 or max(size) > 512:
        raise ValueError("Unsupported extent")
    ras = np.diag([3., 3., 3., 1.])
    ras[:3, 3] = (world.min(axis=0)+world.max(axis=0)-3*(size-1))/2
    return tuple(size.astype(int)), ras


@torch.inference_mode()
def predict(ct, affine, path, device):
    size, ras = model_grid(ct.shape, affine)
    patch = np.array([112, 112, 128])
    padded = np.maximum(size[::-1], patch)
    if 118 * 4 * int(np.prod(padded)) > 2500 * 1024**2:
        raise ValueError("Too large for this preview adapter. Use external masks.")
    model, stats, labels = load_net(path)
    model.to(device)
    # Sample the source in RAS, then transpose to the model's S,A,R order.
    v = affine_transform(ct, np.linalg.inv(affine) @ ras, output_shape=size,
                         order=1, cval=-1024, prefilter=False).T
    v = np.clip(v, stats["percentile_00_5"], stats["percentile_99_5"])
    v = (v - stats["mean"])/stats["std"]
    gap = padded - v.shape
    start = gap // 2
    v = np.pad(v, list(zip(start, gap-start)))
    offsets = [np.rint(np.linspace(0, n-p, 1+int(np.ceil(2*(n-p)/p)))).astype(int)
               for n, p in zip(padded, patch)]
    coords = np.ogrid[tuple(slice(n) for n in patch)]
    weight = np.exp(-0.5*sum(((ax-(n-1)/2)/(n/8))**2 for ax,n in zip(coords,patch)))
    weight = np.maximum(weight, 1e-7).astype("f4")
    scores = np.zeros((len(labels), *padded), dtype="f4")
    for corner in product(*offsets):
        region = tuple(slice(a, a+p) for a, p in zip(corner, patch))
        x = torch.from_numpy(np.ascontiguousarray(v[region], dtype="f4"))[None, None]
        pred = model(x.to(device))[0].cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError("Invalid logits")
        scores[(slice(None), *region)] += pred * weight
        del pred
    # Positive sum of weights is common to all classes. Chunk the argmax.
    small = np.empty(tuple(padded), dtype=np.uint8)
    for z in range(len(small)):
        small[z] = scores[:,z].argmax(axis=0)
    del scores
    small = small[tuple(slice(a, a+n) for a,n in zip(start,size[::-1]))].T
    native = affine_transform(small, np.linalg.inv(ras) @ affine, output_shape=ct.shape,
                              order=0, mode="nearest", prefilter=False)
    return native, labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ct", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True, help="Trusted local directory containing plans.json")
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = folder(a.out)
    ct, affine = read_ct(a.ct)
    ids, labels = predict(ct, affine, a.weights, a.device)
    found = set(np.unique(ids))
    names = []
    for key, idx in labels.items():
        if idx and idx in found and "cyst" not in key:
            im = nib.Nifti1Image((ids == idx).astype(np.uint8), affine)
            im.header.set_xyzt_units("mm")
            im.set_sform(affine, code=1)
            nib.save(im, out/(key+".nii.gz"))
            names.append(key)
    record = dict(model="experimental 3 mm preview", ct_sha256=digest(a.ct),
                  emitted=names, verified=False, device=a.device)
    (out/"preview.json").write_text(json.dumps(record, indent=2))
    print(f"Produced {len(names)} unverified masks. Empty or missing labels do not exclude anatomy.")


if __name__ == "__main__":
    main()
