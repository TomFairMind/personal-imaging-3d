"""Generate a wholly synthetic demo and exercise the local conversion pipeline.

Usage: python -B scripts/selftest.py --out NEW_DIRECTORY
No external data, models, or downloads are used. Intermediates are temporary.
"""
import argparse
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from PIL import Image
from pydicom import uid
from pydicom.dataset import FileDataset, FileMetaDataset

import anatomy
import holdout
from dicom_input import convert_ct, xray_preview


# Known RAS coordinate grid: columns run right to left; rows anterior to posterior.
AFFINE = np.array([[-1., 0., 0., 60.], [0., -1.25, 0., 35.],
                   [0., 0., 1.5, -54.], [0., 0., 0., 1.]])


def phantom():
    """Geometric shapes for exercising the layer controls, not anatomical references."""
    i, j, k = np.ogrid[:121, :57, :73]
    x, y, z = 60-i, 35-j*1.25, k*1.5-54

    def oval(cx, cy, cz, rx, ry, rz):
        return ((x-cx)/rx)**2 + ((y-cy)/ry)**2 + ((z-cz)/rz)**2 <= 1

    envelope = oval(0, 0, 0, 57, 33, 82)
    hu = np.where(envelope, 30, -1000).astype(np.int16)
    radius = np.sqrt((x/48)**2 + (y/26)**2) + (z/92)**2
    rings = (np.abs(radius-0.97) < .045) & (np.abs(z) <= 33) & (np.abs(z % 12 - 6) <= 1.6)
    masks = {
        "lung_left": oval(-22, -1, 8, 14, 15, 30),
        "lung_right": oval(21, -1, 5, 16, 17, 34),
        "heart": oval(-4, 10, -4.5, 11, 10, 17),
        "liver": oval(15, 1, -36, 20, 14, 9),
        "aorta": oval(-3, -9, 0, 3, 3, 41),
        "muscle_left": oval(-12, -24, -1, 6, 4, 28),
        "muscle_right": oval(12, -24, -2, 6, 4, 30),
        "rib": rings,
        "vertebrae": oval(0, -21, 0, 6, 5, 45),
        "sternum": oval(0, 23, 9, 3, 3, 28),
    }
    # Disjoint synthetic masks. The threshold boundary (300) is intentionally
    # also present outside the ring structures.
    for name, value in zip(masks, [-740, -720, 90, 70, 300, 48, 48, 810, 630, 690]):
        masks[name] &= hu == 30
        hu[masks[name]] = value
    return hu, masks


def dicom(pixels, modality):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = uid.ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = (uid.CTImageStorage if modality == "CT"
                                    else uid.DigitalXRayImageStorageForPresentation)
    meta.MediaStorageSOPInstanceUID = uid.generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientID = "SYNTHETIC"
    ds.Modality = modality
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.BitsStored = ds.BitsAllocated = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = pixels.astype("<u2").tobytes()
    return ds


def rejects(message, func, *args):
    try:
        func(*args)
    except ValueError as exc:
        if message.lower() in str(exc).lower():
            return
        raise
    raise AssertionError(f"Expected rejection: {message}")


def exercise_ct(work, hu):
    folder = work / "series"
    folder.mkdir()
    study, series, frame = (uid.generate_uid() for _ in range(3))
    n = hu.shape[2]
    for k in reversed(range(n)):
        ds = dicom((hu[:, :, k].T + 1024) // 2, "CT")
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.InstanceNumber = n-k
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [-60, -35, -54+1.5*k]
        ds.PixelSpacing, ds.SpacingBetweenSlices = [1.25, 1], 1.5
        ds.RescaleSlope, ds.RescaleIntercept = 2, -1024
        ds.save_as(folder / f"{n-k:03}.dcm", enforce_file_format=True)
        if k == n // 2:
            middle = ds

    ct = work / "converted" / "ct.nii.gz"
    convert_ct(folder, ct)
    actual, affine = anatomy.read_ct(ct)
    np.testing.assert_array_equal(actual, hu)
    np.testing.assert_allclose(affine, AFFINE, rtol=0, atol=1e-6)
    source = json.loads((ct.parent / "source_map.json").read_text(encoding="utf8"))
    np.testing.assert_array_equal([s["instance_number"] for s in source["slices"]], np.arange(n, 0, -1))
    np.testing.assert_equal(source["slices"][n//2]["sop_instance_uid"], str(middle.SOPInstanceUID))

    path = folder / f"{middle.InstanceNumber:03}.dcm"
    middle.PatientID = "SYNTHETIC_SECOND"
    middle.save_as(path, enforce_file_format=True)
    rejects("patient", convert_ct, folder, work / "mixed" / "ct.nii")
    path.unlink()
    rejects("gapped", convert_ct, folder, work / "gap" / "ct.nii")
    return ct


def exercise_dx(work, hu):
    # Sum a synthetic volume along one axis, then store in reversed polarity.
    signal = (hu.astype(float) + 1000).sum(axis=1).T[::-1]
    expected = np.rint(255 * signal / signal.max()).astype(np.uint8)
    dx = work / "projection.dcm"
    ds = dicom(255-expected, "DX")
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.PresentationLUTShape = "INVERSE"
    ds.ViewPosition = "PA"
    ds.PixelSpacing = [1, 1]
    ds.save_as(dx, enforce_file_format=True)
    image, label = xray_preview(dx)
    np.testing.assert_array_equal(np.asarray(image), expected)
    np.testing.assert_equal(label, "DX PA")
    ds.PixelSpacing = [1, 2]
    ds.save_as(work / "nonsquare.dcm", enforce_file_format=True)
    corrected, _ = xray_preview(work / "nonsquare.dcm")
    np.testing.assert_equal(corrected.size, (ds.Columns, round(ds.Rows/2)))
    return dx


def exercise_hull(work, hu):
    solid = hu > -1000
    front, side = work / "front.png", work / "side.png"
    for p, mask in ((front, solid.any(axis=1).T[::-1]), (side, solid.any(axis=0).T[::-1, ::-1])):
        Image.fromarray(mask.astype(np.uint8)*255).save(p)
    args = argparse.Namespace(front=front, side=side, rectified=False, faces=6000,
                              xray=[], out=work / "hull")
    rejects("rectified", anatomy.hull, args)
    args.rectified = True
    anatomy.hull(args)
    row, = json.loads((args.out / "index.json").read_text(encoding="utf8"))
    np.testing.assert_equal((row["name"], row["simulated"], row["units"]),
                            ("visual_hull", True, "arbitrary"))
    if (args.out/"preview.glb").exists() or "模拟 / 无比例尺" not in (args.out/"view.html").read_text():
        raise AssertionError("The envelope must remain separate and unscaled.")


def exercise_holdout(work):
    scores = holdout.verify_example()
    # Define the expected masks directly in screen rows and columns. They
    # must agree with the demo even if a project / fit axis pair is reversed.
    front = np.zeros((7,9), bool)
    side = np.zeros((7,8), bool)
    top = np.zeros((8,9), bool)
    front[2:6,2:8] = True
    side[2:6,2:7] = True
    top[2:7,2:8] = True
    cut = top.copy()
    cut[4:7,2:4] = False
    fixed = holdout.fit_hull(front,side)
    box = np.zeros((9,8,7), bool)
    box[1:7,2:7,1:5] = True
    np.testing.assert_array_equal(fixed,box)
    np.testing.assert_array_equal(holdout.project(fixed,"top"),top)
    if fixed.flags.writeable:
        raise AssertionError("Expected a frozen two-view result")
    np.testing.assert_equal(holdout.compare(cut,top)["missing"],6)

    def save(name, mask):
        path = work / (name+".png")
        Image.fromarray(mask.astype("uint8")*255).save(path)
        return path

    # A cube has identical projections. Reusing an input file would score 0/49.
    square = np.zeros((7,7), bool)
    square[1:6,1:6] = True
    cube = argparse.Namespace(front=save("cube-front",square),side=save("cube-side",square),
                              rectified=True,faces=6000,xray=[],out=work/"cube")
    for view in ("front","side"):
        cube.holdout_top = getattr(cube,view)
        rejects(f"reuses --{view}",anatomy.hull,cube)
        if cube.out.exists():
            raise AssertionError("A reused view must not produce output")
    cube.holdout_top = save("cube-top",square)
    anatomy.hull(cube)
    result = json.loads((cube.out/"holdout.json").read_text(encoding="utf8"))
    np.testing.assert_equal(result["scores"]["top"],dict(pixels=49,different=0,excess=0,missing=0))

    args = argparse.Namespace(front=save("f",front),side=save("s",side),rectified=True,
                              faces=6000,xray=[],out=work/"invalid")
    args.holdout_top = save("wrong",top.T)
    rejects("same grid",anatomy.hull,args)
    for name,mask in (("box",top),("cut",cut)):
        args.out = work/name
        args.holdout_top = save(name,mask)
        anatomy.hull(args)
        report = json.loads((args.out/"holdout.json").read_text(encoding="utf8"))
        np.testing.assert_equal(report["scores"],scores[name])
        if set(report) != {"fitted_views","held_out","geometry","scores"}:
            raise AssertionError("Synthetic reference volumes must not enter silhouette reports")
    # Changing the held-out mask must never change the exported geometry.
    if (work/"box/view.html").read_bytes() != (work/"cut/view.html").read_bytes():
        raise AssertionError("The held-out mask altered the reconstruction")


def save_mask(folder, name, mask, affine=AFFINE):
    image = nib.Nifti1Image(mask.astype(np.uint8), affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, folder / f"{name}.nii.gz")


def exercise_build(work, out, ct, dx, hu, masks):
    args = argparse.Namespace(ct=ct, masks=None, xray=[], faces=35000,
                              dense=300, out=work / "threshold")
    anatomy.build(args)
    row, = json.loads((args.out / "index.json").read_text(encoding="utf8"))
    np.testing.assert_equal(row["voxels"], int((hu >= 300).sum()))

    args.masks = work / "layers"
    args.masks.mkdir()
    args.dense = None
    args.out = work / "empty"
    save_mask(args.masks, "heart", np.zeros_like(hu))
    rejects("nonempty", anatomy.build, args)
    args.out = work / "shifted"
    shifted = AFFINE.copy()
    shifted[0, 3] += 1
    save_mask(args.masks, "heart", masks["heart"], shifted)
    rejects("grid mismatch", anatomy.build, args)

    for name, mask in masks.items():
        save_mask(args.masks, name, mask)
    args.out, args.xray = out, [dx]
    anatomy.build(args)
    page = out / "view.html"
    html = page.read_text(encoding="utf8")
    heading = "<h1>结构浏览</h1>"
    if heading not in html:
        raise AssertionError("Update the synthetic demo heading for the current viewer")
    html = html.replace(heading, '<h1 style="color:#ffcc72">全合成演示</h1>')
    html = html.replace("<title>", "<title>全合成演示 · ", 1)
    html = html.replace("<footer>", "<footer>演示中的结构全部为虚构几何体。")
    page.write_text(html, encoding="utf8")

    rows = json.loads((out / "index.json").read_text(encoding="utf8"))
    np.testing.assert_equal(sorted(r["name"] for r in rows), sorted(masks))
    for r in rows:
        counts = masks[r["name"]].sum(axis=(0, 1))
        first, last = np.flatnonzero(counts)[[0, -1]] + 1
        np.testing.assert_equal((r["k_first"], r["k_last"], r["sample_k"]),
                                (int(first), int(last), int(counts.argmax())+1))
    scene = json.loads(html.split('<script id="scene" type="application/json">')[1].split("</script>")[0])
    np.testing.assert_equal(len(scene["xrays"]), 1)
    np.testing.assert_equal(len(scene["sheets"]), len(masks))
    import trimesh
    glb = trimesh.load(out/"preview.glb")
    np.testing.assert_equal(len(glb.geometry), len(masks))
    for part in scene["parts"]:
        if part["name"] in ("lung_left", "lung_right"):
            vertices = np.frombuffer(base64.b64decode(part["vertices"]), "<f4").reshape(-1, 3)
            # RAS has positive X on the right. Compare the entire mesh bound
            # with the half-voxel surfaces expected from the binary mask.
            indices = np.argwhere(masks[part["name"]])
            lo, hi = indices.min(axis=0)-.5, indices.max(axis=0)+.5
            corners = nib.affines.apply_affine(AFFINE, [lo, hi])
            np.testing.assert_allclose(vertices.min(axis=0), corners.min(axis=0), atol=.001)
            np.testing.assert_allclose(vertices.max(axis=0), corners.max(axis=0), atol=.001)
            exported = glb.geometry["preview_"+part["name"]]
            expected = vertices[:,[0,2,1]] * [.001,.001,-.001]
            np.testing.assert_allclose(exported.bounds, [expected.min(0),expected.max(0)], atol=1e-6)
            if exported.volume <= 0:
                raise AssertionError("Check GLB winding")
    browse = argparse.Namespace(ct=ct,mask=args.masks/"liver.nii.gz",window="soft",
                                range=(7,19),out=out/"slices")
    anatomy.slices(browse)
    review = browse.out/"review.html"
    body = review.read_text(encoding="utf8")
    review.write_text(body.replace("CT 相邻层核对","全合成演示 · 虚构切面"),encoding="utf8")
    np.testing.assert_equal(len(list(browse.out.glob("*.png"))),26)
    if "__PARAMS__" in body or "[7, 19, 73," not in body:
        raise AssertionError("Missing slice interval")
    with Image.open(browse.out/"soft-0013.png") as raw, Image.open(browse.out/"overlay-soft-0013.png") as marked:
        if np.array_equal(raw,marked):
            raise AssertionError("Missing overlay")
    browse.range = (1,74)
    rejects("interval",anatomy.slices,browse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New demo folder outside the skill")
    out = parser.parse_args().out.expanduser().resolve()
    if out.exists() or out.is_relative_to(anatomy.ROOT):
        parser.error("Use a new directory outside the skill")
    with TemporaryDirectory(prefix="synthetic-imaging-") as temp:
        work = Path(temp)
        hu, masks = phantom()
        ct = exercise_ct(work, hu)
        dx = exercise_dx(work, hu)
        exercise_hull(work, hu)
        exercise_holdout(work)
        exercise_build(work, out, ct, dx, hu, masks)
    print("Synthetic checks passed. Open view.html in the new demo folder.")


if __name__ == "__main__":
    main()
