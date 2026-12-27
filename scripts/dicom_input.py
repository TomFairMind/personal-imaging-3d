"""Private, local input helpers for trusted DICOM exports.

Both pixels and the slice index can identify a person. Keep the entire output
directory private. Neither function strips burned-in text or registers studies.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from pydicom import uid

_CLASSES = {
    "CT": {uid.CTImageStorage},
    "CR": {uid.ComputedRadiographyImageStorage},
    "DX": {uid.DigitalXRayImageStorageForPresentation, uid.DigitalXRayImageStorageForProcessing},
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path, modalities, *, header=False):
    _require(path.is_file() and path.stat().st_size <= 256 * 1024**2, "Invalid or oversized DICOM file")
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=header)
        meta = ds.file_meta
        valid = (
            ds.Modality in modalities and ds.SOPClassUID in _CLASSES[ds.Modality]
            and ds.SOPClassUID == meta.MediaStorageSOPClassUID
            and ds.SOPInstanceUID == meta.MediaStorageSOPInstanceUID
            and ds.SOPInstanceUID.is_valid
            and int(ds.get("NumberOfFrames", 1)) == 1 and ds.SamplesPerPixel == 1
            and ds.PhotometricInterpretation in ("MONOCHROME1", "MONOCHROME2")
            and ds.BitsAllocated in (8, 16) and 0 < ds.BitsStored <= ds.BitsAllocated
            and ds.Rows > 0 and ds.Columns > 0 and ds.Rows * ds.Columns <= 64 * 1024**2
            and not any(tag in ds for tag in (
                "SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence",
                "RealWorldValueMappingSequence", "ModalityLUTSequence",
            ))
        )
    except Exception:
        raise ValueError("Unreadable or incomplete DICOM object") from None
    _require(valid, "Expected matching single-frame monochrome " + "/".join(modalities) + " storage")
    return ds


def _values(ds):
    try:
        pixels = ds.pixel_array
    except Exception:
        raise ValueError("Cannot decode DICOM pixels. Check encoding and installed codecs.") from None
    _require(pixels.shape == (ds.Rows, ds.Columns), "Unexpected pixel array shape")
    if ds.Modality == "CT" or "RescaleSlope" in ds or "RescaleIntercept" in ds:
        slope, intercept = float(ds.RescaleSlope), float(ds.RescaleIntercept)
        _require(np.isfinite([slope, intercept]).all() and slope != 0, "Invalid linear rescale")
        pixels = pixels.astype(np.float32) * slope + intercept
        _require(np.isfinite(pixels).all(), "Nonfinite rescaled pixels")
    return pixels


def _ct_header(ds):
    # Identity tags are only compared in memory and never copied to the map.
    person = tuple(str(ds.get(k) or "").strip() for k in (
        "PatientID", "IssuerOfPatientID", "PatientName", "PatientBirthDate", "PatientSex"
    ))
    ids = (ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID)
    _require(person[0] and all(x.is_valid for x in ids), "Missing patient ID or invalid study/series/frame UID")
    kind = str(ds.get("ImageType", "")).upper()
    _require(not any(t in kind for t in ("SCOUT", "LOCALIZER", "LOCALISER", "TOPOGRAM", "SURVIEW")),
             "Scout images are unsupported")
    _require(float(ds.get("GantryDetectorTilt", 0)) == 0, "Tilted acquisitions are unsupported")
    _require(ds.get("AnatomicalOrientationType", "BIPED") == "BIPED", "Unsupported anatomical axes")
    image_type = ds.get("ImageType", [])
    _require(len(image_type) >= 3 and image_type[0] == "ORIGINAL" and
             ds.get("MultiEnergyCTAcquisition", "NO") == "NO", "Need original conventional CT")
    _require(ds.PhotometricInterpretation == "MONOCHROME2" and ds.get("RescaleType", "HU") == "HU",
             "Unsupported CT pixel interpretation or units")
    if "PixelPaddingValue" in ds:
        padding = [ds.PixelPaddingValue, ds.get("PixelPaddingRangeLimit", ds.PixelPaddingValue)]
        _require(max(float(x)*float(ds.RescaleSlope)+float(ds.RescaleIntercept) for x in padding) <= -1000,
                 "Non-air padding needs separate processing")
    matrix = (ds.Rows, ds.Columns)
    iop = np.asarray(ds.ImageOrientationPatient, dtype=float)
    pos = np.asarray(ds.ImagePositionPatient, dtype=float)
    spacing = np.asarray(ds.PixelSpacing, dtype=float)
    _require(iop.shape == (6,) and pos.shape == (3,) and spacing.shape == (2,)
             and np.isfinite(np.r_[iop, pos, spacing]).all() and (spacing > 0).all(),
             "Invalid CT spatial metadata")
    axes = iop.reshape(2, 3)
    _require(np.allclose(axes @ axes.T, np.eye(2), atol=1e-5, rtol=0), "Invalid CT orientation")
    return (person, ids, matrix), axes, pos, spacing


def _stack(folder):
    _require(folder.is_dir(), "Expected one CT series directory")
    records, seen = [], set()
    for path in folder.rglob("*"):
        if path.is_dir() or path.name == ".DS_Store" or path.name.startswith("._"):
            continue
        _require(len(records) < 8192, "Too many slices")
        ds = _read(path, ("CT",), header=True)
        key, axes, pos, spacing = _ct_header(ds)
        if not records:
            ref, basis, step = key, axes, spacing
        _require(key == ref, "Mixed patient, study, series, frame or matrix")
        _require(np.allclose(axes, basis, rtol=0, atol=1e-5)
                 and np.allclose(spacing, step, rtol=1e-5, atol=1e-6), "Inconsistent in-plane grid")
        _require(ds.SOPInstanceUID not in seen, "Duplicate CT instance")
        seen.add(ds.SOPInstanceUID)
        number = int(ds.InstanceNumber) if ds.get("InstanceNumber") is not None else None
        declared = float(ds.SpacingBetweenSlices) if ds.get("SpacingBetweenSlices") is not None else None
        records.append((path, pos, ds.SOPInstanceUID, number, declared))

    _require(len(records) >= 2, "At least two CT slices are required")
    normal = np.cross(*basis)
    normal /= np.linalg.norm(normal)
    records.sort(key=lambda item: item[1] @ normal)
    positions = np.array([item[1] for item in records])
    distances = (positions - positions[0]) @ normal
    dz = distances[-1] / (len(records) - 1)
    tolerance = min(0.01, 0.01 * dz)
    _require(dz > 0 and np.allclose(np.diff(distances), dz, atol=tolerance, rtol=0)
             and np.allclose(distances, np.arange(len(records)) * dz, atol=tolerance, rtol=0),
             "Duplicate, gapped or nonuniform CT positions")
    _require(all(d is None or abs(d - dz) <= tolerance for *_, d in records),
             "CT position spacing disagrees with declared spacing")
    drift = positions - positions[0] - distances[:, None] * normal
    _require(np.max(np.linalg.norm(drift, axis=1)) <= 0.01, "Shifted or tilted CT stack")

    # DICOM PixelSpacing is [row, column]. Transpose each frame to [column, row]
    # so the first voxel axis follows the first IOP direction cosine.
    lps = np.eye(4)
    lps[:3, :] = np.column_stack((basis[0] * step[1], basis[1] * step[0], normal * dz, positions[0]))
    affine = np.diag([-1, -1, 1, 1]) @ lps
    _, (study, series, frame), (rows, cols) = ref
    _require(4 * rows * cols * len(records) <= 2 * 1024**3, "CT volume exceeds 2 GiB")
    volume = np.empty((cols, rows, len(records)), dtype=np.float32, order="F")
    index = {"study_instance_uid": study, "series_instance_uid": series,
             "frame_of_reference_uid": frame, "slices": []}
    for k, (path, pos, sop, number, _) in enumerate(records):
        ds = _read(path, ("CT",))
        _require(ds.SOPInstanceUID == sop, "Input changed during conversion")
        volume[:, :, k] = _values(ds).T
        index["slices"].append({"index": k, "path": str(path.resolve()), "sop_instance_uid": sop,
                                "instance_number": number, "position_lps_mm": pos.tolist()})
    return volume, affine, index


def convert_ct(folder: Path, output: Path) -> None:
    """Write a new RAS-mm NIfTI and private source_map.json in a fresh directory.

    Select a single classic series. Regular omissions cannot be detected from
    positions alone without an independent expected count or spacing. Slice
    thickness is not a substitute for the centre-to-centre interval.
    """
    import nibabel as nib

    try:
        output = Path(output)
        sidecar = output.parent / "source_map.json"
        _require(output.name.endswith((".nii", ".nii.gz")), "Expected .nii or .nii.gz output")
        _require(not output.exists() and not sidecar.exists(), "Choose a fresh output location")
        data, affine, index = _stack(Path(folder))
        image = nib.Nifti1Image(data, affine)
        image.header.set_xyzt_units("mm")
        image.set_sform(affine, code=1)
        image.set_qform(affine, code=1)
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        for target in (output, sidecar):
            target.touch(mode=0o600, exist_ok=False)
        nib.save(image, output)
        sidecar.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    except ValueError:
        raise
    except Exception:
        raise ValueError("Invalid CT data, missing required metadata or unwritable output") from None


def xray_preview(path: Path) -> tuple[Image.Image, str]:
    """Return a private 8-bit preview in stored orientation, never registered.

    Uses linear rescale and min/max contrast. Does not reproduce VOI windows,
    LUT sequences, pixel padding masks, shutters, annotations, overlays, GSPS,
    vendor processing or calibrated display. Burned-in labels remain visible.
    """
    try:
        ds = _read(Path(path), ("DX", "CR"))
        _require("PresentationLUTSequence" not in ds, "Unsupported presentation LUT")
        shape = ds.get("PresentationLUTShape")
        _require(shape in (None, "IDENTITY", "INVERSE"), "Unsupported presentation shape")
        values = _values(ds).astype(np.float32, copy=False)
        lo, hi = values.min(), values.max()
        _require(hi > lo, "No contrast in radiograph")
        preview = np.rint((values - lo) * (255.0 / (hi - lo))).astype(np.uint8)
        if shape == "INVERSE" or (shape is None and ds.PhotometricInterpretation == "MONOCHROME1"):
            preview = 255 - preview
        label = [ds.Modality]
        view = ds.get("ViewPosition")
        side = ds.get("ImageLaterality") or ds.get("Laterality")
        if view in ("AP", "PA", "LAT", "LATERAL", "LL", "RL", "RLD", "LLD", "RLO", "LLO", "RAO", "LAO", "RPO", "LPO"):
            label.append(view)
        if side in ("L", "R", "B", "U"):
            label.append(side)
        result = Image.fromarray(preview)
        for key in ("PixelSpacing", "ImagerPixelSpacing", "PixelAspectRatio"):
            if key not in ds:
                continue
            row, col = map(float, ds.get(key))
            _require(row > 0 and col > 0 and .05 <= row/col <= 20, "Invalid projection aspect ratio")
            scale = max(row, col)
            if row != col:
                result = result.resize((max(1, round(ds.Columns*col/scale)), max(1, round(ds.Rows*row/scale))))
            break
        else:
            label.append("像素比例未知")
        return result, " ".join(label)
    except ValueError:
        raise
    except Exception:
        raise ValueError("Invalid radiograph pixel data or metadata") from None
