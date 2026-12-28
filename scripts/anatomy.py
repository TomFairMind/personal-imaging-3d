"""Private local anatomy exports. All inputs and outputs must stay outside this tool."""
import argparse
import base64
import io
import json
import hashlib
from pathlib import Path
import re

import fast_simplification
import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from dicom_input import convert_ct, xray_preview
from holdout import compare, fit_hull, project

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"骨骼":"#eadbbe", "内脏":"#cd8279", "肌肉":"#b54e4e", "血管":"#ed595a", "其他":"#96b8d6"}
NAMES = {
    "heart":"心脏", "liver":"肝", "spleen":"脾", "gallbladder":"胆囊", "stomach":"胃",
    "pancreas":"胰", "aorta":"主动脉", "kidney":"肾", "adrenal_gland":"肾上腺",
    "lung":"肺","lung_upper_lobe":"肺上叶","lung_lower_lobe":"肺下叶","lung_middle_lobe":"肺中叶",
    "trachea":"气管","esophagus":"食管","thyroid_gland":"甲状腺","small_bowel":"小肠",
    "colon":"结肠","duodenum":"十二指肠","urinary_bladder":"膀胱","prostate":"前列腺",
    "inferior_vena_cava":"下腔静脉","superior_vena_cava":"上腔静脉","pulmonary_vein":"肺静脉",
    "scapula":"肩胛骨","humerus":"肱骨","clavicula":"锁骨","sternum":"胸骨","rib":"肋骨",
    "sacrum":"骶骨","hip":"髋骨","femur":"股骨","skull":"颅骨","spinal_cord":"脊髓",
    "vertebrae":"椎骨","costal_cartilages":"肋软骨","brain":"脑",
    "muscle":"肌肉","autochthon":"背部固有肌","iliopsoas":"髂腰肌",
    "gluteus_maximus":"臀大肌","gluteus_medius":"臀中肌","gluteus_minimus":"臀小肌",
    "brachiocephalic_trunk":"头臂干","subclavian_artery":"锁骨下动脉",
    "common_carotid_artery":"颈总动脉","brachiocephalic_vein":"头臂静脉",
    "atrial_appendage":"心耳","portal_vein_and_splenic_vein":"门静脉与脾静脉",
    "iliac_artery":"髂动脉","iliac_vena":"髂静脉",
    "dense_voxels":"高密度体素（含非骨结构）","visual_hull":"双投影外包络（模拟）"
}
WINDOWS = {"soft":(50,380), "lung":(-550,1500), "bone":(400,1800)}


def folder(p):
    p = p.expanduser().resolve()
    if p.is_relative_to(ROOT):
        raise ValueError("Choose a private output directory outside the skill.")
    p.mkdir(mode=0o700, parents=True, exist_ok=False)
    return p


def grid(p):
    im = nib.load(p)
    if len(im.shape) != 3 or min(im.shape) < 2 or np.prod(im.shape, dtype=float)>320_000_000:
        raise ValueError("Expected a bounded 3-D volume.")
    if im.header.get_xyzt_units()[0] != "mm" or not any(im.header[k] > 0 for k in ("sform_code","qform_code")):
        raise ValueError("Need explicit millimetre coordinates.")
    a = im.affine
    if not np.isfinite(a).all() or abs(np.linalg.det(a[:3,:3])) < 1e-8:
        raise ValueError("Invalid physical coordinates.")
    axes = a[:3,:3] / nib.affines.voxel_sizes(a)
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4):
        raise ValueError("Sheared grid needs separate review.")
    q,qc=im.get_qform(coded=True)
    if qc and im.header["sform_code"] and not np.allclose(q,a,atol=.02,rtol=0):
        raise ValueError("Conflicting qform and sform.")
    return im


def read_ct(p):
    im = grid(p)
    ct = im.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(ct).all():
        raise ValueError("Nonfinite CT")
    return ct, im.affine


def read_mask(file,ct,affine):
    im=grid(file)
    if im.shape!=ct.shape or not np.allclose(im.affine,affine,rtol=0,atol=1e-3):
        raise ValueError("Mask grid mismatch. Do not silently resample.")
    m=np.asanyarray(im.dataobj)
    if not np.all((m==0)|(m==1)):
        raise ValueError("Expected a binary mask per structure.")
    return m.astype(bool)


def check_origin(origin,ct_path):
    info = json.loads(origin.read_text())
    with ct_path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest()!=info["ct_sha256"]:
            raise ValueError("Masks belong to a different input volume.")
    return sorted(n+".nii.gz" for n in info["emitted"])


def describe(name):
    base = re.sub(r"_(left|right)(?=_|$)", "", name)
    base = re.sub(r"_(?:[CTLS]?\d+)$", "", base)
    side = "左" if "_left" in name else "右" if "_right" in name else ""
    label = side+NAMES[base]+name.replace("_left","").replace("_right","")[len(base):].replace("_"," ") if base in NAMES else name
    group = "其他"
    if base in "rib scapula humerus clavicula sternum vertebrae sacrum hip femur skull costal_cartilages".split():
        group = "骨骼"
    elif re.search('aorta|artery|vein|vena|brachiocephalic_trunk',name):
        group = "血管"
    elif re.search('muscle|iliopsoas|gluteus|autochthon',name):
        group = "肌肉"
    elif base in NAMES and base not in ("dense_voxels","visual_hull","spinal_cord"):
        group = "内脏"
    color = {"liver":"#bc6150","heart":"#ec605b","spleen":"#ac7ec0","kidney":"#d79060"}.get(base,COLORS[group])
    if base.startswith("lung"):
        color = "#81bcd0" if side=="左" else "#79a9dc"
    return label, group, color


def binary(a, kind):
    return base64.b64encode(np.ascontiguousarray(a,dtype=kind).tobytes()).decode("ascii")


def mesh(mask, affine, name, method, cap):
    bounds = ndi.find_objects(mask, max_label=1)[0]
    if bounds is None:
        return None
    lo=np.array([s.start for s in bounds])
    hi=np.array([s.stop for s in bounds])
    roi=mask[bounds]
    edge=bool((lo==0).any() or (hi==mask.shape).any())
    z=int(lo[2]+roi.sum(axis=(0,1)).argmax())
    v,f,_,_=marching_cubes(np.pad(roi,1), level=.5, allow_degenerate=False)
    v=nib.affines.apply_affine(affine,v+lo-1)
    # skimage's default winding is toward high values, invert for an exterior surface.
    if np.linalg.det(affine[:3,:3])>0:
        f=f[:,::-1]
    if len(f)>cap:
        v,f=fast_simplification.simplify(np.ascontiguousarray(v,dtype='f8'),
                                        np.ascontiguousarray(f,dtype='i4'), target_count=cap)
    if not len(f) or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
        raise ValueError("Unusable preview geometry")
    label,group,color=describe(name)
    return dict(name=name,label=label,group=group,color=color,vertices=binary(v,"<f4"),
                faces=binary(f,"<u4"),method=method,edge=edge,slice=z+1),bounds


def png(im):
    f=io.BytesIO()
    im.save(f,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(f.getvalue()).decode("ascii")


def sheet(ct, affine, z, window, mask=None):
    # Preserve native column and row order. No fake cardinal labels for oblique axes.
    center,width=WINDOWS[window]
    v=ct[:,:,z].T
    gray=np.clip((v-center)/width+.5,0,1)
    rgb=np.repeat((gray*255).astype("u1")[:,:,None],3,axis=2)
    if mask is not None:
        plane=mask[:,:,z].T
        rgb[plane & ~ndi.binary_erosion(plane)]=[255,207,0]
    a,b,_=nib.affines.voxel_sizes(affine)
    ratio=v.shape[1]*a/(v.shape[0]*b)
    if not 0.05<=ratio<=20:
        raise ValueError("Unsupported aspect ratio")
    size=(round(640*min(1,ratio)),round(640*min(1,1/ratio)))
    im=Image.fromarray(rgb).resize(size)
    dst=Image.new("RGB",(max(384,size[0]+36),size[1]+62))
    left=(dst.width-size[0])//2
    dst.paste(im,(left,42))
    draw=ImageDraw.Draw(dst)
    # Approximate cardinal labels only on axis-aligned slices.
    direction = affine[:3,:3] / nib.affines.voxel_sizes(affine)
    cardinal = np.allclose(direction, np.rint(direction), atol=1e-4)
    grid_label = "native grid" if cardinal else "oblique - check DICOM axes"
    draw.text((4,4),f"k={z+1} / {ct.shape[2]}   {window}  C{center} W{width}   {grid_label}",fill="white")
    if cardinal:
        x,y,_ = nib.aff2axcodes(affine)
        reverse=dict(zip("LRAPSI","RLPAIS"))
        for u,t,letter in [(left-10,42+size[1]//2,reverse[x]),(left+size[0]+9,42+size[1]//2,x),
                           (dst.width//2,31,reverse[y]),(dst.width//2,dst.height-10,y)]:
            draw.text((u,t),letter,fill="#88dfed",anchor="mm")
    return dst


def projection(files):
    imgs=[]
    for i,f in enumerate(files,1):
        im,label=xray_preview(f)
        imgs.append(dict(label=f"X 光 {i} · {label} · 未配准",src=png(im)))
    return imgs


def save_glb(out, parts):
    import trimesh
    scene = trimesh.Scene()
    for p in parts:
        v = np.frombuffer(base64.b64decode(p["vertices"]), "<f4").reshape(-1, 3)
        f = np.frombuffer(base64.b64decode(p["faces"]), "<u4").reshape(-1, 3)
        # Right-handed RAS millimetres to glTF metres (+Y up, +Z posterior).
        xyz = v[:, [0, 2, 1]] * [.001, .001, -.001]
        t = trimesh.Trimesh(vertices=xyz, faces=f, process=False)
        t.visual.vertex_colors = [int(p["color"][i:i+2],16) for i in (1,3,5)]+[255]
        label = "preview_" + p["name"]
        scene.add_geometry(t, node_name=label, geom_name=label)
    (out/"preview.glb").write_bytes(scene.export(file_type="glb"))


def emit(out,parts,xrays,sheets,rows):
    if not parts:
        raise ValueError("No nonempty structures. Check masks and coverage.")
    scene=json.dumps(dict(parts=parts,xrays=xrays,sheets=sheets),ensure_ascii=True,
                     separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    template=Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    if parts[0]["name"]=="visual_hull":
        template=(template.replace("CT / 3D","模拟 / 无比例尺").replace("CT 结构浏览","投影模拟")
                  .replace("CT 切片对照图","输入轮廓").replace("未与 CT 配准","未配准")
                  .replace("结构浏览","投影外包络").replace("核对切片","核对轮廓"))
    else:
        save_glb(out, parts)
    if template.count("__SCENE_JSON__")!=1:
        raise ValueError("Viewer template is missing or invalid.")
    (out/"view.html").write_text(template.replace("__SCENE_JSON__",scene),encoding="utf8")
    (out/"index.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")


def build(args):
    ct,affine=read_ct(args.ct)
    if not args.masks and args.dense is None:
        raise ValueError("Supply --masks or explicitly choose --dense HU.")
    out=folder(args.out)
    parts,rows,sheets=[],[],[]
    files=sorted(args.masks.iterdir()) if args.masks else []
    files=[f for f in files if f.name.endswith(('.nii','.nii.gz'))]
    if args.masks and not files:
        raise ValueError("No NIfTI masks")
    if len(files)>180:
        raise ValueError("Use a subset of at most 180 masks")
    origin = args.masks / "preview.json" if args.masks else None
    local_model = origin and origin.is_file()
    if local_model:
        if sorted(f.name for f in files)!=check_origin(origin,args.ct):
            raise ValueError("Unexpected files in the preview mask set.")
    for file in files+([None] if args.dense is not None else []):
        if file:
            name=file.name.removesuffix('.gz').removesuffix('.nii')
            if not re.fullmatch('[a-zA-Z][a-zA-Z0-9_]{0,79}',name) or name in ('dense_voxels','visual_hull') or any(row['name']==name for row in rows):
                raise ValueError("Use unique anatomical class names only.")
            mask=read_mask(file,ct,affine)
            method="CT 粗分割 · 3 mm 实验模型 · 待核对" if local_model else "CT 外部分割 · 待核对"
        else:
            name="dense_voxels"
            mask=ct>=args.dense
            method=f"CT 阈值 ≥ {args.dense} HU · 非骨骼分割"
        result=mesh(mask,affine,name,method,args.faces)
        if result is None:
            rows.append(dict(name=name,status="empty mask; review coverage"))
            continue
        part,bounds=result
        parts.append(part)
        k=part["slice"]
        window="lung" if name.startswith("lung") or name=="trachea" else "bone" if part["group"]=="骨骼" or not file else "soft"
        sheets.append(dict(label=f'{part["label"]} · k={k} · {window} · 单层抽样',
                           src=png(sheet(ct,affine,k-1,window)),overlay=png(sheet(ct,affine,k-1,window,mask))))
        rows.append(dict(name=name,method=method,k_first=bounds[2].start+1,k_last=bounds[2].stop,
                         sample_k=k,touches_scan_boundary=part["edge"],window=window,
                         voxels=int(mask.sum()),review="not reviewed"))
    emit(out,parts,projection(args.xray),sheets,rows)


def binary_mask(path):
    with Image.open(path) as im:
        if im.mode not in ("1","L") or getattr(im, "n_frames", 1) != 1 or im.getexif().get(274,1) != 1:
            raise ValueError("Expected one single-channel silhouette without EXIF rotation.")
        m=np.asarray(im.convert("L"))
    if set(np.unique(m))!={0,255}:
        raise ValueError("Supply binary outlines, never raw radiographs.")
    return m==255


def hull(args):
    if not args.rectified:
        raise ValueError("Requires --rectified after checking view axes, pitch and alignment.")
    front,side=binary_mask(args.front),binary_mask(args.side)
    masks=(front,side)
    vol=fit_hull(front,side)
    check=None
    if getattr(args,"holdout_top",None) is not None:
        # Load only after fitting. Score the voxel envelope, before mesh simplification.
        for view in ("front","side"):
            if Path(args.holdout_top).samefile(getattr(args,view)):
                raise ValueError(f"--holdout-top reuses --{view}. Supply a separate top view or omit --holdout-top.")
        top=binary_mask(args.holdout_top)
        check={v:compare(project(vol,v),m) for v,m in zip(("front","side","top"),(*masks,top))}
    part,_=mesh(vol,np.eye(4),"visual_hull","模拟 · 双投影外包络 · 无物理尺度",args.faces)
    part.update(slice=None, edge=False)
    out=folder(args.out)
    sheet_list=[dict(label=t,src=png(Image.fromarray(m))) for t,m in zip(("正面轮廓","侧面轮廓"),masks)]
    emit(out,[part],projection(args.xray),sheet_list,[dict(name="visual_hull",units="arbitrary",simulated=True)])
    if check is not None:
        report=dict(fitted_views=["front","side"],held_out="top",geometry="voxel_hull",scores=check)
        (out/"holdout.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


def slices(args):
    ct, affine = read_ct(args.ct)
    start, end = args.range
    if not 1 <= start <= end <= ct.shape[2] or end-start >= 100:
        raise ValueError("Use a valid 1-based interval of at most 100 slices.")
    mask = None
    if args.mask:
        origin = args.mask.parent/"preview.json"
        if origin.is_file() and args.mask.name not in check_origin(origin,args.ct):
            raise ValueError("Unknown preview mask")
        mask = read_mask(args.mask,ct,affine)
    dest = folder(args.out)
    for k in range(start, end+1):
        name = f"{args.window}-{k:04d}.png"
        sheet(ct,affine,k-1,args.window).save(dest/name)
        if mask is not None:
            sheet(ct,affine,k-1,args.window,mask).save(dest/("overlay-"+name))
    # Only integer indices and enum strings enter this static page.
    page = Path(__file__).with_name("slices.html").read_text(encoding="utf8")
    page = page.replace("__PARAMS__", json.dumps([start,end,ct.shape[2],args.window,mask is not None]))
    (dest/"review.html").write_text(page,encoding="utf8")


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="cmd",required=True)
    for name in ("convert","build","slices","hull"):
        q=subs.add_parser(name)
        q.add_argument("--out",required=True,type=Path,help="New private folder")
        if name=="convert":
            q.add_argument("--dicom",type=Path,required=True)
        if name in ("build","slices"):
            q.add_argument("--ct",required=True,type=Path)
        if name in ("build","hull"):
            q.add_argument("--faces",type=int,default=35000)
            q.add_argument("--xray",action="append",default=[],type=Path)
        if name=="build":
            q.add_argument("--masks",type=Path)
            q.add_argument("--dense",type=int)
        if name=="hull":
            q.add_argument("--front",required=True,type=Path)
            q.add_argument("--side",required=True,type=Path)
            q.add_argument("--rectified",action="store_true")
            q.add_argument("--holdout-top",type=Path,help="Check a separate aligned top mask after fitting")
        if name=="slices":
            q.add_argument("--mask",type=Path,help="Optional matching binary structure mask")
            q.add_argument("--window",choices=WINDOWS,required=True)
            q.add_argument("--range",type=int,nargs=2,metavar=("FIRST","LAST"),required=True)
    a=p.parse_args()
    if not 500<=getattr(a,'faces',500)<=250000 or len(getattr(a,'xray',[]))>8:
        p.error("Use 500–250000 faces per layer and at most 8 radiographs")
    if a.cmd=="convert":
        convert_ct(a.dicom,folder(a.out)/"ct.nii.gz")
    elif a.cmd=="build":
        build(a)
    elif a.cmd=="hull":
        hull(a)
    else:
        slices(a)
    print("Local export complete. Keep all derived files private.")


if __name__=="__main__":
    cli()
