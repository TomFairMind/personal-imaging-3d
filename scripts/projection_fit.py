"""Generate bounded, offline projection fits. No registration or diagnostic use."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from anatomy import binary, folder, png
from dental_surface import dental_scene, synthetic_teeth
from knee_ratio import fit_knee, synthetic_knee, VIEWS


def projected_knee(parts, view, caption):
    """Two orthographic mesh projections in common coordinates, not X-rays."""
    keep = [p for p in parts if (view == "bilateral" or p["name"].endswith("_right"))
            and (view != "axial" or p["name"]=="patella_right")]
    def xy(vertices):
        x,y,z=vertices.T
        if view=="lateral":
            return np.column_stack([y,-z])
        if view=="axial":
            return np.column_stack([-x,-y])
        return np.column_stack([-x,-z])
    allxy=np.concatenate([xy(p[k]) for k in ("base","fit") for p in keep])
    size=(416,392)
    center=(allxy.max(0)+allxy.min(0))/2
    ratio=float(np.min(.90*np.array(size)/np.ptp(allxy,axis=0)))
    def raster(p,k):
        pts=np.rint((xy(p[k])-center)*ratio+np.array(size)/2).astype(int)
        result=Image.new("1",size)
        draw=ImageDraw.Draw(result)
        for face in pts[p["faces"]]:
            draw.polygon(list(map(tuple,face)),fill=1)
        return np.asarray(result,dtype=bool)
    silhouettes=[(raster(p,"base"),raster(p,"fit")) for p in keep]
    gray=np.full(size[::-1],19,dtype=float)
    for _,mask in silhouettes:
        gray+=mask*(60+45*np.exp(-ndi.distance_transform_edt(mask)/6))
    raw=Image.fromarray(np.uint8(np.clip(gray,0,255)))
    marked=raw.convert("RGB")
    for idx,color in enumerate(("#ffb560","#49efda")):
        for pair in silhouettes:
            edge=pair[idx] & ~ndi.binary_erosion(pair[idx],iterations=2)
            marked.paste(color,(0,0,*size),Image.fromarray(edge))
    return dict(label=caption,src=png(raw),overlay=png(marked),
                note="示意投影，非原片。灰色为拟合后网格。打开轮廓可对照橙色参考与青色拟合。")


def knee(spec,synthetic=False):
    if synthetic and spec!=synthetic_knee():
        raise ValueError("Unexpected demo input")
    parts,rows=fit_knee(spec,compact=synthetic)
    views=[projected_knee(parts,k,v) for k,v in VIEWS.items()]
    text="按同一张片内的比例调整示意骨骼。姿势、间隙和未测方向沿用假设。"
    if any(max(r["target"]/r["after"],r["after"]/r["target"])>1.03 for r in rows):
        text+=" 部分比例仍有偏差，请展开下表逐项核对。"
    return dict(kind="knee",title="膝部投影与骨形",parts=parts,views=views,
                rows=rows,note=text),dict(ratios=rows,units="relative",validated_anatomy=False)


def teeth(spec,image=None,synthetic=False):
    parts,stats,src,overlay=dental_scene(spec,image,synthetic=synthetic)
    note="每个色块只对应本片的一段可见轮廓。切面封口是人为边界，厚度和前后位置均未知。"
    view=dict(label="虚构剪影" if synthetic else "本机原图对照",src=png(src),overlay=png(overlay),
              note="彩线来自三维表面回投，只用于核对手描边界。重叠处的分界是假设。")
    return dict(kind="teeth",title="牙片局部外形",parts=parts,views=[view],rows=[],note=note),dict(
        contours=stats,units="image-local",validated_anatomy=False,
        note="Overlap compares the fitted mesh to its own input trace, not to independent anatomy.")


def export(out,scene,record,synthetic=False):
    """Use fixed fields, never serialize input paths or unvalidated metadata."""
    serial=[]
    keys=("thin","thick") if scene["kind"]=="teeth" else ("base","fit")
    for p in scene["parts"]:
        a,b,f=p[keys[0]],p[keys[1]],p["faces"]
        if not (a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                and f.min()>=0 and f.max()<len(a)):
            raise ValueError("Invalid geometry")
        serial.append(dict(name=p["name"],label=p["label"],color=p["color"],method=p["method"],
                           faces=binary(f,"<u4"),**{keys[0]:binary(a,"<f4"),keys[1]:binary(b,"<f4")}))
    badge="全合成演示" if synthetic else "本机私有 · 外形推测"
    payload=json.dumps(dict(scene,parts=serial,badge=badge),ensure_ascii=True,allow_nan=False,
                       separators=(",",":")).replace("<",r"\u003c")
    page=Path(__file__).with_name("fit_view.html").read_text(encoding="utf8")
    if page.count("__FIT_JSON__")!=1:
        raise ValueError("Invalid template")
    (out/"view.html").write_text(page.replace("__FIT_JSON__",payload),encoding="utf8")
    (out/"fit.json").write_text(json.dumps(dict(record,synthetic=synthetic),ensure_ascii=False,
                                         allow_nan=False,indent=2)+"\n",encoding="utf8")


def demo(dest):
    for mode,make,run in (("knee",synthetic_knee,knee),("teeth",synthetic_teeth,teeth)):
        sub=folder(dest/mode)
        spec=make()
        scene,record=run(spec,synthetic=True)
        export(sub,scene,record,synthetic=True)
        (sub/"example.json").write_text(json.dumps(spec,indent=2)+"\n",encoding="utf8")
        if mode=="teeth":
            import base64
            (sub/"silhouette.png").write_bytes(base64.b64decode(scene["views"][0]["src"].split(",")[1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="mode",required=True)
    for name in ("demo","knee","teeth"):
        cmd=subs.add_parser(name)
        cmd.add_argument("--out",type=Path,required=True,help="New local directory outside this skill")
        if name!="demo":
            cmd.add_argument("--spec",type=Path,required=True)
        if name=="teeth":
            cmd.add_argument("--image",type=Path,required=True)
    args=parser.parse_args()
    if args.mode=="demo":
        demo(folder(args.out))
        print("Open knee/view.html or teeth/view.html. Both are synthetic.")
        return
    if args.spec.stat().st_size>512*1024:
        parser.error("Use a small JSON measurement file.")
    spec=json.loads(args.spec.read_text(encoding="utf8"))
    scene,record=knee(spec) if args.mode=="knee" else teeth(spec,args.image)
    export(folder(args.out),scene,record)
    print("Private export complete. Keep all inputs, outputs and previews local.")


if __name__=="__main__":
    main()
