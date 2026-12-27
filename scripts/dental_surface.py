"""Screen-space tooth surface hypotheses from user-drawn visible contours.

Local pixels only. No tooth numbering, real scale, left/right assignment, root
completion, inferred disease, or connection between different image planes.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
import fast_simplification


def synthetic_teeth():
    """Generate imaginary lobed silhouettes. No external measurements or images."""
    contours = []
    for row in range(2):
        for i, (cx,w) in enumerate([(90,96),(209,112),(339,124)]):
            t = np.linspace(-1,1,31)
            gap = 20 + i*4
            ridge = 185 - gap + 10*np.cos(2*np.pi*(t+.13*i)) - 12*t**4
            x = cx + w/2*t
            line = np.column_stack([x,ridge])
            path = np.vstack((line, [cx+w*.52,108], [cx+w*.38,69], [cx+w*.33,21],
                              [cx-w*.30,21], [cx-w*.42,77], [cx-w*.51,106]))
            if row:
                path[:,1] = 370-path[:,1]
                path[:,0] += 10
            contours.append(dict(points=path.round(2).tolist(),cut="bottom" if row else "top"))
    return dict(size=[456,370],contours=contours)


def check_spec(spec):
    if not isinstance(spec,dict) or set(spec)!={"size","contours"}:
        raise ValueError("Expected size and contours only")
    size=spec["size"]
    if not isinstance(size,list) or len(size)!=2 or any(type(n)!=int or not 64<=n<=5000 for n in size):
        raise ValueError("Use the stored image width and height in pixels")
    if not isinstance(spec["contours"],list) or not 1<=len(spec["contours"])<=20:
        raise ValueError("Supply 1–20 contours from a single projection")
    for c in spec["contours"]:
        if set(c)!={"points","cut"} or c["cut"] not in ("top","bottom","both","none"):
            raise ValueError("Declare truncation at top / bottom / both / none")
        p=np.asarray(c["points"],float)
        if (p.ndim!=2 or p.shape[1]!=2 or not 5<=len(p)<=400 or
                not np.isfinite(p).all() or (p<0).any() or (p>=size).any() or
                min(np.ptp(p,axis=0))<12 or np.max(np.ptp(p,axis=0))/np.min(np.ptp(p,axis=0))>12):
            raise ValueError("Check contour size, order and bounds")
        q=np.roll(p,-1,axis=0)
        if (np.linalg.norm(p-q,axis=1)<.01).any():
            raise ValueError("Do not repeat points or the closing vertex")
        # A simple polygon with no crossing segments.
        def cross(a,b):
            return a[...,0]*b[...,1]-a[...,1]*b[...,0]
        i,j=np.triu_indices(len(p),2)
        good=(j-i!=len(p)-1)
        i,j=i[good],j[good]
        a,b,r,s=p[i],p[j],q[i]-p[i],q[j]-p[j]
        share=(np.maximum(np.minimum(a,a+r),np.minimum(b,b+s))<=
               np.minimum(np.maximum(a,a+r),np.maximum(b,b+s))).all(axis=1)
        if (share & (cross(r,b-a)*cross(r,b+s-a)<=0) & (cross(s,a-b)*cross(s,a+r-b)<=0)).any():
            raise ValueError("Crossing contour. Trace one perimeter in order.")


def polygon(points,size,scale=1):
    im=Image.new("1",tuple(int(s)*scale for s in size))
    ImageDraw.Draw(im).polygon([tuple(np.rint(np.asarray(p)*scale).astype(int)) for p in points],fill=1)
    return np.array(im,dtype=bool)


def surface(points,cut,cap):
    """Close an elliptical thickness field on a soft silhouette, in local axes."""
    lo=points.min(axis=0)
    span=np.ptp(points,axis=0)
    step=max(span)/134
    xy=(points-lo)/step+5
    size=np.ceil(span/step).astype(int)+11
    # Two rounds of corner cutting for short, hand-picked landmarks.
    for _ in range(2):
        nxt=np.roll(xy,-1,axis=0)
        xy=np.stack((.81*xy+.19*nxt,.19*xy+.81*nxt),axis=1).reshape(-1,2)
    m=polygon(xy,size)
    yy,xx=np.where(m)
    if len(yy)<125 or ndi.label(m)[1]!=1:
        raise ValueError("Degenerate contour")
    extended=m.copy()
    # Carry the profile to the cut plane. The cap is artificial and has no anatomy.
    if cut in ("top","both"):
        extended[:yy.min()]=m[yy.min()]
    if cut in ("bottom","both"):
        extended[yy.max()+1:]=m[yy.max()]
    d=ndi.distance_transform_edt(extended)-ndi.distance_transform_edt(~extended)
    d=ndi.gaussian_filter(d,1.1)
    radius=max(3.,float(np.percentile(d[m],99)))
    a=np.minimum(d/radius,1)
    # Positive interior, smoothly varying depth. Keep both hypotheses on
    # exactly the same screen-plane footprint, never estimate absolute depth.
    thick=ndi.gaussian_filter(2*a-a*a,.8)
    yy1,xx1=np.indices(m.shape)
    offset=.045*np.sin((xx1-5)*np.pi/max(span[0]/step,1))*np.cos(.035*yy1)
    y=np.linspace(-1.15,1.15,49,dtype="f4")
    field=thick[:,:,None]-(y[None,None,:]-offset[:,:,None])**2
    field[:yy.min()]=-2
    field[yy.max()+1:]=-2
    v,f,_,_=marching_cubes(field,level=0,allow_degenerate=False)
    v=np.column_stack((v[:,1]*step+lo[0]-5*step,
                       ((v[:,2]-24)*(2.3/48))*radius*step,
                       v[:,0]*step+lo[1]-5*step))
    if len(f)>cap:
        v,f=fast_simplification.simplify(np.ascontiguousarray(v,dtype='f8'),
                                          np.ascontiguousarray(f,dtype='i4'),target_count=cap)
    if len(f)<4 or not np.isfinite(v).all():
        raise ValueError("Invalid surface")
    return v,f


def projection_check(points,v,f):
    """Orthographic reprojection of actual triangles vs the original polygon."""
    lo=np.minimum(points.min(0),v[:,[0,2]].min(0))-2
    hi=np.maximum(points.max(0),v[:,[0,2]].max(0))+2
    k=400/max(hi-lo)
    size=np.ceil((hi-lo)*k+3).astype(int)
    src=polygon((points-lo)*k,size)
    target=Image.new("1",tuple(size))
    draw=ImageDraw.Draw(target)
    for tri in np.rint((v[:,[0,2]]-lo)*k).astype(int)[f]:
        draw.polygon(list(map(tuple,tri)),fill=1)
    fit=np.asarray(target,dtype=bool)
    return float((src & fit).sum()/(src | fit).sum())


def dental_scene(spec,image_path=None,*,synthetic=False):
    check_spec(spec)
    w,h=spec["size"]
    if synthetic:
        if image_path is not None or spec!=synthetic_teeth():
            raise ValueError("The demonstration accepts only generated contours")
        canvas=np.full((h,w),20.,dtype=float)
    else:
        if not image_path:
            raise ValueError("Need one matched local image")
        with Image.open(Path(image_path)) as src:
            if (src.format not in ("JPEG","PNG") or src.size!=(w,h)
                    or src.getexif().get(274,1)!=1 or getattr(src,"n_frames",1)!=1):
                raise ValueError("Check format, stored pixel dimensions and EXIF orientation")
            original=src.convert("RGB")
    parts,stats,outlines=[],[],[]
    for i,c in enumerate(spec["contours"],1):
        p=np.array(c["points"],dtype=float)
        cut=c["cut"]
        v,f=surface(p,cut,1100 if synthetic else 5400)
        score=projection_check(p,v,f)
        if score<.90:
            raise ValueError(f"Recheck perimeter {i} before export. Low overlap with its own trace.")
        if synthetic:
            inside=polygon(p,(w,h))
            canvas+=inside*(70+60*np.exp(-ndi.distance_transform_edt(inside)/8))
        outlines.append(v[:,[0,2]][f])
        v[:,0]-=w/2
        v[:,2]=h/2-v[:,2]
        # Consistent outward normals after converting the image Y axis.
        a,b,d=v[f].transpose(1,0,2)
        if (a*np.cross(b,d)).sum()<0:
            f=f[:,::-1].copy()
        tag={"top":"上端截断","bottom":"下端截断","both":"两端截断","none":"局部可见轮廓"}[cut]
        label=f"片内 {i:02d}"
        parts.append(dict(name=f"segment_{i:02d}",label=label,color=("#f5dfb6","#eed3a7","#ffebce")[(i-1)%3],
                          thin=v*[1,.54,1],thick=v*[1,1.06,1],faces=f,
                          method=f"{tag} · 厚度假设 · 序号不代表牙位"))
        stats.append(dict(index=i,cut=cut,trace_vs_mesh_iou=round(score,4)))
    if synthetic:
        original=Image.fromarray(np.clip(ndi.gaussian_filter(canvas,1.25),0,255).astype("u1")).convert("RGB")
    # Show only edges of a rasterized mesh, no assumed lesions or anatomy.
    overlay=original.copy()
    for i,triangles in enumerate(outlines):
        raster=Image.new("1",(w,h))
        draw=ImageDraw.Draw(raster)
        for tri in np.rint(triangles).astype(int):
            draw.polygon(list(map(tuple,tri)),fill=1)
        m=np.asarray(raster,dtype=bool)
        edge=m & ~ndi.binary_erosion(m,iterations=max(2,round(w/340)))
        overlay.paste(("#53f6d8","#ffce72")[i%2],(0,0,w,h),Image.fromarray(edge))
    return parts,stats,original,overlay
