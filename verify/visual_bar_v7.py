"""Rig v7 visual quality bar V1-V7, pure metrics."""
import numpy as np
from verify.verify_visual_craft import scene_occupancy, surface_std, halo_excess, thumbnail_metrics, _as_luma, _keep_mask

def anchor_contrast(frame, center, r):
    l=_as_luma(frame).astype(float)/255; h,w=l.shape; yy,xx=np.mgrid[0:h,0:w]; d=np.sqrt((xx-center[0])**2+(yy-center[1])**2)
    disc=d<=r; ann=(d>=1.5*r)&(d<=2.5*r)
    return float(abs(l[disc].mean()-np.median(l[ann]))) if disc.sum()>16 and ann.sum()>16 else 0.0

def check_v7(frames, anchors=(), exclude_boxes=(), banding=None, wcag=None):
    errors=[]; metrics={}
    occ=[scene_occupancy(f,exclude_boxes) for f in frames]; metrics['occupancy']=occ
    if any(not 0.045<=o<=0.58 for o in occ): errors.append('V1 occupancy outside 4.5..58%')
    th=thumbnail_metrics(frames[0],exclude_boxes); metrics['thumbnail']=th
    if th['contrast_p98_p50']<0.22: errors.append('V2 thumbnail contrast <0.22')
    for a in anchors:
        c=a.get('center'); r=a.get('r_px',0)
        if c and r>=20:
            s=surface_std(frames[len(frames)//2],c,r); h=halo_excess(frames[len(frames)//2],c,r); ac=anchor_contrast(frames[len(frames)//2],c,r)
            metrics.setdefault('anchors',[]).append({'name':a.get('name'),'surface_std':s,'halo_excess':h,'contrast':ac})
            if r>=28 and s<0.055: errors.append(f"V3 surface_std {a.get('name')}")
            if a.get('emissive') and not 0.035<=h<=0.22: errors.append(f"V4 halo {a.get('name')}")
            if ac<0.12: errors.append(f"V6 anchor contrast {a.get('name')}")
    l=_as_luma(frames[len(frames)//2]); keep=_keep_mask(l.shape,exclude_boxes); vals=l[keep]
    metrics['p995']=float(np.percentile(vals,99.5)/255); metrics['white_frac']=float((vals>=250).mean())
    if metrics['p995']<0.62: errors.append('V5 p995 <0.62')
    if metrics['white_frac']>0.06: errors.append('V5 white_frac >0.06')
    if banding is not None and banding>0.02: errors.append('V7 banding >0.02')
    if wcag is not None and wcag<4.5: errors.append('V7 WCAG <4.5')
    jumps=[abs(occ[i]-occ[i-1]) for i in range(1,len(occ))]; metrics['occupancy_jumps']=jumps
    if jumps and max(jumps)>0.08: errors.append('V7 occupancy jump >0.08')
    return {'passed':not errors,'errors':errors,'metrics':metrics}
