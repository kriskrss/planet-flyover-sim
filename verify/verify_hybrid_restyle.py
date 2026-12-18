"""Neptune Guard and envelope checks for hybrid restyle frames."""
import numpy as np
from verify.visual_bar_v7 import anchor_contrast
from verify.verify_visual_craft import _as_luma
def check(base,restyled,anchors=()):
    errors=[];metrics={}
    if _as_luma(base).shape!=_as_luma(restyled).shape:errors.append('frame shape mismatch')
    a=_as_luma(base).astype(float);b=_as_luma(restyled).astype(float)
    corr=float(np.corrcoef(a.ravel(),b.ravel())[0,1]) if a.std() and b.std() else 0;metrics['correlation']=corr
    if corr<0.65:errors.append('envelope correlation <0.65')
    for anchor in anchors:
        c=anchor_contrast(restyled,anchor['center'],anchor['r_px']);metrics[anchor['name']]=c
        if c<0.12:errors.append(f"Neptune Guard {anchor['name']} contrast {c:.3f}")
    metrics['lobe_occupancy']=float((_as_luma(restyled)>10).mean())
    if metrics['lobe_occupancy']<0.10:errors.append('lobe occupancy <0.10')
    return {'passed':not errors,'errors':errors,'metrics':metrics}
