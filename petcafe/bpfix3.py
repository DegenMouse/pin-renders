import cv2,numpy as np
X0,Y0=430,300
full=cv2.imread('dl/bp-ai.png').astype(np.float32)
crop=full[Y0:Y0+550,X0:X0+450].copy()
old=np.pad(cv2.imread('dl/bp-cut.png',cv2.IMREAD_UNCHANGED)[...,3].astype(np.float32)/255,((90,0),(0,0)))
tm=np.load('bp_tm.npy');newpin=cv2.imread('bp_newpin.png').astype(np.float32)
oldd=cv2.dilate((old>0.3).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
newb=(tm>0.5).astype(np.uint8)
region=(oldd>0)&(newb==0)
h,w=old.shape
bg=crop.copy()
ys,xs=np.nonzero(region)
cxp=np.nonzero(newb.any(0))[0].mean()
bad=cv2.dilate(oldd,np.ones((9,9),np.uint8))
for y,x in zip(ys,xs):
  # copy fabric from outward horizontal direction (nearest clean pixel + jitter-free fixed offset)
  dirx=-1 if x<cxp else 1
  for d in range(20,140,4):
    sx=x+dirx*d
    if 0<=sx<w and not bad[y,sx]:
      bg[y,x]=crop[y,sx];break
  else:
    for d in range(20,160,4):
      sy=y+d
      if sy<h and not bad[sy,x]: bg[y,x]=crop[sy,x];break
# smooth seam a bit
rm=cv2.GaussianBlur(region.astype(np.float32),(0,0),1.2)[...,None]
bg=crop*(1-rm)+bg*rm
# new shadow
sh=cv2.GaussianBlur(np.roll(np.roll(tm,7,0),6,1),(0,0),6)
sh2=cv2.GaussianBlur(tm,(0,0),2)
bg=bg*(1-(0.30*sh+0.25*sh2)[...,None]*(1-tm[...,None]))
a=cv2.GaussianBlur(tm,(0,0),0.7)[...,None]
out=bg*(1-a)+newpin*a
res=full.copy();res[Y0:Y0+550,X0:X0+450]=out
cv2.imwrite('bp_final.png',np.clip(res,0,255).astype(np.uint8))
cv2.imwrite('bpf_crop.png',np.clip(out,0,255).astype(np.uint8))
