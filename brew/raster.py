import re,sys,cv2,numpy as np
svg=open(sys.argv[1]).read();PX=float(sys.argv[2]);out=sys.argv[3]
paths=re.findall(r'<path([^>]*)>',svg)
N=int(38*PX)+1
layers=[]
for p in paths:
  d=re.search(r' d="([^"]*)"',p).group(1);fill=re.search(r'fill="([^"]*)"',p).group(1)
  polys=[]
  for sub in re.findall(r'M[^MZ]*',d):
    nums=np.array(re.findall(r'-?[\d.]+',sub),float).reshape(-1,2)
    polys.append(np.round(nums*PX*16).astype(np.int32))
  m=np.zeros((N,N),np.uint8)
  # evenodd via XOR of each ring
  for pl in polys:
    t=np.zeros_like(m);cv2.fillPoly(t,[pl],255,lineType=cv2.LINE_AA,shift=4);m=np.where(t>127,255-m,m) if 'evenodd' in p else np.maximum(m,t)
  layers.append((fill,m))
for i,(f,m) in enumerate(layers):
  rgba=np.zeros((N,N,4),np.uint8);c=tuple(int(f[k:k+2],16) for k in (5,3,1));rgba[...,:3]=c;rgba[...,3]=m
  cv2.imwrite(f'{out}/L{i}.png',rgba);print(i,f,(m>127).sum())
flat=np.full((N,N,3),255,np.float32)
for f,m in layers:
  c=np.array([int(f[k:k+2],16) for k in (5,3,1)],np.float32);a=m[...,None]/255.;flat=flat*(1-a)+c*a
cv2.imwrite(f'{out}/flat.png',flat.astype(np.uint8))
