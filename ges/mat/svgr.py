import re,numpy as np,cv2,sys
def paths(f):
  s=open(f).read()
  return [(m.group(1),m.group(2)) for m in re.finditer(r'<path[^>]*fill="([^"]+)"[^>]*\sd="([^"]+)"',s)]
def subpaths(d,sc,off=(0,0)):
  tok=re.findall(r'[MLCZHV]|-?[\d.]+(?:e-?\d+)?',d)
  out=[];cur=[];i=0;cmd=None;p=np.zeros(2)
  def num():
    nonlocal i;v=float(tok[i]);i+=1;return v
  while i<len(tok):
    t=tok[i]
    if t in 'MLCZHV': cmd=t;i+=1
    if cmd=='M':
      if cur: out.append(cur)
      p=np.array([num(),num()]);cur=[p.copy()];cmd='L'
    elif cmd=='L': p=np.array([num(),num()]);cur.append(p.copy())
    elif cmd=='H': p=np.array([num(),p[1]]);cur.append(p.copy())
    elif cmd=='V': p=np.array([p[0],num()]);cur.append(p.copy())
    elif cmd=='C':
      c1=np.array([num(),num()]);c2=np.array([num(),num()]);e=np.array([num(),num()])
      for tt in np.linspace(0,1,12)[1:]:
        cur.append((1-tt)**3*p+3*(1-tt)**2*tt*c1+3*(1-tt)*tt**2*c2+tt**3*e)
      p=e
    elif cmd=='Z':
      if cur: out.append(cur);cur=[]
  if cur: out.append(cur)
  return [np.round((np.array(c)*sc+off)*16).astype(np.int32) for c in out]
def raster(f,ppm,pad_mm=0):
  ps=paths(f);W,H=40.15,42.60
  w,h=int((W+2*pad_mm)*ppm),int((H+2*pad_mm)*ppm);masks=[]
  for col,d in ps:
    m=np.zeros((h,w),np.uint8)
    for sp in subpaths(d,ppm,(pad_mm*ppm,pad_mm*ppm)):
      t=np.zeros_like(m);cv2.fillPoly(t,[sp],255,cv2.LINE_AA,shift=4);m=np.where(t>127,255-m,m) if False else (m^ (t>127).astype(np.uint8)*255)
    # AA: re-render soft
    masks.append((col,m))
  return masks
if __name__=='__main__':
  ms=raster(sys.argv[1],float(sys.argv[2]))
  for k,(c,m) in enumerate(ms): cv2.imwrite(f'L{k}.png',m);print(c,m.shape,(m>0).mean())
