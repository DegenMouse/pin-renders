import cv2,numpy as np,math,sys,json
rng=np.random.default_rng(7)
o=cv2.imread('velvet-mat.png').astype(np.float32);Hh,Ww=o.shape[:2]
H=np.load('Hmat.npy');cx,cy=1024.,576.
# --- camera
from scipy.optimize import brentq
def dotf(f):
  Ki=np.linalg.inv(np.array([[f,0,cx],[0,f,cy],[0,0,1]]));a=Ki@H[:,0];b=Ki@H[:,1];return a@b/np.linalg.norm(a)/np.linalg.norm(b)
f=brentq(dotf,1000,3000);K=np.array([[f,0,cx],[0,f,cy],[0,0,1]]);Ki=np.linalg.inv(K)
a,b,c=(Ki@H).T;lam=2/(np.linalg.norm(a)+np.linalg.norm(b))
if (c*lam)[2]<0: lam=-lam
r1,r2,t=a*lam,b*lam,c*lam;r3=np.cross(r1,r2)
U,_,Vt=np.linalg.svd(np.c_[r1,r2,r3]);R=U@Vt;r1,r2,r3=R.T
C=-R.T@t
if C[2]<0: r3=-r3   # +z toward camera
def Hz(z): M=K@np.c_[r1,r2,z*r3+t];return M/M[2,2]
def proj(u,v,z):
  p=K@(r1*u+r2*v+r3*z+t);return p[:2]/p[2]
def backproj(x,y,z):
  M=Hz(z);q=np.linalg.inv(M)@[x,y,1];return q[:2]/q[2]
# --- art layers
L=[cv2.imread(f'layers/L{i}.png',cv2.IMREAD_UNCHANGED)[...,3].astype(np.float32)/255 for i in range(6)]
ys,xs=np.nonzero(L[0]>0.5);x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max()
PPM=2000/45.22
pad=int(6*PPM)
L=[np.pad(l[y0:y1+1,x0:x1+1],pad) for l in L]
ah,aw=L[0].shape
cols=[(0xf6,0xe4,0xc2),(0x8a,0x63,0x46),(0xd6,0xb4,0x8e),(0x5e,0x34,0x18),(0xfd,0xfc,0xf7),(0xcf,0x6a,0x1f)]
cols=[np.array(c[::-1],np.float32) for c in cols]  # BGR
zl=[0,0.035,0.05,0.07,0.07,0.07]  # extra heights (cells) above base top
T=None
def art_affine(cu,cv,theta,anchor):
  # art px -> mat cells; anchor art px maps to (cu,cv); theta: rotation of art 'up' from mat -v
  s=1/PPM/cfg['mmcell']
  ct,st=math.cos(theta),math.sin(theta)
  A=np.array([[s*ct,-s*st,0],[s*st,s*ct,0],[0,0,1]])
  p=A@[anchor[0],anchor[1],1];A[0,2]=cu-p[0];A[1,2]=cv-p[1];return A
def make_tab(base,hole_c,r_out,r_hole):
  m=base.copy();cv2.circle(m,(int(hole_c[0]),int(hole_c[1])),int(r_out),1,-1)
  # fillet between tab and body
  k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(r_out*0.9),)*2)
  m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,k)
  m=np.maximum(m,base)
  hole=np.zeros_like(m);cv2.circle(hole,(int(hole_c[0]),int(hole_c[1])),int(r_hole),1,-1)
  return m,hole
def texture(shape,seed):
  r=np.random.default_rng(seed);h,w=shape
  yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
  per=0.42*PPM
  tex=0.025*np.sin((xx+yy)/per*2*np.pi/1.4142)+r.normal(0,0.012,shape).astype(np.float32)
  return 1+cv2.GaussianBlur(tex,(0,0),0.8)
LDIR=np.array([-0.5,-0.8]);LDIR/=np.linalg.norm(LDIR)   # light from far-left in art/mat space (set per piece)
def render_piece(out,alpha_acc,A,base,hole,layers,seed,light_mat):
  # light direction in art space
  Ai=np.linalg.inv(A[:2,:2]);ld=Ai@light_mat;ld/=np.linalg.norm(ld)
  bm=(base*(1-hole)).astype(np.float32)
  sm=cv2.GaussianBlur(bm,(0,0),3)
  gx=cv2.Sobel(sm,cv2.CV_32F,1,0,ksize=5);gy=cv2.Sobel(sm,cv2.CV_32F,0,1,ksize=5)
  nrm=np.sqrt(gx**2+gy**2)+1e-6;nx,ny=-gx/nrm,-gy/nrm   # outward normal
  wshade=0.62+0.22*np.clip(nx*ld[0]+ny*ld[1],-1,1)
  # inside hole walls normal inverted handled same way
  tex=texture(bm.shape,seed)
  basecol=cols[0]*0.86
  nsl=34
  for i in range(nsl+1):
    z=T*i/nsl
    lay=1+0.05*(1 if (i%2) else -1)+rng.normal(0,0.01)
    img=(basecol[None,None,:]*(wshade*lay*(0.82+0.18*i/nsl))[...,None])
    M=Hz(z)@A
    w=cv2.warpPerspective(img,M,(Ww,Hh),flags=cv2.INTER_LINEAR)
    al=cv2.warpPerspective(bm,M,(Ww,Hh),flags=cv2.INTER_LINEAR)[...,None]
    out[:]=out*(1-al)+w*al;alpha_acc[:]=np.maximum(alpha_acc,al[...,0])
  # top face of base
  topshade=(0.97+0.03*np.clip(nx*ld[0]+ny*ld[1],-1,1))
  # rounded top edge highlight
  dt=cv2.distanceTransform((bm>0.5).astype(np.uint8),cv2.DIST_L2,5)
  rim=np.clip(1-dt/(0.35*PPM),0,1)
  edge=1+rim*0.10*np.clip(nx*ld[0]+ny*ld[1],-1,1)-rim*0.04
  img=basecol[None,None,:]*(tex*topshade*edge)[...,None]
  M=Hz(T)@A
  out_top=cv2.warpPerspective(img,M,(Ww,Hh));al=cv2.warpPerspective(bm,M,(Ww,Hh))[...,None]
  out[:]=out*(1-al)+out_top*al
  # raised colour layers
  for li in range(1,6):
    lm=layers[li]*(1-hole)
    if lm.max()==0: continue
    smm=cv2.GaussianBlur(lm,(0,0),2);gx=cv2.Sobel(smm,cv2.CV_32F,1,0,ksize=5);gy=cv2.Sobel(smm,cv2.CV_32F,0,1,ksize=5)
    nr=np.sqrt(gx**2+gy**2)+1e-6;lnx,lny=-gx/nr,-gy/nr
    lsh=np.clip(lnx*ld[0]+lny*ld[1],-1,1)
    col=cols[li]*0.86
    zt=T+zl[li]
    for j in range(4):   # small walls
      z=T+zl[li]*j/4
      img=col[None,None,:]*((0.72+0.18*lsh)*np.ones_like(lm))[...,None]
      M=Hz(z)@A
      w=cv2.warpPerspective(img,M,(Ww,Hh));al=cv2.warpPerspective(lm,M,(Ww,Hh))[...,None]
      out[:]=out*(1-al)+w*al
    dtl=cv2.distanceTransform((lm>0.5).astype(np.uint8),cv2.DIST_L2,5)
    rim=np.clip(1-dtl/(0.18*PPM),0,1)
    ed=1+rim*0.12*lsh
    img=col[None,None,:]*(tex*ed)[...,None]
    M=Hz(zt)@A
    w=cv2.warpPerspective(img,M,(Ww,Hh));al=cv2.warpPerspective(lm,M,(Ww,Hh))[...,None]
    out[:]=out*(1-al)+w*al
  return bm
cfg=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'cfg.json'))
T=cfg['T'];zl=cfg['zl']
# ---------- mat fill
hsv=cv2.cvtColor(o.astype(np.uint8),cv2.COLOR_BGR2HSV)
red=(((hsv[...,0]<12)|(hsv[...,0]>160))&(hsv[...,1]>55)).astype(np.uint8)
red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
n,lab,st,_=cv2.connectedComponentsWithStats(red)
big=np.isin(lab,[i for i in range(1,n) if st[i,4]>2000]).astype(np.uint8)
hull=np.zeros_like(big)
for i in range(1,n):
  if st[i,4]>2000:
    cs,_=cv2.findContours((lab==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(hull,[cv2.convexHull(np.vstack(cs))],-1,1,-1)
big=np.maximum(big,hull)
fill=cv2.dilate(big,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(61,61)))
fill=np.maximum(fill,np.roll(cv2.dilate(big,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(61,61))),30,axis=0))
CH=cfg['chainbox'];chain=np.zeros_like(fill);chain[CH[1]:CH[3],CH[0]:CH[2]]=1
redish=(((hsv[...,0]<15)|(hsv[...,0]>150))&(hsv[...,1]>35)).astype(np.uint8)
metal=((hsv[...,1]<75)&(hsv[...,2]>70)).astype(np.uint8)&chain&(1-redish)
green_=((hsv[...,0]>60)&(hsv[...,0]<100)&(hsv[...,1]>40)).astype(np.uint8)
metal&=(1-green_)
metal=cv2.morphologyEx(metal,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
fillm=fill&(1-metal)
Hi=np.linalg.inv(H)
bad=cv2.dilate(fill|chain,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(51,51)))
yy,xx=np.nonzero(fillm)
q=np.c_[xx,yy,np.ones(len(xx))]@Hi.T;u=q[:,0]/q[:,2];v=q[:,1]/q[:,2]
srcx=np.full(len(xx),-1.);srcy=np.full(len(xx),-1.);best=np.full(len(xx),1e9)
for k in range(-14,15):
  for m in range(-5,6):
    if k==0 and m==0: continue
    p=np.c_[u+k,v+m,np.ones(len(u))]@H.T;sx=p[:,0]/p[:,2];sy=p[:,1]/p[:,2]
    ok=(sx>2)&(sx<Ww-3)&(sy>200)&(sy<Hh-3)
    ok[ok]&=bad[sy[ok].astype(int),sx[ok].astype(int)]==0
    cost=np.abs(sy-yy)*4+np.abs(sx-xx)*0.2
    upd=ok&(cost<best);best[upd]=cost[upd];srcx[upd]=sx[upd];srcy[upd]=sy[upd]
print('unfilled',(srcx<0).sum())
mapx=np.zeros((Hh,Ww),np.float32);mapy=np.zeros((Hh,Ww),np.float32)
gy_,gx_=np.mgrid[0:Hh,0:Ww].astype(np.float32);mapx[:]=gx_;mapy[:]=gy_
mapx[yy,xx]=srcx;mapy[yy,xx]=srcy
clone=cv2.remap(o,mapx,mapy,cv2.INTER_LINEAR)
# low-frequency brightness match: ratio of local means of original (outside) vs clone
valid=(1-cv2.dilate(fill,np.ones((5,5),np.uint8))).astype(np.float32)
def lmean(img,w,sig=40):
  num=cv2.GaussianBlur(img*w[...,None],(0,0),sig);den=cv2.GaussianBlur(w,(0,0),sig)[...,None];return num/np.maximum(den,1e-4)
corr=lmean(o,valid)/np.maximum(lmean(clone,np.ones_like(valid)),1)
corr=np.clip(corr,0.85,1.15)
base=clone*(corr if cfg.get("corr",0) else 1)
fm=cv2.GaussianBlur(fillm.astype(np.float32),(0,0),2)[...,None]
matbg=o*(1-fm)+base*fm
cv2.imwrite('matbg.png',matbg.astype(np.uint8))
# ---------- pieces
out=matbg.copy()
light_mat=np.array(cfg['light'])
shadows=np.zeros((Hh,Ww),np.float32)
pieces=[]
for P in cfg['pieces']:
  base0=L[0].copy();hole=np.zeros_like(base0)
  if P['tab']:
    # tab centre: top middle of art
    topy=np.nonzero(base0[:,aw//2]>0.5)[0].min()
    hc=(aw//2+P.get('tabdx',0)*PPM,topy-P['tabup']*PPM)
    base0,hole=make_tab((base0>0.5).astype(np.float32),hc,P['rout']*PPM,P['rhole']*PPM)
    anchor=hc
    uh,vh=backproj(*P['hole_img'],T)
    A=art_affine(uh,vh,math.radians(P['theta']),anchor)
  else:
    ys,xs=np.nonzero(base0>0.5);anchor=((xs.min()+xs.max())/2,(ys.min()+ys.max())/2)
    A=art_affine(P['u'],P['v'],math.radians(P['theta']),anchor)
  # art y axis down = mat +v when theta=0: art up -> -v
  pieces.append((A,base0,hole))
  fp=cv2.warpPerspective((base0*(1-hole)).astype(np.float32),Hz(0)@A,(Ww,Hh))
  shadows=np.maximum(shadows,fp)
# contact shadow
sh1=cv2.GaussianBlur(shadows,(0,0),14);sh1=np.roll(np.roll(sh1,9,0),7,1)
sh2=cv2.GaussianBlur(shadows,(0,0),2.5)
out*= (1-0.42*sh1-0.5*sh2)[...,None].clip(0.25,1)
alpha=np.zeros((Hh,Ww),np.float32)
for (A,b0,hole),P in zip(pieces,cfg['pieces']):
  lay=[l.copy() for l in L]
  render_piece(out,alpha,A,b0,hole,lay,P.get('seed',1),light_mat)
# lighting gradient across pieces (brighter far-left)
gy_i,gx_i=np.mgrid[0:Hh,0:Ww].astype(np.float32)
grad=1.04-0.00006*(gx_i-600)-0.0001*(gy_i-450)
out=out*(1-alpha[...,None])+out*grad[...,None]*alpha[...,None]
# piece softening + grain
pa=cv2.dilate(alpha,np.ones((3,3)))[...,None]
soft=cv2.GaussianBlur(out,(0,0),0.75)
out=out*(1-pa)+soft*pa
out+=rng.normal(0,2.2,out.shape).astype(np.float32)*pa
# metal back on top
mm=cv2.GaussianBlur(metal.astype(np.float32),(0,0),0.6)[...,None]
# only where the original metal is above: everything except what tab top hides in original (red) is metal anyway
out=out*(1-mm)+o*mm
cv2.imwrite(cfg['out'],np.clip(out,0,255).astype(np.uint8))
cv2.imwrite('metal.png',metal*255);cv2.imwrite('fill.png',fillm*255)
print('f',f)
