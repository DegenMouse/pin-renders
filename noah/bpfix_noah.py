import cv2,numpy as np
X0,Y0=500,480
full=cv2.imread('bp-ai.png');c=full[Y0:Y0+300,X0:X0+420].copy();h,w=c.shape[:2]
F=np.load('fit.npy',allow_pickle=True).item();H=F['H'];s=F['s'];p=F['p']
L0=cv2.imread('../noahmat/layers/L0.png',-1)[...,3].astype(np.float32)/255
L1=cv2.imread('../noahmat/layers/L1.png',-1)[...,3].astype(np.float32)/255
Hf=H@np.diag([s,s,1])            # full-res layer px -> crop px
SS=4;S4=np.diag([SS,SS,1.])
def warp(img,M):                 # supersampled warp into crop
  big=cv2.warpPerspective(img,S4@M,(w*SS,h*SS),flags=cv2.INTER_LINEAR)
  return cv2.resize(big,(w,h),interpolation=cv2.INTER_AREA)
top=warp(L0,Hf)
hsv=cv2.cvtColor(c,cv2.COLOR_BGR2HSV)
oldw=((hsv[...,2]>110)&(top>0.5)).astype(np.uint8)
oldw=cv2.dilate(oldw,np.ones((5,5),np.uint8))&(cv2.erode((top>0.5).astype(np.uint8),np.ones((3,3),np.uint8)))
# white top colour + plate stats
wcol=np.median(c[(hsv[...,2]>200)&(top>0.5)],0);print('white',wcol)
plate=(top>0.9)&(oldw==0);pcol=np.median(c[plate],0);print('plate',pcol)
# fill old art: inpaint then re-texture with plate stripes copied from a clean shifted patch
inp=cv2.inpaint(c,oldw*255,6,cv2.INPAINT_TELEA).astype(np.float32)
hp=c.astype(np.float32)-cv2.GaussianBlur(c.astype(np.float32),(0,0),3)   # fine texture
cleanT=np.where(plate[...,None],hp,0)
# texture donor: tile of hi-pass from clean plate pixels via nearest shift along 45deg stripes
tex=np.zeros_like(hp);got=np.zeros((h,w),bool)
ys,xs=np.nonzero(oldw)
for k in range(4,60,2):
  for sx,sy in [(k,k),(-k,-k),(k,-k),(-k,k),(k,0),(-k,0),(0,k),(0,-k)]:
    yy=np.clip(ys+sy,0,h-1);xx=np.clip(xs+sx,0,w-1);ok=plate[yy,xx]&~got[ys,xs]
    tex[ys[ok],xs[ok]]=hp[yy[ok],xx[ok]];got[ys[ok],xs[ok]]=True
base=c.astype(np.float32).copy()
om=cv2.GaussianBlur(oldw.astype(np.float32),(0,0),0.8)[...,None]
base=base*(1-om)+(inp+tex)*om
# new raised art
dw=np.array([p[8],p[9]])*0.22
lam=np.array([-0.5,-0.85]);lam/=np.linalg.norm(lam)
out=base.copy()
art0=warp(L1,Hf)
# contact darkening on plate around art base
sh=cv2.GaussianBlur(art0,(0,0),1.5);out*=(1-0.35*np.clip(sh-art0,0,1))[...,None]
n=8
for i in range(n+1):
  t=i/n;T=np.array([[1,0,-t*dw[0]],[0,1,-t*dw[1]],[0,0,1]])
  a=warp(L1,T@Hf)[...,None]
  col=wcol*(0.55+0.15*t)
  out=out*(1-a)+col*a
T=np.array([[1,0,-dw[0]],[0,1,-dw[1]],[0,0,1]])
a=warp(L1,T@Hf)
# top face with soft edge highlight from light direction
gx=cv2.Sobel(cv2.GaussianBlur(a,(0,0),1),cv2.CV_32F,1,0);gy=cv2.Sobel(cv2.GaussianBlur(a,(0,0),1),cv2.CV_32F,0,1)
nr=np.sqrt(gx**2+gy**2)+1e-6;edge=np.clip((-gx*lam[0]-gy*lam[1])/nr,-1,1)*np.clip(nr/4,0,1)
lum=1+0.06*edge
# illumination falloff copied from AI white (low-freq) where available
topcol=wcol[None,None,:]*lum[...,None]
grain=np.random.default_rng(3).normal(0,2.5,(h,w,1)).astype(np.float32)
out=out*(1-a[...,None])+(topcol+grain)*a[...,None]
# slight softness to match photo
pm=cv2.dilate((cv2.GaussianBlur(top,(0,0),1)>0.05).astype(np.uint8),np.ones((5,5),np.uint8)).astype(np.float32)
soft=cv2.GaussianBlur(out,(0,0),0.6)
out=out*(1-pm[...,None])+soft*pm[...,None]
res=full.copy();res[Y0:Y0+h,X0:X0+w]=np.clip(out,0,255).astype(np.uint8)
cv2.imwrite('bp_final.png',res)
cv2.imwrite('bpf200.png',cv2.resize(res[Y0:Y0+h,X0:X0+w],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
