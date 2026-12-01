import cv2,numpy as np,sys
K=float(sys.argv[1]) if len(sys.argv)>1 else 1.0   # target anisotropy (1 = true proportions)
S=np.float32([[80,265],[85,985],[1830,255],[1890,975],[430,1610],[1465,1610]])
D=np.float32([[105,128],[162,330],[718,75],[770,262],[340,505],[718,450]])/2.5+[600,560]
A,_=cv2.estimateAffine2D(S,D,ransacReprojThreshold=50)
M=A[:,:2]
U,s,Vt=np.linalg.svd(M)
# keep major axis scale, raise minor to s0*K
s2=np.array([s[0],max(s[1],s[0]*K)]);M2=U@np.diag(s2)@Vt
anc=np.array([1000.,1150.]);p=M@anc+A[:,2]
t2=p-M2@anc;A2=np.c_[M2,t2]
T=np.vstack([A2,[0,0,1]])@np.linalg.inv(np.vstack([A,[0,0,1]]))
print('T',T)
full=cv2.imread('dl/bp-ai.png').astype(np.float32);Hh,Ww=full.shape[:2]
L0=cv2.imread('layers/L0.png',-1)[...,3]
top=cv2.warpAffine(L0,A,(Ww,Hh)).astype(np.float32)/255
# walls: pin body extends below/left of top face
body=top.copy()
for d in range(1,16):
  for dx in (-6,0,6): body=np.maximum(body,np.roll(np.roll(top,d,0),int(dx*d/15),1))
body=cv2.dilate(body,np.ones((5,5),np.uint8))
body[:,920:]=0
newpin=cv2.warpPerspective(full,T,(Ww,Hh),flags=cv2.INTER_CUBIC)
nb=cv2.warpPerspective(body,T,(Ww,Hh))
oldb=(body>0.3).astype(np.uint8)
region=(cv2.dilate(oldb,np.ones((17,17),np.uint8))>0)&(nb<0.5)
region[:,926:]=False
sl=np.zeros_like(region);sl[625:664,922:945]=True;region|=sl&(nb<0.5)&(cv2.cvtColor(full.astype(np.uint8),cv2.COLOR_BGR2GRAY)<110)
print('to fill',region.sum())
bg=full.copy();bad=cv2.dilate(oldb,np.ones((15,15),np.uint8))|(nb>0.1)
hsvf=cv2.cvtColor(full.astype(np.uint8),cv2.COLOR_BGR2HSV);dark=cv2.dilate(((hsvf[...,2]<120)|(hsvf[...,1]>130)).astype(np.uint8),np.ones((9,9),np.uint8))>0
ys,xs=np.nonzero(region);cx=np.nonzero(nb.any(0))[0].mean()
for y,x in zip(ys,xs):
  dx=-1 if x<cx else 1
  done=False
  for d in range(16,200,3):
    for (sy,sx) in (((y-d,x),(y-d,x+d//3)) if (x>=920 and y<666) else ((y,x+dx*d),(y+d,x))):
      if 0<=sx<Ww and 0<=sy<Hh and not (bad[sy,sx] and not (x>=920 and y<666)) and not dark[sy,sx] and not nb[sy,sx]>0.1: bg[y,x]=full[sy,sx];done=True;break
    if done: break
rm=cv2.GaussianBlur(region.astype(np.float32),(0,0),1.2)[...,None]
bg=full*(1-rm)+bg*rm
sh=cv2.GaussianBlur(np.roll(np.roll(nb,8,0),-4,1),(0,0),7);sh2=cv2.GaussianBlur(nb,(0,0),2)
bg=bg*(1-(0.28*sh+0.22*sh2)[...,None]*(1-nb[...,None]))
a=cv2.GaussianBlur(nb,(0,0),0.7)[...,None]
out=bg*(1-a)+newpin*a
keep=np.zeros((Hh,Ww),np.float32);keep[560:760,922:]=1;keep*=cv2.dilate((cv2.cvtColor(full.astype(np.uint8),cv2.COLOR_BGR2GRAY)<110).astype(np.float32),np.ones((5,5),np.uint8));keep=cv2.GaussianBlur(keep,(0,0),1.5)*(1-cv2.dilate(nb,np.ones((3,3),np.uint8)))
out=out*(1-keep[...,None])+full*keep[...,None]
cv2.imwrite(sys.argv[2] if len(sys.argv)>2 else 'bp_fix.png',np.clip(out,0,255).astype(np.uint8))
