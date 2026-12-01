import cv2,numpy as np
from scipy.optimize import minimize
P=cv2.imread('ai_plate.png',0).astype(np.float32)/255;h,w=P.shape
L0=cv2.imread('../noahmat/layers/L0.png',-1)[...,3].astype(np.float32)/255
s=400/2000;B=cv2.resize(L0,None,fx=s,fy=s,interpolation=cv2.INTER_AREA);bh,bw=B.shape
ys,xs=np.nonzero(P>0.5)
src=np.float32([[0,0],[bw,0],[bw,bh],[0,bh]])
dst=np.float32([[xs.min(),ys.min()],[xs.max(),ys.min()],[xs.max(),ys.max()],[xs.min(),ys.max()]])
H0=cv2.getPerspectiveTransform(src,dst)
def render(p):
  H=H0@np.array([[1+p[0],p[1],p[2]*bw],[p[3],1+p[4],p[5]*bh],[p[6]/bw,p[7]/bh,1]])
  m=np.zeros((h,w),np.float32)
  for t in np.linspace(0,1,7):
    T=np.array([[1,0,t*p[8]],[0,1,t*p[9]],[0,0,1]])
    m=np.maximum(m,cv2.warpPerspective(B,T@H,(w,h)))
  return m,H
Pb=cv2.GaussianBlur(P,(0,0),2)
def loss(p):
  m,_=render(p);m=cv2.GaussianBlur(m,(0,0),2)
  return 1-(m*Pb).sum()/((m+Pb-m*Pb).sum())
best=None
for d in [(-6,8),(-3,10),(0,10)]:
  p0=np.zeros(10);p0[8:]=d
  r=minimize(loss,p0,method='Powell',options={'maxiter':6000,'xtol':1e-4,'ftol':1e-6})
  print(d,r.fun,r.x.round(3))
  if best is None or r.fun<best.fun: best=r
m,H=render(best.x);np.save('fit.npy',dict(H=H,s=s,p=best.x))
c=cv2.imread('bp-ai.png')[480:780,500:920]
top=cv2.warpPerspective(B,H,(w,h))
v=c.copy();v[(m>0.5)&(P<0.5)]=(0,0,255);v[(m<0.5)&(P>0.5)]=(255,0,0)
cnt,_=cv2.findContours((top>0.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(v,cnt,-1,(0,255,0),1)
cv2.imwrite('fit_dbg.png',cv2.resize(v,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
