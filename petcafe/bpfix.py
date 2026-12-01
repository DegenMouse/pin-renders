import cv2,numpy as np,math
X0,Y0=430,300
full=cv2.imread('dl/bp-ai.png').astype(np.float32)
crop=full[Y0:Y0+550,X0:X0+450].copy()
m=np.pad(cv2.imread('dl/bp-cut.png',cv2.IMREAD_UNCHANGED)[...,3].astype(np.float32)/255,((90,0),(0,0)))
h,w=m.shape
# bar angle: bottom edge points of mask in lower area
mb=(m>0.5).astype(np.uint8)
cols=np.arange(80,380);bot=np.array([np.nonzero(mb[:,c])[0].max() for c in cols])
A=np.polyfit(cols,bot,1);ang=math.degrees(math.atan(A[0]));print('angle',ang)
# deskew with padding
P=120
cp=cv2.copyMakeBorder(crop,P,P,P,P,cv2.BORDER_REFLECT);mp=cv2.copyMakeBorder(m,P,P,P,P,cv2.BORDER_CONSTANT,value=0)
Hp,Wp=mp.shape;cen=(Wp/2,Hp/2)
R=cv2.getRotationMatrix2D(cen,ang,1.0)
cd=cv2.warpAffine(cp,R,(Wp,Hp),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
md=cv2.warpAffine(mp,R,(Wp,Hp),flags=cv2.INTER_LINEAR)
cv2.imwrite('deskew.png',np.clip(cd,0,255).astype(np.uint8))
B=md>0.5
rows=np.nonzero(B.any(1))[0];top,bottom=rows.min(),rows.max()
ext=np.array([[np.nonzero(B[y])[0].min(),np.nonzero(B[y])[0].max()] if B[y].any() else [0,0] for y in range(Hp)])
wid=ext[:,1]-ext[:,0]
barw=np.median(wid[bottom-40:bottom-10]);
bartop=[y for y in range(top,bottom) if wid[y]>0.93*barw][0]
hsv=cv2.cvtColor(cd.astype(np.uint8),cv2.COLOR_BGR2HSV)
orange=(hsv[...,0]>8)&(hsv[...,0]<22)&(hsv[...,1]>130)&(hsv[...,2]>170)&B
white=(hsv[...,1]<25)&(hsv[...,2]>205)&B
oc=orange.sum(1);wc=white.sum(1);oy=np.nonzero(oc>20)[0];wy=np.nonzero(wc[:bartop]>40)[0]
print('top',top,'bartop',bartop,'bottom',bottom,'barw',barw,'orange',oy.min(),oy.max(),'white',wy.min(),wy.max())
np.save('ai_meas.npy',dict(top=top,bartop=bartop,bottom=bottom,barw=barw,oy=(oy.min(),oy.max()),wy=(wy.min(),wy.max()),ang=ang))
dbg=cd.copy()
for y,c in [(top,(0,0,255)),(bartop,(0,255,0)),(bottom,(255,0,0)),(oy.max(),(0,128,255)),(wy.max(),(255,0,255)),(oy.min(),(0,255,255))]:
  cv2.line(dbg,(0,int(y)),(Wp,int(y)),c,1)
cv2.imwrite('deskew_dbg.png',dbg.astype(np.uint8))
