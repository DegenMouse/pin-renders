import cv2,numpy as np,math
X0,Y0=430,300;P=120
full=cv2.imread('dl/bp-ai.png').astype(np.float32)
meas=np.load('ai_meas.npy',allow_pickle=True).item();ang=meas['ang']
cd=cv2.imread('deskew.png').astype(np.float32)
m=np.pad(cv2.imread('dl/bp-cut.png',cv2.IMREAD_UNCHANGED)[...,3].astype(np.float32)/255,((90,0),(0,0)))
mp=cv2.copyMakeBorder(m,P,P,P,P,cv2.BORDER_CONSTANT,value=0);Hp,Wp=mp.shape
R=cv2.getRotationMatrix2D((Wp/2,Hp/2),ang,1.0)
md=cv2.warpAffine(mp,R,(Wp,Hp));B=md>0.5
top,bartop,bottom=meas['top'],meas['bartop'],meas['bottom'];oyb,wyb=top+126,top+254;print(top,bartop,bottom,oyb,wyb)
ext=lambda M,y:(np.nonzero(M[y])[0].min(),np.nonzero(M[y])[0].max())
# art
art=cv2.imread('layers/L0.png',cv2.IMREAD_UNCHANGED)[...,3]>127
ys,xs=np.nonzero(art);art=art[ys.min():ys.max()+1,xs.min():xs.max()+1];ah,aw=art.shape
aw_full=[ (np.nonzero(art[y])[0].max()-np.nonzero(art[y])[0].min())/aw for y in range(ah)]
f_bar=[y for y in range(ah) if aw_full[y]>0.93][0]/ah
print('art bar top f',f_bar)
Hai=bottom-top
Ht=int(round(meas['barw']/0.8057));Wt=Ht*aw/ah
print('target H,W',Ht,Wt,'AI',Hai,meas['barw'])
kf=[0,0.395,0.769,f_bar,1.0];ky=[top,oyb,wyb,bartop,bottom]
cx_ai=np.mean([ext(B,y) for y in range(bartop+5,bottom-5)])
ty0=bottom-Ht
mapx=np.full((Hp,Wp),-1,np.float32);mapy=np.full((Hp,Wp),-1,np.float32);tmask=np.zeros((Hp,Wp),np.float32)
artm=cv2.resize(art.astype(np.float32),(int(round(Wt)),Ht),interpolation=cv2.INTER_AREA)
tx0=int(round(cx_ai-Wt/2))
tmask[ty0:ty0+Ht,tx0:tx0+artm.shape[1]]=artm
from scipy.ndimage import gaussian_filter1d
YT=np.arange(ty0,ty0+Ht);YA=np.interp((YT-ty0+0.5)/Ht,kf,ky)
TL=[];TR=[];AL=[];AR=[];ok=[]
for yt,ya in zip(YT,YA):
  yi=min(max(int(round(ya)),top),bottom);row=tmask[yt]>0.5
  if row.any() and B[yi].any():
    TL.append(np.nonzero(row)[0].min());TR.append(np.nonzero(row)[0].max());l,r=ext(B,yi);AL.append(l);AR.append(r);ok.append(True)
  else: TL.append(np.nan);TR.append(np.nan);AL.append(np.nan);AR.append(np.nan);ok.append(False)
def sm(v):
  v=np.array(v,float);idx=np.arange(len(v));g=~np.isnan(v);v=np.interp(idx,idx[g],v[g]);return gaussian_filter1d(v,3)
TL,TR,AL,AR=map(sm,(TL,TR,AL,AR))
xs_=np.arange(Wp)
for i,(yt,ya) in enumerate(zip(YT,YA)):
  mapx[yt]=AL[i]+(xs_-TL[i])*(AR[i]-AL[i])/max(TR[i]-TL[i],1);mapy[yt]=ya
new=cv2.remap(cd,mapx,mapy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
cv2.imwrite('newpin_deskew.png',np.where(tmask[...,None]>0.5,new,cd*0.3).astype(np.uint8))
# rotate back
Ri=cv2.getRotationMatrix2D((Wp/2,Hp/2),-ang,1.0)
newb=cv2.warpAffine(new,Ri,(Wp,Hp),flags=cv2.INTER_CUBIC)[P:P+550,P:P+450]
tm=cv2.warpAffine(tmask,Ri,(Wp,Hp))[P:P+550,P:P+450]
np.save('bp_tm.npy',tm);cv2.imwrite('bp_newpin.png',np.clip(newb,0,255).astype(np.uint8))
