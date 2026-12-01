import cv2,numpy as np,math
o=cv2.imread('velvet-mat.png').astype(np.float32);a=cv2.imread('aligned.png').astype(np.float32)
H,W=o.shape[:2]
lab=np.load('lab.npy');comps=np.load('comps.npy');faces=np.load('faces.npy')
ho=cv2.cvtColor(o.astype(np.uint8),cv2.COLOR_BGR2HSV);ha=cv2.cvtColor(a.astype(np.uint8),cv2.COLOR_BGR2HSV)
maroon=(((ho[...,0]<12)|(ho[...,0]>160))&(ho[...,1]>60)).astype(np.uint8)
discs=np.isin(lab,comps).astype(np.uint8)
geo=np.zeros_like(discs)
for (cx,cy,w,h,ang),d in zip(np.load('faces.npy'),(51,33)):
  for t in range(0,d+1):
    cv2.ellipse(geo,((cx,cy+t),(w,h),ang),1,-1)
discs=np.maximum(discs,geo)
discs=cv2.morphologyEx(discs,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
# tab region: only maroon pixels of the original (keep original ring/chain/mat through hole)
TX0,TY0,TX1,TY1=640,425,735,500
tab=np.zeros_like(discs);tab[TY0:TY1,TX0:TX1]=1
paste=discs.copy();paste[tab>0]=0
paste=cv2.dilate(paste,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
paste[tab>0]=0
aicream=((ha[...,1]<70)&(ha[...,2]>120)&~((ha[...,0]>50)&(ha[...,0]<100)&(ha[...,1]>40))).astype(np.uint8)
tabm=((maroon|aicream)&tab).astype(np.uint8)
tabm=cv2.morphologyEx(tabm,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
tabm=cv2.dilate(tabm,np.ones((3,3),np.uint8))
# do not take AI over metal in the tab box: metal = low sat in original
metal=(((ho[...,1]<60)&(ho[...,2]>90))|((ho[...,1]<45)&(ho[...,2]>40))).astype(np.uint8)&tab&(maroon==0)
tabm[metal>0]=0
paste=np.maximum(paste,tabm)
cv2.imwrite('paste.png',paste*255)
pf=cv2.GaussianBlur(paste.astype(np.float32),(0,0),1.2)[...,None]
out=o*(1-pf)+a*pf
# ---- top faces: erase AI design, paint PRESSCO design
D=cv2.imread('design.png',cv2.IMREAD_UNCHANGED).astype(np.float32)
Db=D[...,:3];Da=D[...,3]/255
redD=((Db[...,2]-Db[...,1])>100).astype(np.float32)*Da
ys,xs=np.nonzero(Da>0.5);dcx=(xs.min()+xs.max())/2;dcy=(ys.min()+ys.max())/2;dR=(ys.max()-ys.min())/2
designall=np.zeros((H,W),np.float32)
red_rgb=np.array([30,22,226],np.float32)  # BGR, pure strong red
cream_ref=np.array([212,224,231],np.float32)
for k,(cx,cy,w,h,ang) in enumerate(faces):
  th=math.radians(ang);e1=np.array([math.cos(th),math.sin(th)]);e2=np.array([-math.sin(th),math.cos(th)])
  a1,a2=w/2,h/2
  # circle space (u along e1, v along e2) ; far direction = -e1 if e1 points down
  if e1[1]>0: e1,a1=-e1,a1   # make e1 point up (far)
  # logo rotation: up toward tab (45 deg between far and left)
  phi=math.radians(float(__import__("sys").argv[1+k]))
  # design px -> circle unit coords: x right, y up
  s=0.985/dR
  # unit design dir: up=(0,1) maps to circle dir rotated by phi toward left
  def circ(xd,yd):
    X=(xd-dcx)*s;Y=-(yd-dcy)*s
    Xr=X*math.cos(phi)-Y*math.sin(phi);Yr=X*math.sin(phi)+Y*math.cos(phi)
    return Xr,Yr
  # left in image: which of +-e2 points left
  left=e2 if e2[0]<0 else -e2
  right=-left
  def img(Xr,Yr): return np.array([cx,cy])+Xr*a2*right+Yr*a1*e1
  src=np.float32([[dcx,dcy],[dcx+100,dcy],[dcx,dcy-100]])
  dst=np.float32([img(*circ(*p)) for p in src])
  M=cv2.getAffineTransform(src,dst)
  rm=cv2.warpAffine(redD,M,(W,H),flags=cv2.INTER_LINEAR)
  designall=np.maximum(designall,cv2.dilate(rm,np.ones((3,3),np.uint8),iterations=3))
  # face mask (slightly shrunk)
  fm=np.zeros((H,W),np.uint8);cv2.ellipse(fm,((cx,cy),(w-6,h-6),ang),1,-1)
  # erase AI red on face
  aired=((((ha[...,0]<14)|(ha[...,0]>160))&(ha[...,1]>70))|(ha[...,1]>90)).astype(np.uint8)&fm
  aired=cv2.dilate(aired,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))&fm
  face=np.clip(out,0,255).astype(np.uint8)
  inp=cv2.inpaint(face,aired*255,6,cv2.INPAINT_TELEA).astype(np.float32)
  # smooth inpainted area to the local cream, then add layer-line texture from a clean cream patch
  cw=((fm>0)&(cv2.dilate(aired,np.ones((5,5),np.uint8))==0)).astype(np.float32)
  num=cv2.GaussianBlur(out*cw[...,None],(0,0),14);den=cv2.GaussianBlur(cw,(0,0),14)[...,None]
  num2=cv2.GaussianBlur(out*cw[...,None],(0,0),40);den2=cv2.GaussianBlur(cw,(0,0),40)[...,None]
  t=np.clip(den/0.25,0,1);sm=t*num/np.maximum(den,1e-6)+(1-t)*num2/np.maximum(den2,1e-6)
  g=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY).astype(np.float32)
  hp=g-cv2.GaussianBlur(g,(0,0),3)
  clean=(fm>0)&(cv2.dilate(aired,np.ones((5,5),np.uint8))==0)
  # tile texture along the layer direction: sample hp rows from clean area by shifting
  tex=np.zeros_like(g);yy,xx=np.nonzero(aired>0)
  rng=np.random.default_rng(k)
  hp_clean=np.where(clean,hp,0)
  for dx in (-1,1):
    for shift in range(40,400,20):
      sh=np.roll(hp_clean,dx*shift,axis=1);ok=(np.roll(clean,dx*shift,axis=1))&(tex==0)&(aired>0)
      tex[ok]=sh[ok]
  am=cv2.GaussianBlur(aired.astype(np.float32),(0,0),2)[...,None]
  erased=sm+tex[...,None]*0.8
  out=out*(1-am)+erased*am
  # lighting factor from cream face luminance
  L=cv2.GaussianBlur(cv2.cvtColor(np.clip(out,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),8)/cream_ref.mean()*1.0
  hpo=cv2.cvtColor(np.clip(out,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32);hpo=hpo-cv2.GaussianBlur(hpo,(0,0),2)
  sc=(a1*2)/ (2*0.985*dR) # px per design px approx
  wall=3 if k==0 else 4
  up=e1  # image direction to far side
  # contact shadow on cream (toward near side/down)
  shm=cv2.warpAffine(redD,np.float32([[1,0,0],[0,1,0]]),(W,H))
  sh=np.roll(rm,wall+2,axis=0);sh=cv2.GaussianBlur(sh,(0,0),2.0)*0.22
  out=out*(1-sh[...,None])
  # side wall (darker red), drawn stacked downward
  for t in range(wall,0,-1):
    wm=np.roll(rm,t,axis=0)
    col=red_rgb*0.68*np.clip(L,0.7,1.1)[...,None]
    out=out*(1-wm[...,None])+col*wm[...,None]
  # top face red with light + fine print texture
  col=red_rgb*np.clip(L,0.75,1.12)[...,None]+hpo[...,None]*np.array([0.35,0.35,0.6])
  out=out*(1-rm[...,None])+col*rm[...,None]
  # highlight on far edges
  edge=np.clip(rm-np.roll(rm,1,axis=0),0,1)
  out=out+edge[...,None]*np.array([40,40,25])
bodies=cv2.dilate(np.maximum(paste,discs),np.ones((9,9),np.uint8))>0
oc=np.clip(out,0,255).astype(np.uint8);hs=cv2.cvtColor(oc,cv2.COLOR_BGR2HSV)
pink=bodies&(designall<0.05)&(((hs[...,0]<15)|(hs[...,0]>150))&(hs[...,1]>22))&(metal==0)
pink=cv2.GaussianBlur(cv2.dilate(pink.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.5)
lum=oc.astype(np.float32).mean(2,keepdims=True)
creamc=lum*(cream_ref/cream_ref.mean())
out=out*(1-pink[...,None])+creamc*pink[...,None]
cv2.imwrite('mat-comp.png',np.clip(out,0,255).astype(np.uint8))
