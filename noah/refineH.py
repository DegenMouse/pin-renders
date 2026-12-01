import cv2,numpy as np
o=cv2.imread('velvet-mat.png');H=np.load('Hmat.npy');Hh,Ww=o.shape[:2]
hsv=cv2.cvtColor(o,cv2.COLOR_BGR2HSV)
line=((hsv[...,1]<90)&(hsv[...,2]>120)).astype(np.float32)
line=cv2.GaussianBlur(line,(0,0),1.2)
fill=cv2.imread('fill.png',0);bad=cv2.dilate(fill,np.ones((41,41),np.uint8))>0
Hi=np.linalg.inv(H)
# u,v range in view
cs=np.array([[0,200,1],[Ww,200,1],[0,Hh,1],[Ww,Hh,1]])@Hi.T;cs=cs[:,:2]/cs[:,2:]
print(cs.min(0),cs.max(0))
src=[];dst=[]
for u in range(int(cs[:,0].min())-1,int(cs[:,0].max())+2):
  for v in range(int(cs[:,1].min())-1,int(cs[:,1].max())+2):
    p=H@[u,v,1];x,y=p[:2]/p[2]
    if not(20<x<Ww-20 and 220<y<Hh-20) or bad[int(y),int(x)]: continue
    # local cross score: sample along both line directions
    du=H@[u+0.15,v,1];du=du[:2]/du[2]-[x,y];dv=H@[u,v+0.15,1];dv=dv[:2]/dv[2]-[x,y]
    best=(-1,0,0)
    for ox in np.arange(-6,6.5,0.5):
      for oy in np.arange(-6,6.5,0.5):
        c=np.array([x+ox,y+oy]);s=0
        for t in np.linspace(-1,1,9):
          for d in (du,dv):
            q=c+t*d;s+=cv2.getRectSubPix(line,(1,1),(float(q[0]),float(q[1])))[0,0]
        if s>best[0]: best=(s,ox,oy)
    if best[0]>10: src.append([u,v]);dst.append([x+best[1],y+best[2]])
src=np.float32(src);dst=np.float32(dst);print(len(src))
H2,inl=cv2.findHomography(src,dst,cv2.RANSAC,1.5)
def err(M):
  p=np.c_[src,np.ones(len(src))]@M.T;p=p[:,:2]/p[:,2:];return np.linalg.norm(p-dst,axis=1)
e1,e2=err(H),err(H2);print('old',np.median(e1),np.percentile(e1,90),'new',np.median(e2),np.percentile(e2,90),inl.sum())
np.save('Hmat2.npy',H2/H2[2,2])
