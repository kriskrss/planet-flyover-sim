import json,sys,numpy as np
from PIL import Image,ImageDraw
r=json.load(open(sys.argv[1]))["data"]; v=np.array([[float(y) for y in x[1:8]] for x in r]); ep,a,e,i,om,w,M=v.T
i,om,w,M=map(np.radians,(i,om,w,M)); JD=2461398.5
M=M+0.01720209895*a**-1.5*(JD-ep); E=M.copy()
for _ in range(12): E-= (E-e*np.sin(E)-M)/(1-e*np.cos(E))
x,y=a*(np.cos(E)-e),a*np.sqrt(1-e*e)*np.sin(E)
c,s=np.cos,np.sin
X=x*(c(om)*c(w)-s(om)*s(w)*c(i))-y*(c(om)*s(w)+s(om)*c(w)*c(i))
Y=x*(s(om)*c(w)+c(om)*s(w)*c(i))-y*(s(om)*s(w)-c(om)*c(w)*c(i))
Z=x*s(w)*s(i)+y*c(w)*s(i)
T=(JD-2451545)/36525; LJ=np.radians(34.39644+3034.74612775*T); pj=np.radians(14.72847983+.21252668*T); ej=.04838624
m=LJ-pj; q=m
for _ in range(12): q=m+ej*np.sin(q)
nu=2*np.arctan2(np.sqrt(1+ej)*np.sin(q/2),np.sqrt(1-ej)*np.cos(q/2)); rj=5.2029*(1-ej*np.cos(q)); th=nu+pj
R=lambda X,Y:(X*c(th)+Y*s(th),-X*s(th)+Y*c(th)); X,Y=R(X,Y)
d=np.degrees(np.arctan2(Y,X)); L=d>0
print("jup r",rj,"lead",L.sum(),"trail",(~L).sum()); print("height au p50/90/99",np.percentile(abs(Z),[50,90,99])); print("lead angle 5-95%",np.percentile(d[L],[5,50,95]),"trail",np.percentile(d[~L],[5,50,95]))
im=np.zeros((1500,1100,3)); k=80
def put(px,py,m,col):
    px=np.round(px).astype(int);py=np.round(py).astype(int);o=(px>=0)&(px<1100)&(py>=0)&(py<1500)&m; np.add.at(im,(py[o],px[o]),np.array(col)*.5)
for m,col in((L,(255,190,90)),(~L,(110,180,255))): put(550-Y*k,550-X*k,m,col); put(550-Y*k,1270-Z*k,m,col)
g=Image.fromarray(im.clip(0,255).astype("uint8")); D=ImageDraw.Draw(g)
for yy in(550,1270): D.ellipse((542,yy-8,558,yy+8),fill=(255,240,200))
D.ellipse((543,550-rj*k-7,557,550-rj*k+7),fill=(255,120,80)); D.text((565,550-rj*k-6),"Jupiter"); D.text((20,20),"From above, Dec 24 2026"); D.text((20,1120),"From the side")
g.save(sys.argv[2])
