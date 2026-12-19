import numpy as np
rng=np.random.default_rng(2026)
A=['SSN','SSK','Gliders','Vessels']
# base, low, high  (order: SSN, SSK, Gliders, Vessels)
S={
'n':([1,1,12,2],[1,1,6,1],[1,1,24,4]),
'v':([6,4,.491,8],[4,3,.40,6],[8,5,.60,10]),
'd':([.5,.4,1,.6],[.4,.3,.8,.5],[.6,.5,1,.7]),
'T':([60,25,120,90],[40,15,90,60],[80,35,180,120]),
'Wenv':([2,2,2,4],[1,1,1,2],[4,4,4,6]),
'Wasw':([12,8,1,.5],[8,4,.5,.2],[16,12,2,1]),
'rho':([.9,.85,.7,.95],[.8,.75,.5,.9],[.95,.9,.85,.99]),
'kap':([.8,.7,.25,.15],[.6,.5,.1,.05],[.95,.9,.4,.3]),
'a':([.9,.8,.1,.15],[.8,.6,.05,.05],[1,.95,.3,.3]),
'kapC':([.9,.8,.35,.5],[.7,.6,.15,.3],[1,.95,.5,.8]),
'k':([1,.5,.3,3],[.7,.3,.15,2],[1.3,.8,.6,4]),
}
G={'S0':(5000,2500,10000),'AT':(5e5,3e5,7e5),'A1':(2e5,1.2e5,3e5),'A2':(1e5,6e4,1.5e5),'lam':(.5,.2,1.0)}
Treq=90
def base(): 
    p={k:np.array(v[0],float) for k,v in S.items()}; p.update({k:v[0] for k,v in G.items()}); return p
def model(p,w,cr=False):
    n,v,d,T=p['n'],p['v'],p['d'],p['T']
    p1=1-np.exp(-p['Wenv']*v*24*d*n*T/p['A1'])
    p2=1-np.exp(-p['Wasw']*v*24*d*n*T/p['A2'])
    p3=np.minimum(1,T/Treq)*p['rho']
    q=1-np.exp(-(p['S0']*p['k']/p['AT'])*T)
    p4=q*p['a']; r=q*(p['kapC'] if cr else p['kap'])
    P=np.stack([p1,p2,p3,p4],-1)
    return P,q,r,(P*w).sum(-1)-p['lam']*r
def ahp(M):
    M=np.array(M,float); e,V=np.linalg.eig(M); k=e.real.argmax(); w=np.abs(V[:,k].real); w/=w.sum(); l=e[k].real; return w,l,(l-4)/3/.9
PE=[[1,2,3,3],[1/2,1,2,2],[1/3,1/2,1,1],[1/3,1/2,1,1]]
CR=[[1,1/3,1,2],[3,1,3,3],[1,1/3,1,2],[1/2,1/3,1/2,1]]
EQ=np.ones((4,4))
W={}
for nm,M in(('peace',PE),('crisis',CR),('equal',EQ)):
    w,l,c=ahp(M); W[nm]=(w,M); print(nm,'w',w.round(3),'lmax',round(l,4),'CR',round(c,4))
b=base()
P,q,r,eu=model(b,W['peace'][0])
print('p matrix\n',P.round(3)); print('q',q.round(3),'r',r.round(3))
for nm in W:
    P,q,r,eu=model(b,W[nm][0],nm=='crisis'); print(nm,'gross',(P@W[nm][0]).round(3),'EU',eu.round(3))
# MC
N=20000
def draw(sz):
    d={}
    for k,(bs,lo,hi) in S.items():
        lo,bs,hi=map(np.array,(lo,bs,hi)); x=rng.triangular(lo-1e-9,bs,hi+1e-9,size=(sz,4)); d[k]=np.clip(x,lo,hi)
    for k,(bs,lo,hi) in G.items(): d[k]=rng.triangular(lo,bs,hi,size=sz)[:,None]
    return d
MCres={}
for nm,(w0,M) in W.items():
    d=draw(N); Mb=np.array(M,float); ws=np.zeros((N,4))
    for t in range(N):
        X=np.ones((4,4))
        for i in range(4):
            for j in range(i+1,4):
                X[i,j]=Mb[i,j]*np.exp(rng.uniform(-np.log(1.5),np.log(1.5))); X[j,i]=1/X[i,j]
        ws[t]=ahp(X)[0]
    cr=(nm=='crisis'); P,q,r,eu=model(d,ws[:,None,:],cr)
    first=np.bincount(eu.argmax(1),minlength=4)/N*100
    print(nm,'first%',first.round(1),'p5',np.percentile(eu,5,0).round(3),'med',np.median(eu,0).round(3),'p95',np.percentile(eu,95,0).round(3))
    MCres[nm]=(d,ws,eu)
    # tornado: spearman between param (as scalar via base-leader specific entries) and margin leader-runner
    order=np.argsort(model(b,w0,cr)[3])[::-1]; lead,run=order[0],order[1]
    marg=eu[:,lead]-eu[:,run]
    def rk(x): return np.argsort(np.argsort(x))
    out=[]
    for k in [x for x in S if x!=('kap' if cr else 'kapC')]:
        for i in (lead,run):
            x=d[k][:,i]; out.append((abs(np.corrcoef(rk(x),rk(marg))[0,1]),k+'_'+A[i],np.corrcoef(rk(x),rk(marg))[0,1]))
    for k in G: x=d[k][:,0]; out.append((abs(np.corrcoef(rk(x),rk(marg))[0,1]),k,np.corrcoef(rk(x),rk(marg))[0,1]))
    for j in range(4): x=ws[:,j]; out.append((abs(np.corrcoef(rk(x),rk(marg))[0,1]),'w%d'%(j+1),np.corrcoef(rk(x),rk(marg))[0,1]))
    out.sort(reverse=True); print(' lead',A[lead],'run',A[run],'marg>0 %',(marg>0).mean().round(3)); 
    for o in out[:8]: print('  ',o[1],round(o[2],3))
# OAT
print('OAT')
for nm in ('peace','crisis'):
    w0=W[nm][0]; cr=(nm=='crisis'); eb=model(b,w0,cr)[3]; lead=eb.argmax(); print(nm,'lead',A[lead],eb.round(3))
    flips=[]
    for k in [x for x in list(S)+list(G) if x!=('kap' if cr else 'kapC')]:
        for i in (range(4) if k in S else [0]):
            for side in (1,2):
                p=base()
                if k in S:
                    arr=p[k].copy(); arr[i]=S[k][side][i]; p[k]=arr
                else: p[k]=G[k][side]
                e=model(p,w0,cr)[3]
                if e.argmax()!=lead: flips.append((k,A[i] if k in S else '-', 'low' if side==1 else 'high', A[e.argmax()]))
    print(' flips',len(flips),flips)
# Indian sweep
print('S0 sweep')
for nm in ('peace','crisis','equal'):
    for s0 in [0,2500,5000,10000,20000,30000]:
        p=base(); p['S0']=s0; e=model(p,W[nm][0],nm=='crisis')[3]; print(nm,s0,e.round(3),A[e.argmax()])
    prev=None
    for s0 in np.arange(0,60001,100):
        p=base(); p['S0']=s0; l=model(p,W[nm][0],nm=='crisis')[3].argmax()
        if prev is not None and l!=prev: print('  flip at',s0,A[prev],'->',A[l])
        prev=l
# lambda crossovers
for nm in ('peace','crisis'):
    prev=None
    for lam in np.arange(0,2.001,.01):
        p=base(); p['lam']=lam; l=model(p,W[nm][0],nm=='crisis')[3].argmax()
        if prev is not None and l!=prev: print(nm,'lam flip',round(lam,2),A[prev],'->',A[l])
        prev=l
# leave one function out
w0=W['peace'][0]
for j in range(4):
    w=w0.copy(); w[j]=0; w/=w.sum(); print('drop F%d'%(j+1),model(b,w)[3].round(3))
# glider derived speed and beta
print('glider km/day',6479/550,'kn',6479/(550*24),'profiles/glider-day',3400/550)
x=rng.beta(1.5,8.5,200000); print('beta mean',1.5/10,'5-95',np.percentile(x,[5,95]).round(3))
print('weighted r mix',(r[0]*1+r[1]*3+r[2]*1+r[3]*4)/9)
