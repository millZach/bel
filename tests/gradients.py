from learning import *
rng=np.random.default_rng(318)
for ta,tb in [(0,0),(0,1),(1,0),(1,1)]:
 a=rng.normal(size=(13,10)if ta else (10,13)).astype('f')
 b=rng.normal(size=(9,13)if tb else(13,9)).astype('f')
 assert np.allclose(mm(a,b,ta,tb),(a.T if ta else a)@(b.T if tb else b),atol=3e-6)
X=rng.uniform(-1,1,(16,128)).astype('f')
assert np.array_equal(X,flip(flip(X)))
p=Net([128,48,32,21],112,.5,True)
y=p.call(X,True)
assert np.allclose(p.call(flip(X)),turn(y),atol=1.e-6)
g=rng.standard_normal(y.shape,dtype='f')
c=p.grads(g)
for i,var in enumerate(p.p):
 ind=np.unravel_index(abs(c[i]).argmax(),c[i].shape)
 t=var[ind].copy();h=.001
 var[ind]=t+h;dif=p.call(X)
 var[ind]=t-h;dif-=p.call(X)
 var[ind]=t;est=np.sum(dif*g)/(2*h)
 print(i,'numeric',est,'gradient',c[i][ind])
 assert abs(est-c[i][ind])<.003
adv,ret=gae(np.array([[1.],[2.],[4.]],'f'),np.array([[False],[True],[False]]),np.zeros((3,1)),np.zeros(1),1.,1.)
assert np.array_equal(ret[:,0],[3.,2.,4.])
print('Matrix products, reflection, GAE boundaries and derivatives passed')
