"""Targeted native checks for the gated policy, masking and floor material."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from body import HULL,Batch,config,rest
from learning import flip,turn,load
from memory import Actor,SequenceAgent
from env import sense,command

def gradients(carry):
    rng=np.random.default_rng(829)
    a=Actor(125,6,carry)
    a.cell.p[-1][:]=rng.normal(0.,.11,a.cell.p[-1].shape)
    x=rng.normal(0.,.4,(7,4,128)).astype('f')
    h0=rng.normal(0.,.24,(2,4,6)).astype('f')
    cut=rng.random((7,4))<.21
    cut[3,0]=True
    d=rng.normal(0.,.3,(7,4,21)).astype('f')
    y,last=a.sequence(x,h0,cut,True)
    grads=a.gradients(d)
    h=h0.copy();steps=[]
    for v,m in zip(x,cut):
        out,h=a.step(v,h);steps.append(out)
        h[:,m]=0.
    assert np.allclose(y,steps,atol=2.e-6) and np.allclose(h,last,atol=2.e-6)
    # The previous attempt must have no influence after a reset.
    changed=x.copy();changed[:4,0]*=-2.41
    other,_=a.sequence(changed,h0,cut)
    assert np.array_equal(y[4:,0],other[4:,0])
    blank,_=a.step(x[0],h0,True)
    cold,_=a.step(x[0],a.initial(4))
    assert np.array_equal(blank,cold)
    out,h=a.step(x[0],h0)
    mirror,hm=a.step(flip(x[0]),h0[::-1])
    assert np.allclose(out,turn(mirror),atol=1.e-6) and np.allclose(h,hm[::-1],atol=1.e-6)
    assert bool(np.max(abs(out-blank))>1.e-6)==carry
    # Finite directional differences in each matrix including recurrent
    # connections. Exercise the loss both before and after a cut.
    errors=[]
    for family,gs in zip((a.base.p,a.cell.p),grads):
        for weight,grad in zip(family,gs):
            axis=rng.normal(size=weight.shape).astype('f')
            axis/=np.linalg.norm(axis)
            orig=weight.copy()
            def loss(eps):
                weight[:]=orig+eps*axis
                return np.sum(a.sequence(x,h0,cut)[0].astype('d')*d)
            pred=np.sum(grad*axis)
            diff=(loss(.004)-loss(-.004))/.008
            weight[:]=orig
            assert np.isclose(pred,diff,rtol=.004,atol=.00015),(weight.shape,pred,diff)
            errors.append(abs(pred-diff))
    print('PASS gradient, reset boundaries, step vs sequence, reflection',carry,max(errors))

def restore():
    a=SequenceAgent(7,16,True);rng=np.random.default_rng(5)
    a.a.cell.p[-1][:]=rng.normal(0.,.1,(16,21))
    x=rng.standard_normal((16,128),dtype='f');state=a.a.initial(16)
    with TemporaryDirectory() as folder:
        path=Path(folder)/'trace.npz';a.save(path,40,2000,.24,.4)
        saved=load(path);assert isinstance(saved,Actor)
        assert all(np.array_equal(v,w) for v,w in zip(saved.step(x,state),a.a.step(x,state)))
    print('PASS memory round trip')
def grip():
    assert HULL=='grip'
    n=3;c=config(n);q=rest(n)
    with Batch(n,1,16,5) as b:
        b.reset(c,q)
        for t in range(28):
            if t==10:b.traction(np.array([.91,.91,.004],'f'))
            kick=np.zeros((n,3),'f')
            if t==10:kick[:,0]=12.
            z=b.advance(q,kick)
            assert np.array_equal(z[0],z[1])
            if t<10:assert np.array_equal(z[0],z[2])
        assert abs(z[0,:,:3]-z[2,:,:3]).max()>.005
        try:b.traction(np.array([.1,-.1,0.],'f'))
        except ValueError:pass
        else:raise AssertionError('accepted invalid friction')
        b.reset(c,q,np.array([0,0,1],bool));assert np.array_equal(b.floor_friction,c[:,0])
    print('PASS matched commands, mid-stride friction, local reset')
if __name__=='__main__':
    gradients(True);gradients(False);restore();grip()
