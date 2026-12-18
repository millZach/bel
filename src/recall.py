"""A separate delayed-turn test of the gated cell.

Supervise only a one-bit direction cue. The pretrained navigation controller
is frozen throughout. Its 21 learned outputs drive the actual motors.
No step sequence, target limb angles or target body transforms are provided.
"""
from pathlib import Path
import argparse,json
import numpy as np
from memory import Cell

def patterns(signs,length,onset,duration):
    t=np.arange(length)[:,None]
    signal=(t>=onset[None,:])&(t<(onset+duration)[None,:])
    x=np.zeros((length,len(signs),128),'f')
    # Only the signed cue is observable. All inputs are zero once it ends.
    x[:,:,0]=signal*signs[None,:]
    return x

def fit(folder,seed=2719,updates=240,width=16):
    d=Path(folder);d.mkdir(exist_ok=False,parents=True)
    rng=np.random.default_rng(seed)
    cell=Cell(width,seed)
    rows=[];history=[]
    n=16
    for j in range(1,updates+1):
        # Short prompts, then blank intervals of increasing duration.
        length=18+int(131*min(1.,j/(.85*updates)))
        signs=np.tile(np.array([1.,-1.],'f'),n//2)
        rng.shuffle(signs)
        at=rng.integers(0,5,n);hold=rng.integers(4,10,n)
        x=patterns(signs,length,at,hold)
        h0=np.zeros((n,width),'f')
        cut=np.zeros((length,n),bool)
        raw,_=cell.sequence(x,h0,cut,True,True)
        mask=np.arange(length)[:,None]>=(at+hold)[None,:]
        # Supervise recall during the silent interval. No motion labels.
        error=raw[:,:,0]-signs
        loss=np.sum(np.square(error)*mask)/mask.sum()
        delta=np.zeros_like(raw);delta[:,:,0]=error*mask/mask.sum()
        norm=cell.apply(cell.grads(delta),.008 if j<150 else .0025)
        rows.append((j,length,float(loss),float((raw[-1,:,0]*signs>.5).mean()),norm))
        # Log all prompts, outputs and cell values of this isolated exercise.
        history.append((x[:,:,0].copy(),raw[:,:,0].copy(),cell.tape[3].copy(),signs.copy()))
        if j==1 or j%20==0:print('recall',np.round(rows[-1],6),flush=True)
        if j in (1,20,60,120,updates):
            np.savez(d/f'{j:04}.npz',width=width,seed=seed,updates=j,**cell.dump('g'))
    starts=np.cumsum([0]+[len(h[0])for h in history])
    np.savez_compressed(d/'learning.npz',cue=np.concatenate([h[0]for h in history]),
        prediction=np.concatenate([h[1]for h in history]),hidden=np.concatenate([h[2]for h in history]),
        labels=np.stack([h[3]for h in history]),offset=starts)
    (d/'history.csv').write_text('update,length,mse,readout,gradient\n'+
        '\n'.join(','.join(map(str,row))for row in rows)+'\n')
    (d/'settings.json').write_text(json.dumps(dict(seed=seed,width=width,updates=updates,
        trials=n,method='Supervised direction recall. Motion controller unchanged.'),indent=2)+'\n')

def load_cell(path):
    with np.load(path)as f:
        cell=Cell(int(f['width']),0);cell.restore('g',f,False)
    return cell

def stream(cell,cues,erase_at=None):
    m=len(cues[0]);state=np.zeros((m,cell.width),'f')
    scores=[];trace=[]
    W,U,b,V=cell.p
    for j,x in enumerate(cues):
        if j==erase_at:state.fill(0.)
        state,_,_=cell.advance(x@W+b,state)
        scores.append((state@V)[:,0]);trace.append(state.copy())
    return np.stack(scores),np.stack(trace)

def steer(cell,symbol,delay,erase=False,angle=1.19):
    # Silent interval measured from the last cue sample. A separate GO
    # signal enables steering after the delay. No direction is supplied at GO.
    n=len(symbol);onset=9;duration=6;last=onset+duration
    go=last+round(delay*30)
    length=go+177
    cue=patterns(symbol,length,np.full(n,onset),np.full(n,duration))
    score,trace=stream(cell,cue,last if erase else None)
    assert not np.any(cue[last:]) and go>=last
    t=np.clip((np.arange(length)-go)/100.,0.,1.)
    # A continuous rate-limited request feeds the existing steering interface.
    # Never retain a previous output in a latch or retrieve the label at GO.
    heading=(angle*np.clip(score,-1.,1.)*(t*t*(3.-2.*t))[:,None]).astype('f')
    return go,heading,cue[:,:,0],score,trace

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder')
    p.add_argument('--seed',type=int,default=2719);p.add_argument('--updates',type=int,default=240)
    p.add_argument('--width',type=int,default=16)
    fit(**vars(p.parse_args()))
