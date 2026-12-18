"""Cut a continuous track-start trial. All movements of the 12 rigid links
come directly from replay. The fingers and wrist mounts are cosmetic.
"""
from highspeed import archive,sha,head_center,smooth,track,safe,com
import argparse,json
from pathlib import Path
import numpy as np

def ease(x):
    u=np.clip(x,0.,1.)
    return u*u*(3.-2.*u)

def make(path,label,mounts,grip=.21):
    choices=json.loads(Path(mounts).read_text())
    fit=min(choices,key=lambda r:abs(r['grip']-grip))
    race=np.array([11.,-3.,-9.])
    with np.load(path) as f:
        hold=int(f['hold']);assert not f['impulse'].any()
        assert (f['mode'][:hold+1]==5).all() and (f['mode'][hold+1:]==0).all()
    saved='takes/'+label+'-120.npz'
    z=archive(path,saved);k=4*hold
    dist=com(z)[k,1]-com(z)[:,1]
    root=z[:,0,:3];head=head_center(z)
    center=smooth(.53*root+.27*head+.1*z[:,4,:3]+.1*z[:,9,:3],15)
    # Close the cosmetic fingers as the free forearms move away from support.
    # No part of this is visible to the controller, solver or scoring code.
    clear=z[:,[6,11],2].min(1)
    free=ease((clear-clear[k]-.009)/.38)
    free[:k+1]=0.
    free=np.maximum.accumulate(free)
    shots=[];cuts=[];tick=0
    def camera(tag,length,rate,start,end,distance,height,elev,lead,offset):
        nonlocal tick
        cams=track(z,yaw=start,height=height,dist=distance,elev=elev,ahead=lead,sigma=17)
        idx=tick+np.arange(length)*rate
        assert idx[-1]<len(z)
        angles=start+(end-start)*ease(np.linspace(0.,1.,length))
        cuts.append(dict(tag=tag,start=len(shots),tick=tick,length=length,stride=rate))
        part=[]
        for t,theta in zip(idx,angles):
            j=int(t);val=np.deg2rad(theta)
            right=np.array([np.cos(val),-np.sin(val),0.])
            cam=cams[j]
            rise=float(ease((j-k+26.)/134.))
            focus=center[j].copy()
            focus[1]-=lead*(.62+.38*rise)
            focus[2]=.443+.491*rise
            focus+=(.73+.27*rise)*offset*right
            cam.update(yaw=float(theta),focus=focus.tolist(),height=height-.94*(1.-rise),
                       elevation=elev+1.75*(1.-rise))
            w=float(free[j]);glove=fit['grip']+(.87-fit['grip'])*w
            mount={s:((1.-w)*np.array(fit['wrist'][s])+w*race).tolist()for s in 'RL'}
            a=max(k,j-120)
            speed=120.*(dist[j]-dist[a])/max(j-a,1) if j>k else 0.
            part.append(dict(tag=tag,index=j,source=saved,camera=cam,pan=.07,
                long_course=True,rate=rate,physical_hz=120,wrist=mount,grip=glove,
                speed_mps=float(speed),distance_m=float(dist[j]),elapsed_s=(j-k)/120.))
        print(tag,safe(part,(.075,.092,.078,.109),sigma=6.))
        shots.extend(part);tick+=length*rate
    camera('set',85,4,54.,77.,4.95,2.30,3.7,.091,-.31)
    camera('acceleration',63,4,27.,48.,5.75,2.32,5.1,.112,-.31)
    camera('stride',99,1,72.,83.,5.58,2.23,3.8,.124,-.245)
    camera('run',61,4,44.,67.,5.74,2.28,4.2,.097,-.265)
    plan=dict(title='Track start',fps=30,hold=hold,source=path,source_sha256=sha(path),
        recording=saved,replay_sha256=sha(saved),shots=shots,cuts=cuts,
        hand_fit=fit,running_mount=race.tolist(),cosmetic='Grip and wrist follow measured forearm clearance')
    out=Path('plans')/(label+'.json')
    out.write_text(json.dumps(plan,indent=1)+'\n')
    print('PLAN',out,len(shots),'frames, distance',shots[-1]['distance_m'],'speed',shots[-1]['speed_mps'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('label')
    p.add_argument('--mounts',default='checks/glove-mounts.json');p.add_argument('--grip',type=float,default=.21)
    make(**vars(p.parse_args()))
