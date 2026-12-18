"""Choose purely cosmetic wrist mounts from actual fitted glove surfaces.
Use a single pair of offsets through the stationary hold. Apply no changes
to learned joints, body transforms, contact flags, clock or camera position.
"""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from scipy.optimize import minimize

def fit(src,dest):
    f=np.load(src);choices=[]
    for i in range(9):
        grip=float(f['g'+str(i)])
        total=grip*.25;mounts={}
        for side,s in (('R',-1),('L',1)):
            w=f[side]
            points=[]
            for j in range(6):
                xyz=f[side+str(i)+'_'+str(j)]
                points.append(xyz[ConvexHull(xyz).vertices])
            def test(x):
                m=Rotation.from_euler('ZXY',x*[s,1.,s],degrees=True).as_matrix()
                n=w[2,:3]@m
                return np.array([1.85*((v@n).min()+w[2,3])for v in points])
            def err(x):
                z=test(x)
                bend=np.sum(((x-[14.,0.,-6.])/[48.,32.,34.])**2)
                # Find broad, low support on more than one finger. Keep
                # the fitted thumb and palm clear of the track.
                return (.22*bend+5.*(z.min()-.1)**2+.061*np.mean(np.sort(z[:4])[:3]**2)
                    +.08*max(0.,1.4-min(z[4:]))**2)
            best=min((minimize(err,np.array(x),method='Powell',
                bounds=[(-74,78),(-45,58),(-48,50)],options={'ftol':.0001,'maxiter':25})
                for x in ([12,0,-6],[-28,-9,-2],[37,22,17])),key=lambda r:r.fun)
            mounts[side]=np.round(best.x,3).tolist()
            total+=float(best.fun)
            print(side,grip,round(float(best.fun),3),np.round(best.x,2),np.round(test(best.x),1))
        choices.append(dict(grip=grip,wrist=mounts,cost=total))
    choices.sort(key=lambda x:x['cost'])
    Path(dest).write_text(json.dumps(choices,indent=2)+'\n')
    print('SET',choices[0])
if __name__=='__main__':fit(*sys.argv[1:])
