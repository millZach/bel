"""Athletic takeoffs with compliant landings. Stiffen neither the ground
nor the motors. The jump target rewards moderate height and a low jolt.
"""
import aerial
from air import *
def compliant(z,act,task='jump',phase=1.):
 m=evaluate(z,act,task,phase)
 a=m['launch'];b=m['land'];n,T=z.shape[:2];i=np.arange(n);t=np.arange(T)[None,:];j=np.maximum(0,a-1)
 h=z[:,:,0,2];u=up(z[:,:,1]);y=com(z)
 vz=np.einsum('ijk,k->ij',z[:,:,:,9],MASS)/MASS.sum()
 v=np.einsum('ijk,k->ij',z[:,:,:,8],MASS)/MASS.sum()
 # Average reaction over a 33 ms motor interval in body weights.
 # The separate replay checks peaks at 120 Hz.
 force=1.+np.diff(vz,axis=1)*30/9.81
 land=(t>=b[:,None]-1)&(t<b[:,None]+11)
 impact=np.clip(np.where(land[:,1:],force,0.).max(1),0.,20.)
 projected=np.where(land,y[:,:,2],3.).min(1)
 sink=np.clip(y[i,b,2]-projected,0.,.36)
 soft=np.exp(-.080*np.maximum(0.,impact-2.78)**2)
 decel=np.exp(-36.*(sink-.19)**2)
 distance=np.linalg.norm(y[:,:,:2]-y[:,:1,:2],axis=2).max(1)
 sway=np.abs(np.diff(v,axis=1)).max(1)
 support=np.minimum(1.,z[:,:,[4,9],13].sum(2));two=(z[:,:,[4,9],13].sum(2)>1)
 settle=(two[:,-14:].mean(1)+.24*support[:,-22:].mean(1))*.5
 earlier=(t<a[:,None]-1)&(t>2)
 rebound=(t>b[:,None]+1)&(t<b[:,None]+14)
 bounces=np.minimum(1.,np.sum((support<.5)&(earlier|rebound),1)/5.)
 # A stationary, two-foot standing takeoff. No contact times or joint angles are imposed.
 simultaneous=np.minimum(1.,np.where(t<a[:,None],two,False).astype(float).sum(1)*.33)
 paired=two[i,j].astype('f')+np.maximum(two[i,b],two[i,np.minimum(b+1,T-1)])
 feet=m['feet'];clean=feet&~m['body']
 actcost=np.mean(np.square(np.diff(act,axis=1)),axis=(1,2))
 gap=np.maximum(0.,m['gap']-.007)
 if task=='jump':
  height=np.clip(m['height'],0.,.65)
  reward=4.4*np.minimum(1.,height/.47)+1.14*np.exp(-24.*(m['height']-.49)**2)
  reward+=2.6*np.minimum(m['flight'],.60)+1.6*np.minimum(.52,m['clearance'])
  quality=np.clip((height-.11)*5.2,0.,1.)
  controlled=(1.15+.85*phase)*soft+.78*decel+.41*paired+.53*settle+.18*simultaneous
  controlled+=1.3*np.exp(-4.35*distance**2)+.4*np.exp(-.85*sway**2)+.32*u[i,b]
  controlled+=(1.6+phase)*m['stable']+m['end']*1.3+clean*1.27
  reward+=quality*(controlled-.85*bounces-.68*m['body'])
  reward-=1.48*np.minimum(1.4,distance)+3.*np.maximum(0.,m['height']-.68)+72*gap
  reward-=1.2*actcost+.17*np.square(np.minimum(2.,np.abs(m['rotation'])))
  m['score']=reward
 else:
  # Encourage a longer unsupported rotation and a compliant two-foot finish.
  ready=np.clip((m['rotation']-3.95)*1.7,0.,1.)*clean
  reward=ready*(1.45*soft+.72*decel+.28*paired+.39*settle+.21*np.clip(m['flight'],0,.93))
  reward-=.3*bounces+35.*gap+.5*actcost
  reward+=1.05*np.minimum(m['rotation'],5.68)
  m['score']+=reward
 m.update(impact=impact,sink=sink,bounces=bounces,bilateral=paired)
 return m
if __name__=='__main__':
 aerial.evaluate=compliant
 aerial.main()
