"""Arm drive as a learned part of the original 128-96-80-21 policy.

Use a posture loss on the outputs while fitting PPO. It rewards opposition
between the advancing thigh and upper arm, a flexed elbow, and repeatable
foot clearance. It never acts on the body. Inference requires only the saved
network, the same clock and the same clamped servo interface as dash.
"""
from dash import *
from learning import Agent
servo=sprint.cmd
class Form(Agent):
 def regularize(self,x,mu):
  # A gradient of a training-only penalty, expressed in normalized
  # commands. Use the current hip geometry and velocities. No joint
  # trajectories, time curves or example images enter this loss.
  m=np.zeros_like(mu)
  pace=np.clip((x[:,0]-.62)*.57,.0,1.)
  sport=.15+.85*pace
  h=BASE+x[:,28:49]*SCALE
  vel=x[:,49:70]/.22
  rel=(h[:,12]-h[:,3])+.055*(vel[:,12]-vel[:,3])
  drive=np.tanh(1.11*rel)
  strength=.26+.74*pace
  for j,k in ((3,1.),(12,-1.)):
   # A high rear elbow and a short forward hand path. The flexion band
   # is wider when recovering, and the running arms stay off the chest.
   ext=k*drive
   shoulder=.19+(.43+.61*sport)*ext
   elbow=-.49-sport*(.93-.315*ext)
   outward=k*(.24+.072*pace+.08*np.maximum(0.,-ext))
   for col,target,gain,tolerance in ((j+6,shoulder,.26,.115),(j+7,outward,.10,.105),(j+8,elbow,.34,.103)):
    err=BASE[col]+sprint.SPEED_SCALE[col]*mu[:,col]-target
    e=err-np.clip(err,-tolerance,tolerance)
    m[:,col]=gain*strength*np.clip(e/sprint.SPEED_SCALE[col],-1.7,1.7)
  return m

def sprint_form(z,o,r,last,change,u):
 score,done=reward(z,o,r,last,change,u)
 v=o[:,0];fast=np.clip((v-.8)*.83,0.,1.)
 # Reward measured form on the moving robot. The exposed objectives
 # are intentionally ranges and relations, never limb targets on playback.
 q=BASE+o[:,28:49]*SCALE
 arm=q[:,9]-q[:,18];leg=q[:,12]-q[:,3]
 stride=(z[:,9,1]-z[:,4,1]);wrist=o[:,107]-o[:,125]
 matched=np.exp(-1.05*np.square(arm-1.74*leg))
 hands=np.exp(-.55*np.square(wrist-1.74*stride))
 bent=np.exp(-2.61*np.square(q[:,[11,20]]+1.37)).mean(1)
 lift=np.maximum(0.,z[:,[4,9],2]-.202)
 rear=z[:,[4,9],1]-z[:,0:1,1]
 # Let the heel fold up behind the pelvis, and let the recovering knee
 # travel forward. Which motor actions achieve it remains the actor's job.
 free=(z[:,[4,9],13]<.5)
 fold=np.sum(free*np.clip((rear+.09)*4.7,0.,1.)*np.clip((lift-.06)/.31,0.,1.),1)
 knee=np.clip((z[:,[3,8],2]-.675)/.17,0.,1.)
 kneeup=np.max(knee*free,1)
 torso=np.exp(-34.*np.square(o[:,10]+.185)-16.*np.square(o[:,9]))
 head=np.exp(-17.*np.square(o[:,21]))
 heel=np.max(np.clip((lift-.165)*5.,0.,1.),1)
 penalty=.74*np.sum(np.square(np.maximum(0.,lift-.57)),1)
 score+=.1*fast*(.87*matched+.58*hands+1.06*bent+.73*torso+.23*head+1.27*fold+.55*kneeup+.42*heel-penalty)
 return score.astype('f'),done
class Athlete(School):
 def reset(self,mask):
  super().reset(mask)
  count=mask.sum()
  if count:
   u=min(1.,1.4*self.level)
   self.cap[mask]=self.rng.uniform(2.43+.28*u,3.39+.71*u,count)
   self.slope[mask]=self.rng.uniform(.92,1.43,count)

def diagnostics(q):
 stats=tempo.quality(q);z=q['state'][96:]
 o,r=sense(z,q['desired'][96:],0.,0.)
 a=np.degrees(BASE+o[:,28:49]*SCALE)
 # Extremes of the steady rhythm, without the first few acceleration steps.
 el=-a[:,[11,20]];sh=a[:,[9,18]]
 leg=a[:,12]-a[:,3];arm=a[:,9]-a[:,18]
 match=np.corrcoef(leg,arm)[0,1]
 intervals=z[:,[4,9],13].sum(1)
 fp=r[:,12:14]-z[:,0:1,2]
 stats.update(knee_p95=float(np.percentile(a[:,[6,15]],95)),
  knee_rise_m=float(np.percentile(z[:,[3,8],2],95)),
  elbow_p05=float(np.percentile(el,5)),elbow_p95=float(np.percentile(el,95)),
  shoulder_arc=float(np.percentile(sh,97)-np.percentile(sh,3)),
  upper_correlation=float(match),rear_lift=float(np.percentile(z[:,[4,9],2]-.1924,97)),
  hand_p95=float(np.percentile(fp,95)),hand_p05=float(np.percentile(fp,5)),
  pelvis_bob_m=float(np.percentile(z[:,0,2],95)-np.percentile(z[:,0,2],5)),
  double_support=float(np.mean(intervals>1)))
 return stats
def merit(q):
 m=sprint.assess(q);s=diagnostics(q);v=float(-q['info'][-114:,4].mean())
 lean=np.exp(-((s['forward_lean_deg']-11.)/7.)**2)
 elbow=np.exp(-((s['elbow_bend_deg']-80.)/18.)**2)
 drive=np.exp(-((s['shoulder_arc']-93.)/30.)**2)
 knee=np.exp(-((s['knee_p95']-108.)/24.)**2)
 heel=np.exp(-((s['rear_lift']-.39)/.16)**2)
 arm=np.clip(s['upper_correlation'],0.,1.)
 rating=m['upright']*(1.2*v+2.1*m['success']+lean+1.28*elbow+drive+.68*knee+.49*heel+.62*arm-.21*m['lateral'])
 return [m['upright'],v,m['success'],s['elbow_bend_deg'],s['shoulder_arc'],s['forward_lean_deg'],s['knee_p95'],s['rear_lift'],rating]
def validation(actor,stage=1.):
 b=race(actor,n=16,seconds=8.6,pace=np.linspace(2.60,3.88,16))
 return np.mean([merit(rollout.episode(b,i))for i in range(16)],axis=0)
def register():
 sprint.observe=observe;sprint.freq=freq;sprint.fitness=sprint_form
 train.Walk=Athlete;train.validate=validation;train.Agent=Form
 train.valid_columns='upright speed passed elbow arc lean knee heel score'
 train.rating=lambda r:r[-1]+.5*r[0]+.5*r[2]
if __name__=='__main__':
 register()
 train.main()
