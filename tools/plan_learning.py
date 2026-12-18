"""First Light training documentary. Each camera cut references one
recording. A test or a checkpoint replay is never described as a training trial.
"""
from coverage import *
import hashlib
def plan(recovery='checks/shell-first/rise03-0240-15/000.npz',save='plans/learning.json'):
 shots=[];cuts=[]
 def cut(name,src,start,stop,**camera):
  section=visual(src,start,stop,**camera)
  for shot in section:shot['tag']=name
  cuts.append(dict(start=len(shots),length=len(section),tag=name,source=src,index=start,
       sha256=hashlib.sha256(Path(src).read_bytes()).hexdigest()))
  shots.extend(section)
 # A camera facing diagonally into the lane provides room beside the actor
 # for the title. All falls, exploratory noise and recoveries come from the data.
 cut('passive','takes/unpowered.npz',0,66,yaw=48,end_yaw=59,elev=7.,offset=-.44,roll=True,height=2.32)
 cut('explore','takes/untrained.npz',28,121,yaw=32,end_yaw=39,roll=True,height=2.31,offset=-.42,elev=6.5)
 cut('try','takes/train/walk-first.npz',0,40,yaw=72,end_yaw=78,roll=True,height=2.37,offset=-.32)
 cut('slide','takes/walk-0080.npz',14,93,yaw=73,kind='boots',height=1.04,dist=3.25,elev=4.,offset=-.31)
 cut('steps','takes/walk-0120.npz',0,102,yaw=67,end_yaw=44,height=2.31,elev=4.,offset=-.39)
 cut('close','takes/walk-free.npz',8,65,yaw=18,kind='face',height=.719,dist=2.60,elev=3.,offset=-.20)
 cut('boots','takes/walk-free.npz',65,121,yaw=65,kind='boots',height=1.14,dist=3.35,elev=2.9,offset=-.32)
 cut('walk','takes/walk-free.npz',121,257,yaw=42,end_yaw=79,height=2.21,dist=5.65,elev=3.,offset=-.34)
 cut('push','takes/push-walking.npz',17,145,yaw=23,end_yaw=36,elev=6.4,height=2.34,offset=-.44)
 cut('training-rise','checks/first-rise-training.npz',0,93,yaw=66,end_yaw=73,elev=8.5,roll=True,offset=-.30,height=2.39)
 cut('return',recovery,10,287,yaw=58,end_yaw=73,elev=7.,roll=True,height=2.35,offset=-.36)
 result=dict(title='Learning to walk',fps=30,cuts=cuts,shots=shots)
 Path(save).write_text(json.dumps(result,indent=1)+'\n')
 print('DRAW',len(shots),'frames',len(shots)/30.,'s')
 print('CUTS',[(i['tag'],i['start'])for i in cuts])
if __name__=='__main__':plan(*sys.argv[1:])
