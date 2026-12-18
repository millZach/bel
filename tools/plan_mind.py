from choose_view import *
path='takes/push-walking.npz'
f=dict(np.load(path));push=int(np.flatnonzero(np.linalg.norm(f['impulse'],axis=1))[0])
# Hold immediately after the impulse, so the model can see the changed sensors.
shots=segment(path,1,None,yaw=64.,end_yaw=23.,elev=5.5,height=2.46,ahead=.061,dist=5.95,sigma=9)
a=dict(shots=shots,decision=push+1,push=push,source=path,controller=str(f['policy']),fps=30,
       cut='At impact hold the resulting state to show the next motor decision.')
Path('plans/original.json').write_text(json.dumps(a,indent=1)+'\n')
print('DENSE',len(shots),'frames','push',push)
