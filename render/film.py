"""Batch renderer for a set of takes. CPU-only validation uses the same draw call."""
import os,sys,math,csv,time,argparse,json,hashlib
from pathlib import Path
import bpy,numpy as np
sys.path.insert(0,str(Path('render').resolve()))
from rig import Actor,U,V
from studio import Studio
def select_device():
 pref=bpy.context.preferences.addons['cycles'].preferences
 pref.compute_device_type='OPTIX';pref.get_devices()
 for dev in pref.devices:dev.use=dev.type=='OPTIX'
 gpu=[dev.name for dev in pref.devices if dev.use]
 if not gpu:raise RuntimeError('No compatible GPU. CPU fallback disabled.')
 print('DEVICE',gpu,flush=True)
def quality(s,w,h,samples,final):
 s.render.engine='CYCLES';s.render.fps=30;s.render.fps_base=1;s.render.use_persistent_data=True
 s.render.resolution_x=w;s.render.resolution_y=h;s.render.resolution_percentage=100
 s.render.pixel_aspect_x=1;s.render.pixel_aspect_y=1
 s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.image_settings.color_depth='8'
 s.render.image_settings.compression=19;s.render.use_motion_blur=False;s.render.use_border=False;s.render.film_transparent=False
 s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast';s.view_settings.exposure=-.23
 cy=s.cycles;cy.device='GPU';cy.samples=samples
 cy.use_adaptive_sampling=False;cy.use_denoising=True;cy.denoiser='OPTIX';cy.denoising_use_gpu=True
 cy.max_bounces=9 if final else 5;cy.diffuse_bounces=3 if final else 2
 cy.glossy_bounces=5 if final else 3;cy.transmission_bounces=8 if final else 6
 cy.sample_clamp_indirect=2.5;cy.filter_width=1.05;cy.use_animated_seed=False
 print('MODE',w,h,samples,cy.denoiser,flush=True)
def tracked(z,i,yaw=53.,advance=.104):
 r=18;offset=np.arange(-r,r+1);w=np.exp(-.5*(offset/8.)**2);w/=w.sum()
 ids=np.clip(i+offset,0,len(z)-1)
 anchor=np.sum(z[ids,0,:3]*w[:,None],axis=0);anchor[2]=0
 aim=anchor.copy();aim[1]-=advance;aim[2]=.926
 return dict(focus=aim.tolist(),anchor=anchor.tolist(),yaw=yaw)
def main(validate=False):
 p=argparse.ArgumentParser()
 p.add_argument('dest');p.add_argument('--source');p.add_argument('--take')
 p.add_argument('--w',type=int,default=896);p.add_argument('--h',type=int,default=504)
 p.add_argument('--frames',type=int,nargs='+');p.add_argument('--begin',type=int,default=0)
 p.add_argument('--end',type=int,default=10**8);p.add_argument('--every',type=int,default=1)
 p.add_argument('--samples',type=int,default=16);p.add_argument('--final',action='store_true')
 p.add_argument('--yaw',type=float,default=53.);p.add_argument('--grip',type=float,default=.87)
 p.add_argument('--check-arms',action='store_true')
 p.add_argument('--no-marks',action='store_true');p.add_argument('--seconds',type=float,default=0)
 args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
 dest=Path(args.dest);dest.mkdir(exist_ok=True,parents=True)
 if not dest.resolve().is_relative_to(Path.cwd()):raise ValueError('output path')
 if not validate:select_device()
 start=time.monotonic();datasets={};terrain={}
 if args.source:
  with np.load(args.source)as clip:z=clip['state']
  datasets[args.source]=z
  with np.load(args.source)as clip:
   if 'terrain'in clip:terrain[args.source]=clip['terrain']
  shots=[dict(index=i,source=args.source,camera=tracked(z,i,args.yaw))for i in range(len(z))]
 else:shots=json.loads(Path(args.take).read_text())['shots']
 ids=args.frames or list(range(args.begin,min(args.end,len(shots)),args.every))
 def path(i):return dest/f'frame_{i:05d}.png'
 if not validate:ids=[i for i in ids if not path(i).is_file()]
 if not ids:print('COMPLETE no frames needed');return
 a=Actor();studio=Studio(a,not args.no_marks,any(q.get('long_course',False)for q in shots));scene=a.scene
 if not validate:quality(scene,args.w,args.h,args.samples,args.final)
 outname=('validation' if validate else 'render')+f'-{ids[0]:05d}-{int(time.time())}.jsonl'
 reach=None
 f=(dest/outname).open('w',buffering=1)
 for i in ids:
  shot=shots[i];src=shot['source'];j=shot['index']
  if src not in datasets:
   with np.load(src)as clip:
    datasets[src]=clip['state']
    if 'terrain' in clip:terrain[src]=clip['terrain']
  studio.deck.use(terrain.get(src))
  z=datasets[src];t0=time.monotonic()
  a.pose(z[j],shot.get('grip',args.grip),wrist=shot.get('wrist',(11,-3,4)))
  studio.view(aspect=args.w/args.h,**shot['camera'])
  report=dict(frame=i,source=src,index=j,marks=studio.markers(args.w/args.h))
  report.update(a.measurements(z[j]),limits=studio.limits(args.w/args.h).tolist())
  if args.check_arms:
   if reach is None:
    from contact import Reach
    reach=Reach(a)
   report.update(reach.overlaps())
  if not validate:
   target=path(i);tmp=target.with_suffix('.part.png')
   scene.render.filepath=str(tmp.resolve());bpy.ops.render.render(write_still=True)
   os.replace(tmp,target);report['sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
   report['duration']=round(time.monotonic()-t0,5)
  f.write(json.dumps(report,default=float)+'\n')
  print('DRAW',i,'index',j,'sec',round(time.monotonic()-t0,3),'edges',np.round(report.get('limits',[]),3),'low',report.get('minpart',''),report.get('floor',''),flush=True)
  if args.seconds and time.monotonic()-start>=args.seconds:break
 f.close();print('DONE',args.dest,'last',i,'wall time',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main()
