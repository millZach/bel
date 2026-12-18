"""The 30 second Bel film. Each visible signal is indexed by a checked decision."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from excite import Dense, LILAC
from lettering import INK, BONE, MIST, TEAL, BLUE, GOLD, write, caps, font, chart, disc, bar, easing
from mux import digest, ledger, frame, Encode

ROOT = Path('takes/bel-30')
PANEL = Path('frames/bel-30')
PROOF = Path('checks/bel-30-edit')
PLAN = Path('plans/bel-30.json')
DIM = (127,144,153)
RULE = (42,51,60)
PAPER = (231,235,231)
MINT = (107,229,210)
AMBER = (255,181,110)
SIZE = 960,1080
LANCZOS = Image.Resampling.LANCZOS
LABELS = {
    'trial': ('First attempt','Training replay   /   World 001'),
    'fall': ('Losing balance','Untrained network   /   Exploratory moves'),
    'slide': ('Finding his feet','Walking   /   Update 80'),
    'walk': ('First steps','Walking   /   Update 120'),
    'shove': ('Staying upright','Walking   /   Update 600'),
    'recover': ('Getting back up','A harder push'),
    'run': ('First run','Both feet leave the ground'),
    'drive': ('Arm drive','Longer strides at higher speed'),
    'start': ('Track start','Four points of contact'),
    'finish': ('The final stretch','Same race')
}


@lru_cache(maxsize=2)
def source(path):
    with np.load(path) as f:
        return {k:f[k] for k in ('state','impulse','desired')}


def network_view(trace, name, slot, lo, hi):
    cut=slice(lo,hi)
    info=dict(source=trace['source'],policy=name,desired=trace['desired'][cut],
              combined=trace['combined'][cut,slot])
    for key in ('layer0','layer1','layer2','layer3'):
        info[key]=trace[key][cut,slot]
    return Dense(signals=info)


class Activity:
    def __init__(self, meta):
        assert digest(meta['trace']) == meta['trace_hash']
        assert digest(meta['source']) == meta['source_hash']
        for path, info in meta['models'].items():
            assert digest(path) == info['sha256']
        with np.load(meta['trace']) as f:
            t=self.t={k:f[k] for k in f.files}
        self.by_frame={int(v):j for j,v in enumerate(t['index'])}
        assert len(self.by_frame)==meta['frames']
        self.views=[[] for _ in t['index']]
        for slot, stream in enumerate(t['policy'].T):
            start=0
            # Keep every layer and its derivative within one policy.
            while start<len(stream):
                end=start+1
                while end<len(stream) and stream[end]==stream[start] and t['index'][end]==t['index'][end-1]+1:
                    end+=1
                if stream[start]:
                    graph=network_view(t,str(stream[start]),slot,start,end)
                    assert tuple(graph.sizes)==(128,96,80,21)
                    for k in range(start,end):
                        self.views[k].append((graph,k-start,float(t['alpha'][k,slot])))
                start=end
        self.sample=next(line[0][0] for line in self.views if line)
        self.positions=self.sample.layout()
        self.idle=Image.new('RGB',(1010,505),INK)
        d=ImageDraw.Draw(self.idle)
        for pos in self.positions:
            for x,y in pos:disc(d,(x,y),2.2,(51,62,72))

    def display(self, index, seconds):
        j=self.by_frame[index]
        active=self.views[j]
        if not active:
            assert self.t['mode'][j] in ('set','settle')
            return self.idle
        assert abs(1.-sum(x[2] for x in active))<1.e-6
        first,k,_=active[0]
        img=first.network(k,seconds)
        if len(active)>1:
            second,h,alpha=active[1]
            img=Image.blend(img,second.network(h,seconds),alpha)
        # A consistent exposure across the different actors. Only the real
        # hidden values and their frame-to-frame change light a neuron.
        return img.point([min(255, int(1.20*v)) for v in range(256)]*3)


class Movie:
    def __init__(self,diagram=False):
        self.plan=json.loads(PLAN.read_text())
        self.shots=self.plan['shots']
        assert len(self.shots)==900 and self.plan['fps']==30
        self.diagram=diagram
        self.rows=ledger(PANEL)
        self.sources={}
        self.proof=[]
        for c in self.plan['cuts']:
            path=c['source']
            if path not in self.sources:
                meta=json.loads((ROOT/(c['tag']+'.json')).read_text())
                assert c['sha256']==meta['source_hash'] and meta['source']==path
                self.sources[path]=meta
            else:assert self.sources[path]['source_hash']==c['sha256']
        self.active=None
        self.path=None
        self.canvas=np.empty((1080,1920,4),'uint8') if diagram else None
        y,x=np.mgrid[0:450,0:900]
        edge=np.minimum(np.minimum(x,899-x),np.minimum(y,449-y))
        self.feather=Image.fromarray(np.clip(255*edge/23.,0,255).astype('uint8'))
        # Small bands protect text over the warm wall and reflective floor.
        t=np.arange(1080)/1079.
        shade=.52*np.maximum(0.,1-t/.128)**2+.68*np.maximum(0.,1-(1-t)/.15)**2
        self.shade=Image.fromarray((255*shade).astype('uint8')[:,None]).resize(SIZE)
        self.black=Image.new('RGB',SIZE,INK)

    def state(self,i):
        row=self.shots[i]
        if self.path!=row['source']:
            self.path=row['source']
            self.active=Activity(self.sources[self.path])
            self.record=source(self.path)
        j=self.active.by_frame[row['index']]
        a=self.active.t
        assert np.array_equal(self.record['desired'][row['index']],a['desired'][j])
        return row,j,str(a['mode'][j])

    def left(self,i,row,j,mode):
        g=self.active
        t=row['index']
        name=row['tag']
        title,caption=LABELS[name]
        if name=='recover':
            if mode=='settle':caption='Impact   /   Motors settling'
            elif mode=='rising':caption='Recovery controller'
            elif t>=167:caption='Walking again'
        if name=='start':
            caption={'set':'Holding the stance','drive':'Driving out low','blend':'Start and sprint controllers',
                     'sprint':'Sprint controller'}[mode]
        if name=='finish':
            title='100 m in %.2f s' % self.plan['time100_s']
            caption='Final stretch   /   Same race'
        pic=Image.new('RGB',SIZE,INK)
        d=ImageDraw.Draw(pic)
        caps(d,(53,67),'BEL   /   NEURAL ACTIVITY',19,MINT,1.55)
        live=mode not in ('set','settle')
        status='30 Hz' if live else 'ON HOLD'
        write(d,(906,67),status,22,MIST,520,True,'rs')
        write(d,(49,149),title,60,BONE,605)
        write(d,(53,196),caption,27,MIST,460)
        net=g.display(t,i/52.)
        pic.paste(net.resize((900,450),LANCZOS),(30,224),self.feather)
        for x,count,text,hue in ((126,128,'Inputs',TEAL),(350,96,'Hidden',BLUE),
                                 (588,80,'Hidden',LILAC),(833,21,'Motors',GOLD)):
            label=str(count)+' '+text
            write(d,(x,698),label,23,hue if live else DIM,550,False,'ms')
        bar(d,(53,742,854),RULE)
        caps(d,(53,796),'KNEE TARGETS',17,PAPER,1.65)
        write(d,(906,796),'Last 2 seconds',20,MIST,460,False,'rs')
        first=max(0,t-60)
        targets=np.rad2deg(self.record['desired'][first:t+1][:,[15,6]])
        assert np.all((targets>=-1.) & (targets<150.))
        for z,(target,label,hue) in enumerate(zip(targets.T,['Left','Right'],[MINT,AMBER])):
            y=874+97*z
            write(d,(53,y+8),label,26,PAPER,535)
            x1,x2=171,769
            bar(d,(x1,y+23,x2-x1),RULE)
            width=(x2-x1)*(len(target)-1)/60
            end=chart(d,x2-width,y-33,width,56,target,(-1.,150.),hue,3)
            if end:disc(d,end,4.7,hue)
            write(d,(906,y+8),f'{target[-1]:.0f}°',27,hue,535,True,'rs')
        # One segment per actual edit. Elapsed time is never inferred
        # from the source trial number or from the number of final passes.
        for c in self.plan['cuts']:
            start, length=c['frame'],c['count']
            x=round(53+854*start/900.)
            w=round(53+854*(start+length)/900.)-x-5
            d.rectangle((x,1030,x+w,1033),fill=RULE)
            progress=min(1.,max(0.,(i-start+1)/length))
            if progress:
                d.rectangle((x,1030,x+round(w*progress),1033),fill=MINT if i<start+length else (77,139,135))
        return pic

    def right(self,i,row,j,mode):
        index=row['index']
        z=self.record['state'][index]
        if self.diagram:
            from training import draw
            draw(self.canvas,z[None],[0],[0],[index],'','',0,0,0,1,i,row['camera']['yaw'],True)
            im=Image.fromarray(self.canvas[:,480:1440,2::-1].copy())
        else:
            r=self.rows[i]
            assert r['source']==row['source'] and r['index']==index
            im=frame(PANEL,i,r)
            assert im.size==SIZE
            im=im.point([round(v+.105*v*(255-v)/255.) for v in range(256)]*3)
        im.paste(self.black,(0,0),self.shade)
        d=ImageDraw.Draw(im)
        tag=row['tag']
        x,y=46,66
        caps(d,(x,y),'%02d  /  %02d' % (row['section']+1,len(self.plan['cuts'])),19,BONE,1.55)
        if tag in ('run','drive','finish') or (tag=='start' and row['elapsed_s']>=.04):
            write(d,(914,69),'%.1f mph' % (row['speed_mps']*2.236936292),31,BONE,595,True,'rs')
        if tag in ('shove','recover'):
            push=np.linalg.norm(self.record['impulse'],axis=1)
            hit=int(push.argmax())
            pause=index-hit
            if -10<=pause<=23:
                text='Incoming push' if pause<0 else f'{push[hit]:.0f} N·s push'
                write(d,(913,68),text,28,AMBER if pause>=0 else BONE,570,False,'rs')
                if 0<=pause<9 and not self.diagram:
                    # Indicate the source of the impact, not a direction
                    # chosen by the artist. The actual impulse is in the take.
                    pos=np.array(self.rows[i]['marks']['Disc2'])*[960,1080]
                    p=easing(pause/9.)
                    ring=im.copy()
                    center=tuple(pos.round().astype(int))
                    x,y=center
                    r=round(16+55*p)
                    ImageDraw.Draw(ring).ellipse((x-r,y-r,x+r,y+r),outline=AMBER,width=3)
                    im=Image.blend(im,ring,1-p)
                    d=ImageDraw.Draw(im)
        # L and R show only solver contact with each boot.
        x0=46
        for u,(letter,part,hue) in enumerate((('L',9,MINT),('R',4,AMBER))):
            x=x0+74*u
            lit=bool(z[part,13]>.5)
            d.ellipse((x,1009,x+14,1023),fill=hue if lit else None,outline=hue,width=2)
            write(d,(x+24,1025),letter,23,BONE if lit else MIST,565,True)
        write(d,(210,1025),'Foot contact',22,PAPER,480)
        if tag in ('start','finish'):
            if row['elapsed_s']<0:stamp='SET'
            else:stamp='%.1f m' % min(100.,max(0.,row['distance_m']))
            write(d,(914,1025),stamp,26,BONE,560,True,'rs')
        return im

    def compose(self,i):
        row,j,mode=self.state(i)
        left=self.left(i,row,j,mode)
        right=self.right(i,row,j,mode)
        out=Image.new('RGB',(1920,1080),INK)
        out.paste(left,(0,0))
        out.paste(right,(960,0))
        if i>=886:
            out=Image.blend(out,Image.new('RGB',out.size,INK),easing((i-886)/13.))
        self.proof.append(dict(frame=i,tag=row['tag'],source=row['source'],index=row['index'],
                           trace=self.sources[self.path]['trace'],trace_index=j,activity=mode,
                           output_sha256=None if self.diagram else self.rows[i]['sha256']))
        return out

    def produce(self, stills):
        n=len(self.shots)
        target=PROOF if not self.diagram else Path('checks/bel-30-blocking')
        target.mkdir(parents=True,exist_ok=True)
        if stills is None:
            if not self.diagram:assert sorted(self.rows)==list(range(n))
            writer=Encode(target/'motion.mp4',n,1280,720,17,'fast',2) if self.diagram else Encode('media/work/bel-30.mp4',n)
        t0=time.monotonic()
        for i in (range(n) if stills is None else stills):
            page=self.compose(i)
            if stills is not None or i in (7,39,64,101,140,213,285,393,428,480,576,652,690,796,845,877):
                page.save(target/f'frame_{i:05d}.png')
            if stills is None:
                writer.write(page.resize((1280,720),LANCZOS) if self.diagram else page)
                if not i%50:print('FRAME',i,n,'time',round(time.monotonic()-t0,2),flush=True)
        if stills is None:
            writer.finish()
            record=dict(plan=digest(PLAN),frames=self.proof,source_video=digest(writer.path))
            (target/'verification.json').write_text(json.dumps(record,indent=1)+'\n')
        print('FINISH',len(self.proof),'frames',round(time.monotonic()-t0,2),'seconds')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stills',nargs='+',type=int)
    p.add_argument('--diagram',action='store_true')
    opt=p.parse_args()
    Movie(opt.diagram).produce(opt.stills)
