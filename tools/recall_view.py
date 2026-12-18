"""Self-contained chart of the measured signal, gated state and actual path."""
from pathlib import Path
import json
import numpy as np
from body import com

def data(root):
    d=Path(root)
    rows=json.loads((d/'report.json').read_text())
    out={}
    for tag,r in rows['delay_results'].items():
        info={'kept':r['kept-negative']+r['kept-positive'],
              'cleared':r['cleared-negative']+r['cleared-positive'],'count':2*rows['worlds']}
        for case in ('kept','cleared'):
            for cue in ('negative','positive'):
                name=case+'-'+cue
                with np.load(d/(tag+'-'+name+'-first.npz'))as f:
                    cm=com(f['state'])[:,:2]
                    info['go']=int(f['go'])
                    info[name]=dict(pos=np.round(cm.astype(float),3).tolist(),
                        trace=np.round(f['hidden'].astype(float),3).tolist(),
                        output=np.round(f['recall'].astype(float),3).tolist())
        out[tag]=info
    return out

PAGE=r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bel · Remember the turn</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101215;color:#ede9e1;font:14px/1.4 system-ui,sans-serif}
main{max-width:890px;margin:auto;padding:22px 24px 19px}
.top,.pair,.bar,footer{display:flex;align-items:center;justify-content:space-between;gap:10px}
.tag,.key,small{font-size:10px;letter-spacing:1.7px;font-weight:650;text-transform:uppercase;color:#85d6cb}
h1{font-weight:600;letter-spacing:-1.2px;font-size:clamp(22px,4vw,33px);margin:4px 0 8px;line-height:1.2}
p{font-size:13px;color:#bcc0c2;margin:4px 0 15px;max-width:68ch}
button{font:inherit;cursor:pointer;background:#23272c;border:1px solid #3d4449;border-radius:6px;color:#d8d9da;padding:6px 10px}
button[aria-pressed=true]{background:#dcece6;color:#101513;border-color:#dcece6}
.buttons{display:flex;gap:4px;white-space:nowrap}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}
article{min-width:0;border-top:1px solid #545659;padding-top:10px}
b{font-weight:550}.number{font-size:19px;letter-spacing:-.5px;font-weight:600;font-variant-numeric:tabular-nums}
.meta{color:#a2a8ad;font-size:11px}
canvas{display:block;width:100%;height:232px}
.key{color:#a9b0b5;font-size:10px;letter-spacing:1.1px;display:flex;align-items:center;justify-content:center;gap:24px}
i{display:inline-block;vertical-align:middle;border-radius:2px;width:14px;height:3px;margin-right:6px;background:#70dfc5}
i.r{background:#ffb67a}.detail{padding:3px 0 0;border-top:1px solid #30353a;font-size:11px;color:#b0b8be}
.cells{height:17px;display:flex;gap:2px;margin:5px 0}.cells span{flex:1;border-radius:2px}
footer{margin-top:15px}input{flex:1;min-width:60px;accent-color:#94dbc8}output{font-variant-numeric:tabular-nums;min-width:63px;text-align:right}
#play{width:83px;background:#e1e5df;color:#192120;font-weight:600;border:none}.note{font-size:12px;color:#a7adb2;margin-top:9px}
@media(max-width:580px){main{padding:15px}.top{display:block}.buttons{margin:6px 0 11px}canvas{height:190px}.number{font-size:16px}.pair{gap:10px}.bar{gap:4px;font-size:12px}}
</style>
<main>
<div class="top"><div><div class="tag">BEL　 /　 MEMORY TEST</div><h1>Remember the turn</h1></div>
<div class="buttons"><button data-id="500" aria-pressed="false">0.5 s</button><button data-id="3000" aria-pressed="false">3 s</button><button data-id="10000" aria-pressed="true">10 s</button></div></div>
<p id="desc"></p>
<div class="key"><span><i></i>Left cue</span><span><i class="r"></i>Right cue</span></div>
<div class="pair">
<article><div class="bar"><b>Memory kept</b><span class="number" id="kept"></span></div>
<div class="meta">Correct turns</div><canvas id="a" aria-label="Paths from the two remembered directions"></canvas>
<div class="detail">16 memory values · right cue<div class="cells" id="held"></div></div></article>
<article><div class="bar"><b>Memory cleared</b><span class="number" id="cleared"></span></div>
<div class="meta">Correct turns</div><canvas id="b" aria-label="Both paths after resetting memory"></canvas>
<div class="detail">Same cue · reset at 0.5 s<div class="cells" id="reset"></div></div></article>
</div>
<footer><button id="play">Replay</button><input type="range" id="time" min="0" step="1" aria-label="Trial time"><output id="stamp"></output></footer>
<div class="note" id="stage"></div>
<div class="note">Paths show one matched pair from above. Scores cover 24 pairs. Amber cells encode negative values and mint cells encode positive values.</div>
</main>
<script>
const data=DATASET,$=s=>document.getElementById(s), time=$('time')
let q,live=false,start=0,raf=0
function stop(){live=false;cancelAnimationFrame(raf);$('play').textContent=+time.value===+time.max?'Replay':'Play'}
function chart(id,kind,k){
 const canvas=$(id),w=canvas.clientWidth,h=canvas.clientHeight,ctx=canvas.getContext('2d')
 canvas.width=w*2;canvas.height=h*2;ctx.scale(2,2)
 const xa=q[kind+'-positive'],xb=q[kind+'-negative']
 const y0=Math.min(...xa.pos.map(p=>p[1]),...xb.pos.map(p=>p[1]))
 const sc=Math.min((h-46)/(-y0+.12),(w-34)/6.2)
 const px=x=>w/2-x*sc,py=y=>h-18+y*sc
 ctx.strokeStyle='#292d32';ctx.lineWidth=1
 for(let a=0;a>y0-1;a--){ctx.beginPath();ctx.moveTo(4,py(a));ctx.lineTo(w-4,py(a));ctx.stroke()}
 for(let a=-3;a<=3;a++){ctx.beginPath();ctx.moveTo(px(a),py(0));ctx.lineTo(px(a),py(y0)-3);ctx.stroke()}
 const gate=py(xa.pos[q.go][1])
 ctx.strokeStyle='#737b80';ctx.setLineDash([3,4]);ctx.beginPath();ctx.moveTo(5,gate);ctx.lineTo(w-5,gate);ctx.stroke();ctx.setLineDash([])
 ctx.font='10px system-ui';ctx.fillStyle='#aab2b6';ctx.textAlign='left';ctx.fillText('GO',6,gate-5)
 ctx.fillText('Start',px(0)+9,py(0)+3)
 function path(series,color,dashes=[],line=3){
  ctx.lineCap='round';ctx.lineJoin='round';ctx.lineWidth=line;ctx.setLineDash(dashes)
  ctx.strokeStyle=color;ctx.beginPath()
  for(let i=0;i<=k;i++){const p=series.pos[i];ctx.lineTo(px(p[0]),py(p[1]))}ctx.stroke();ctx.setLineDash([])
  const p=series.pos[k];ctx.fillStyle=color;ctx.beginPath();ctx.arc(px(p[0]),py(p[1]),4.3,0,Math.PI*2);ctx.fill()
 }
 path(xa,'#70dfc5',[],kind==='cleared'?5:3);path(xb,'#ffb67a',[4,6],2.6)
 ctx.textAlign='center'
 if(k===+time.max){ctx.font='600 12px system-ui';ctx.fillStyle='#e5e5e1'
 ctx.fillText(kind==='kept'?'Two directions':'Both turned left',w/2,14)}
 let bar=$(kind==='kept'?'held':'reset');bar.innerHTML=''
 let trace=xb.trace[Math.max(0,k-1)]
 for(let v of trace){let box=document.createElement('span');box.style.background=v>=0?'#70dfc5':'#ffb67a';box.style.opacity=(.08+Math.abs(v)*.92);bar.append(box)}
}
function draw(){
 let k=+time.value;chart('a','kept',k);chart('b','cleared',k)
 $('stamp').textContent=(k/30).toFixed(2)+' s'
 $('stage').textContent=k<9?'Walking straight':k<15?'Direction cue visible':k<=q.go?'Cue gone. Both robots are walking exactly the same way.':'The same GO signal releases both turns. No directional cue is visible.'
}
function setup(id){stop();q=data[id];time.max=q['kept-negative'].pos.length-1;time.value=time.max
 for(let b of document.querySelectorAll('[data-id]'))b.setAttribute('aria-pressed',b.dataset.id===id)
 for(let type of ['kept','cleared'])$(type).textContent=q[type]+' / '+q.count
 $('desc').textContent='A 0.2-second cue, then '+(+id/1000)+' seconds of silence. Can Bel still choose the correct direction when he gets the signal to turn?'
 stop();draw()}
function tick(t){if(!live)return;time.value=Math.min(+time.max,Math.floor((t-start)*.030));draw()
 if(+time.value>=+time.max)stop();else raf=requestAnimationFrame(tick)}
$('play').onclick=()=>{if(live){stop();return}
 if(+time.value===+time.max)time.value=0;live=true;$('play').textContent='Pause';start=performance.now()-time.value*1000/30;raf=requestAnimationFrame(tick)}
time.oninput=()=>{stop();draw()};window.onresize=draw
document.querySelectorAll('[data-id]').forEach(b=>b.onclick=()=>setup(b.dataset.id));setup('10000')
</script></html>"""

if __name__=='__main__':
    d=Path('evaluation/recall')
    (d/'view.html').write_text(PAGE.replace('DATASET',json.dumps(data(d),separators=(',',':'))),encoding='utf8')
