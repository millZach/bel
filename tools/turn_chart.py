"""Build a self-contained flight recorder view for the matched turn test."""
from pathlib import Path
import numpy as np,json
dirs=[Path('evaluation/command-'+s) for s in ('before','after')]
traces=[]
for d in dirs:
 z=np.load(d/'turn-first.npz')['state']
 hip=z[:,0];w,x,y,v=hip[:,3:7].T
 angle=np.arctan2(2.*(w*v+x*y),1.-2.*(x*x+v*v))
 a=np.stack((-hip[:,1],-hip[:,0],angle,(hip[:,2]>.75).astype(float)),1)
 traces.append(a.round(5).tolist())
m=[json.loads((d/'report.json').read_text())for d in dirs]
table=''
for k,title in [('turn','U-turn'),('demo','Turn, stop, restart'),('stop','Stop and restart'),('straight','Speed changes')]:
 a,b=[r['profiles'][k]['success'] for r in m]
 table+=f'<tr><td>{title}</td><td class="lo">{a}/48</td><td class="hi">{b}/48</td></tr>'
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>First Light · Learning to turn</title>
<style>*{box-sizing:border-box}body{margin:0;background:#0c1218;color:#f3f3ec;font:14px/1.43 "Segoe UI",sans-serif}main{margin:auto;max-width:875px;padding:22px 25px}h1{font-size:23px;line-height:1.2;margin:3px 0 5px;font-weight:580}p{color:#a5b3bc;font-size:13px;margin:1px 0}header{color:#7ee8d6;font:bold 11px monospace;letter-spacing:1.6px}svg{width:100%;display:block;margin:12px 0 10px}text{fill:#c1cdd3;font:13px "Segoe UI",sans-serif}.bar{display:flex;align-items:center;gap:12px;margin:0 0 12px}button{font:600 13px "Segoe UI",sans-serif;color:#0a1517;background:#78e5d7;min-width:75px;border:0;padding:6px 15px;border-radius:20px;cursor:pointer}input{min-width:80px;flex:1;accent-color:#75e7d3}output{font:13px monospace;color:#d6dadc;min-width:64px;text-align:right}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th{color:#a5b4bd;font-weight:500;font-size:13px}th,td{text-align:right;padding:5px 0;border-top:1px solid #28353f}th:first-child,td:first-child{text-align:left}th:first-child{width:46%}.lo{color:#ffb77a}.hi{color:#78eadb}footer{font-size:12px;color:#a4b4bd;padding-top:9px} @media(max-width:510px){main{padding:16px}table{font-size:13px}}</style>
<main><header>FIRST LIGHT &nbsp; / &nbsp; STEERING</header><h1>Learning a U-turn</h1>
<p>Same starting pose, same command. Drag through the first paired trial.</p>
<svg viewBox="0 0 671 269" aria-label="Overhead plot of the actual pelvis trajectories before and after training">
<defs><pattern id="grid" x="341" y="227" width="78" height="78" patternUnits="userSpaceOnUse"><path d="M78 0H0V78" fill="none" stroke="#374651" stroke-width="1"/></pattern></defs>
<rect width="671" height="265" rx="8" fill="#131d25"/><rect width="671" height="265" rx="8" fill="url(#grid)"/>
<g id="roads"></g><g id="pins"></g><g transform="translate(26,233)"><path stroke="#8498a4" d="M0 -4V4M0 0H78M78 -4V4"/><text x="25" y="-9">1 m</text></g>
<text x="320" y="250" text-anchor="end">Start</text>
<circle cx="341" cy="227" r="5" stroke="#131d25" stroke-width="2" fill="#e6f0ea"/>
</svg>
<div class="bar"><button type="button" id="play">Replay</button><input aria-label="Seconds into the matched trial" id="seek" type="range" min="0" max="450" value="450" step="1"><output id="clock">15.00 s</output></div>
<table><thead><tr><th>Trials passed</th><th class="lo">Before</th><th class="hi">After</th></tr></thead><tbody>ROWS</tbody></table>
<footer>Overhead view with a 1 m grid. The arrows show the heading of the pelvis. Each test used 24 left turns and 24 right turns where steering was required.</footer>
</main>
<script>
const data=VALUES,cols=['#ffb77a','#78eadb'],q=id=>document.getElementById(id)
const pt=a=>[341+a[0]*78,227+a[1]*78]
const roads=q('roads'),pins=q('pins'),seek=q('seek'),play=q('play')
const paths=data.map(row=>row.map(pt))
function show(n){
 let r='',p=''
 data.forEach((row,i)=>{
 const a=row[n],col=cols[i],l=paths[i],[x,y]=l[n]
 const shape=(end,w,alpha)=>'<polyline points="'+l.slice(0,end).map(a=>a.join(',')).join(' ')+'" stroke="'+col+'" stroke-opacity="'+alpha+'" stroke-width="'+w+'" stroke-linejoin="round" fill="none"/>'
 r+=shape(451,2,.2)+shape(n+1,3.2,.94)
 const point=a[3]===1?'<path d="M13 0L-10 -8L-6 0L-10 8Z" fill="'+col+'" transform="rotate('+(-a[2]*180/Math.PI)+')"/>':'<path d="M-6 -6L6 6M6 -6L-6 6" stroke="'+col+'" stroke-width="4"/>'
 const label=i?'After':a[3]?'Before':'Fell'
 p+='<g transform="translate('+x+' '+y+')"><circle r="14" fill="#111c24"/>'+point+'<text x="0" y="'+(i?-22:((!a[3]&&y>32)||y>231?-22:31))+'" text-anchor="middle" style="font-weight:600;fill:'+col+'">'+label+'</text></g>'
 })
 roads.innerHTML=r;pins.innerHTML=p;seek.value=n;q('clock').textContent=(n/30).toFixed(2)+' s'
}
let playing=false,stamp=0
function stop(){playing=false;play.textContent=seek.value==450?'Replay':'Play'}
function step(t){if(!playing)return;let n=Math.min(450,Math.floor((t-stamp)*.03));show(n);if(n==450)stop();else requestAnimationFrame(step)}
seek.oninput=()=>{stop();show(+seek.value)}
play.onclick=()=>{if(playing){stop();return}if(+seek.value>=450)show(0);playing=true;play.textContent='Pause';stamp=performance.now()-1000*seek.value/30;requestAnimationFrame(step)}
show(450)
</script></html>"""
Path('evaluation/steering.html').write_text(page.replace('ROWS',table).replace('VALUES',json.dumps(traces,separators=(',',':'))),encoding='utf8')
