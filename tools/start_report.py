"""Plot every four-point 100 m trial directly from the released results."""
from pathlib import Path
import csv,statistics,html
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]

def make():
    with (ROOT/'results/starts.csv').open(newline='',encoding='utf8')as fp:
        trials=[row for row in csv.DictReader(fp)if row['finish']=='1']
    groups=[('fourpoint','Earlier contacts'),('fourpoint-matched','Revised · same starts'),
            ('fourpoint-ground','Revised · fresh starts')]
    chart=[]
    for i,(group,name) in enumerate(groups):
        subset=[r for r in trials if r['setting']==group]
        assert len(subset)==48
        passed=[r for r in subset if r['good']=='1']
        y=66+75*i
        points=[]
        heights=Counter()
        for r in sorted(subset,key=lambda row:float(row['time100_s'])):
            seconds=float(r['time100_s']);ok=r['good']=='1'
            x=188+(seconds-16.5)*154
            slot=round(x/8.5);a=heights[slot];heights[slot]+=1
            offset=((a+1)//2)*8.5*(1 if a%2==1 else -1)
            tip=html.escape('Start '+str(int(r['id'])+1)+' · %.2f s · '%seconds+('in lane'if ok else 'outside lane'))
            points.append(f'<circle cx="{slot*8.5:.1f}" cy="{y+offset:.1f}" r="3.5" fill="{("#70d6bd"if ok else "#ffab73")}" opacity=".91"><title>{tip}</title></circle>')
        mean=statistics.mean(float(r['time100_s'])for r in passed)
        chart.append(f'<text x="0" y="{y+4}" class="label">{name}</text>'+''.join(points)+
            f'<text x="620" y="{y+5}" text-anchor="end" class="score">{len(passed)}/48</text>'+
            f'<text x="716" y="{y+5}" text-anchor="end" class="score">{mean:.2f} s</text>')
    grid=''.join(f'<line x1="{188+77*j}" x2="{188+77*j}" y1="25" y2="248" stroke="#34383c"/><text x="{188+77*j}" y="267" text-anchor="middle">{16.5+j*.5:.1f}</text>'for j in range(6))
    target=ROOT/'evaluation/start-report.html';target.parent.mkdir(exist_ok=True)
    target.write_text("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bel · 100 m races</title>
<style>
*{box-sizing:border-box}body{margin:0;padding:24px;background:#141619;color:#ece9e4;font:14px/1.45 system-ui,sans-serif}main{max-width:860px;margin:auto}
header{color:#82dbbf;font-size:11px;font-weight:620;letter-spacing:1.8px}h1{font-size:clamp(20px,4.1vw,30px);font-weight:560;letter-spacing:-.8px;margin:6px 0 2px}
p{color:#c3c5c9;margin:0 0 10px}svg{width:100%;display:block}text{font:13px system-ui,sans-serif;fill:#adb3bb}
.label{fill:#e0e3e3;font-size:15px;font-weight:500}.score{font-size:17px;font-variant-numeric:tabular-nums;fill:#f1f0ed;font-weight:570}
footer{font-size:12px;color:#adb3bb;padding-top:12px;border-top:1px solid #34383c}
.legend{font-size:13px;display:flex;gap:17px;flex-wrap:wrap;color:#cbd1d2;margin:11px 0 10px}
i{height:8px;width:8px;border-radius:100%;display:inline-block;background:#70d6bd;margin-right:6px}i.out{background:#ffab73}
</style>
<main><header>BEL　 /　 FOUR-POINT START</header><h1>All 48 fresh starts stayed in lane</h1>
<p>Each dot is one timed 100 m run. The clock starts when Bel releases the stance.</p>
<svg viewBox="0 0 724 278" role="img" aria-label="The original solver yielded 45 in-lane finishes. Revised contacts yielded all 48 on the same starts and all 48 on a fresh set.">
<text x="0" y="15">Contact test</text><text x="188" y="15">Finish time in seconds</text><text x="620" y="15" text-anchor="end">In lane</text><text x="716" y="15" text-anchor="end">Mean</text>
"""+grid+''.join(chart)+"""</svg>
<div class="legend"><span><i></i>In lane</span><span><i class="out"></i>Left the lane</span></div>
<footer>Mean times include in-lane finishes only. Dots are grouped in 0.055 s bins. All trials use the same controller, body and motor limits. The revised test anticipates boot contact earlier.</footer></main></html>""",encoding='utf8')
    print(target)
if __name__=='__main__':make()
