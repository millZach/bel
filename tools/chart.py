"""A self-contained report from the signed-off, frozen trials."""
import json
from pathlib import Path
r=json.loads(Path('evaluation/reach/report.json').read_text())
samples=r['push'];pts=[(int(k),m['success']/m['n']) for k,m in samples.items()]
def x(i):return 40+i*5.92
def y(f):return 178.-144.*f
g=[]
for h in (0,.25,.50,.75,1.):
 k=y(h);g.append(f'<path d="M40 {k}H632" stroke="#2b3841"/><text x="33" y="{k+4}" text-anchor="end" fill="#a2b0b9">{h:.0%}</text>')
for a in range(0,101,10):g.append(f'<text x="{x(a)}" y="198" text-anchor="middle" fill="#a2b0b9">{a}</text>')
line=' '.join(f'{x(a)},{y(h)}'for a,h in pts)
g.append(f'<polygon points="40,178 {line} 632,178" fill="url(#shade)"/><polyline points="{line}" fill="none" stroke="#6aebd8" stroke-width="2.5"/>')
for a,h in pts:
 g.append(f'<circle cx="{x(a)}" cy="{y(h)}" r="4" fill="#6aebd8" stroke="#0d141a" stroke-width="1.4"><title>{a} N·s · {round(h*192)} of 192 passed</title></circle>')
 if a in (18,40,50,65):g.append(f'<text font-weight="600" x="{x(a)+6}" y="{y(h)-10}" fill="#a9f7e9">{h:.0%}</text>')
passed=r['endurance']['walked_to_end'];m=r['endurance']['metres']['avg'];off=r['endurance']['lateral']['avg']
blurb=r['push']['40']['headings']
table=[]
for k in ['Forward','Back','Left','Right']:
 val=blurb[k]['success']
 table.append(f'<div><b>{k}</b><i><em style="width:{100*val/24}%;"></em></i><span>{val} / 24</span></div>')
out=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FlyWire · The first limits</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;color:#f2f0e9;background:#0d141a;font:14px/1.4 "Segoe UI",sans-serif}}main{{max-width:790px;margin:auto;padding:23px 27px 20px}}header{{color:#6aebd8;font:600 11px/1.5 monospace;letter-spacing:1.5px}}
h1{{font-size:24px;line-height:1.28;font-weight:580;margin:4px 0 2px}}p{{margin:0;color:#abb9bf;font-size:13px}}svg{{display:block;width:100%;font:12px "Segoe UI",sans-serif}}
h2{{font-weight:550;font-size:15px;margin:16px 0 10px}}section{{display:grid;grid-template-columns:1fr 1fr;gap:9px 28px}}
section div{{display:flex;align-items:center;gap:8px;font-size:13px}}b{{width:56px;font-weight:470}}span{{width:50px;text-align:right;font-variant-numeric:tabular-nums;color:#e0e6e8}}i{{display:block;background:#27353f;height:6px;flex:1;border-radius:4px;overflow:hidden}}em{{display:block;background:#ffb276;height:100%}}footer{{margin-top:17px;padding-top:12px;border-top:1px solid #27353f;color:#afbdc6;font-size:13px}}strong{{color:#f2f0e9;font-weight:550}}@media(max-width:520px){{section{{grid-template-columns:1fr}}main{{padding:18px}}}}
</style>
<main><header>FIRST LIGHT &nbsp; / &nbsp; FLYWIRE &nbsp; / &nbsp; 512 CELLS</header>
<h1>How much of a push can it take?</h1><p>Share of walks passed after a push at two seconds. Each point covers 192 trials.</p>
<svg viewBox="0 0 660 223" role="img" aria-label="Success falls from 100 percent at 18 newton seconds to 54 percent at 40 and 9 percent at 50">
<defs><linearGradient id="shade" x2="0" y2="1"><stop stop-color="#4ed2c7" stop-opacity=".17"/><stop offset="1" stop-color="#4ed2c7" stop-opacity=".025"/></linearGradient></defs>
{''.join(g)}<text x="336" y="219" text-anchor="middle" fill="#bdc7ce">Impulse (N·s)</text></svg>
<h2>At 40 N·s, sideways pushes were hardest</h2><section>{''.join(table)}</section>
<footer><strong>{passed} of 48</strong> kept walking for five minutes without a push. They averaged <strong>{m:.1f} m</strong> forward and <strong>{off:.2f} m</strong> off course. None finished within 75 cm of the centerline.</footer></main></html>"""
Path('evaluation/reach/limits.html').write_text(out,encoding='utf8')
