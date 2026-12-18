"""Chart from the matched frozen trials, with each row paired by command."""
from pathlib import Path
import json,csv,sys,math
d=Path('evaluation')
def table(name):
 report=json.loads((d/name/'report.json').read_text())
 with (d/name/'push-00.csv').open()as f:rows=list(csv.DictReader(f))
 cmds=[float(x['command'])for x in rows]
 err=sum(abs(float(x['velocity'])-c)for x,c in zip(rows,cmds))/len(cmds)
 return report['tests'],cmds,err
names=['baseline','fly']+(['wide'] if '--wide'in sys.argv else [])
loaded=[table(name)for name in names]
assert all(c==loaded[0][1]for _,c,_ in loaded)
labels=['Original network','FlyWire · 512 cells','FlyWire · 1,024 cells']
colors=['#f5deb9','#68e9d5','#9bb8ff']
nrows=len(names)
legend=''.join(f'<span><b style="background:{colors[i]}"></b>{labels[i]}</span>' for i in range(nrows))
def bar(val,color):
 return f'<div><i style="--length:{val*100/96:.2f}%;--hue:{color};"></i><em style="color:{color}">{val}</em></div>'
groups=''
for a in [0,18,32,65]:
 lines=''.join(bar(q[f'push-{a:02d}']['success'],colors[i]) for i,(q,c,err) in enumerate(loaded))
 text='No push' if not a else f'{a} N·s'
 groups+=f'<section><strong>{text}</strong><article>{lines}</article></section>'
note=' &nbsp; · &nbsp; '.join(f'<span style="color:{colors[i]}">{labels[i]} &nbsp; {e:.3f} m/s</span>'for i,(_,c,e) in enumerate(loaded))
html=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>First Light · Same body, same test</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#0d141a;color:#f3f1ea;font:14px/1.38 "Segoe UI",sans-serif}}main{{padding:23px 27px;max-width:890px;margin:auto}}h1{{font-size:24px;margin:0 0 4px;font-weight:580}}p{{margin:0 0 17px;color:#a7b6be;font-size:13px}}header{{display:flex;gap:19px;flex-wrap:wrap;font-size:13px;margin-bottom:21px}}span{{display:inline-flex;gap:8px;align-items:center}}b{{width:10px;height:10px;border-radius:50%}}section{{display:grid;grid-template-columns:77px 1fr;align-items:center;margin:0 0 16px}}article{{display:grid;gap:5px}}div{{display:flex;align-items:center;gap:13px;line-height:17px}}strong{{font-weight:520;color:#cad4d9}}i{{height:9px;border-radius:3px;flex:1;background:linear-gradient(90deg,var(--hue) 0 var(--length),#27323a var(--length) 100%)}}em{{width:22px;text-align:right;font:600 15px/17px "Segoe UI";font-variant-numeric:tabular-nums}}footer{{border-top:1px solid #2c353e;padding-top:13px;color:#a0b2bb;font-size:13px}}footer p{{margin:0 0 6px}}</style>
<main><h1>Who kept walking after a push?</h1><p>Walks passed out of 96 at each impulse. All controllers trained for 4,976,640 decisions.</p>
<header>{legend}</header>{groups}
<footer><p>Mean absolute speed error without a push</p>{note}</footer></main></html>"""
path=d/('matched-wide.html' if '--wide'in sys.argv else 'matched.html')
path.write_text(html,encoding='utf8')
