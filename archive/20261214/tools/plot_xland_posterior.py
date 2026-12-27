"""Standalone adaptation curves with per-seed and reset controls."""

import csv
import json
from pathlib import Path

ROOT = Path("runs/xland_posterior")
HTML = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>XLand · Latent posterior</title>
<style>
body{font:15px system-ui;color:#142b43;max-width:1024px;margin:28px auto;padding:0 18px}select{padding:7px;margin:6px;border-radius:6px;background:white;color:inherit}
p{color:#526578;line-height:1.6}svg{width:100%}text{font-size:13px;fill:#526578}table{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:right;padding:6px;border-bottom:1px solid #dae3ec}th{background:#f0f5f9}th:first-child,td:first-child{text-align:left}
</style><h1>XLand · Causal Transformer</h1>
<p>256 tasks per split · 20 episodes · up to 243 steps · environment seed 2026121306 · sample seed 2026121308<br>The same code is kept within each segment. The direct model uses the Transformer output. There are no cost or budget constraints.</p>
<label>Split<select id="split"><option>ID</option><option>OOD</option></select></label>
<label>Training seed<select id="seed"><option value="mean">3-seed mean</option><option>42</option><option>43</option><option>44</option></select></label>
<label>Student history<select id="memory"><option value="">kept</option><option value="_reset">reset</option></select></label>
<label>Metric<select id="metric"><option value="reward">Return</option><option value="success">Success rate</option><option value="cumulative_reward">Cumulative Return</option><option value="latent_mse">Initial latent MSE</option></select></label>
<div id="keys"></div><svg viewBox="0 0 960 320" id="plot"></svg>
<label>Episode <input type="range" min="1" max="20" value="20" id="k"></label><b id="episode"></b>
<div style="overflow:auto"><table><thead><tr><th>Model</th><th>Return</th><th>Success rate</th><th>Cumulative Return</th><th>Cost</th><th>Violation rate</th><th>Cumulative Cost</th><th>Cumulative violation rate</th></tr></thead><tbody id="stats"></tbody></table></div>
<p>Cumulative Return is summed up to the selected episode.  The vertical axis of the plot is adjusted to the selected results.</p>
<script>
const rows=DATA, get=id=>document.getElementById(id), colors=['#008066','#3b65cc','#a44ba5','#e45419','#314359','#84949c'], items=MODELS, names=Object.values(items);
get('keys').innerHTML=names.map((n,i)=>'<label style="color:'+colors[i]+'"><input id="m'+i+'" type="checkbox" checked>'+n+'　</label>').join('');
function draw(){
const field=get('metric').value,k=+get('k').value;
get('episode').textContent=k;
const series=Object.keys(items).map((m,i)=>rows.filter(r=>r.method===m+((!['teacher','goal'].includes(m))?get('memory').value:'')&&r.seed===get('seed').value&&r.split===get('split').value));
const vals=series.flatMap((s,i)=>get('m'+i).checked?s.map(r=>+r[field]).filter(Number.isFinite):[]);
let lo=vals.length?Math.min(...vals):0,hi=vals.length?Math.max(...vals):1;
let pad=(hi-lo)*.08||.01;lo-=pad;hi+=pad;
const X=i=>80+45*i,Y=v=>276-250*(v-lo)/(hi-lo);
let svg='',table='';
for(let i=0;i<=5;i++){let y=26+50*i;svg+='<path stroke="#d7e0e8" d="M80 '+y+'H935"/><text x="4" y="'+(y+4)+'">'+(hi-i*(hi-lo)/5).toFixed(4)+'</text>'}
for(let i=0;i<20;i++)svg+='<text x="'+X(i)+'" y="303" text-anchor="middle">'+(i+1)+'</text>';
svg+='<path stroke="#758599" stroke-dasharray="4 4" d="M'+X(k-1)+' 20V278"/>';
series.forEach((s,i)=>{if(!get('m'+i).checked)return;let r=s[k-1];
if(r[field]!=='NA')svg+='<polyline fill="none" stroke="'+colors[i]+'" stroke-width="2.3" points="'+s.map((a,j)=>X(j)+','+Y(+a[field])).join(' ')+'"/><circle r="4" fill="'+colors[i]+'" cx="'+X(k-1)+'" cy="'+Y(+r[field])+'"/>';
table+='<tr><td style="color:'+colors[i]+'">'+names[i]+'</td><td>'+Number(r.reward).toFixed(4)+'</td><td>'+(100*r.success).toFixed(2)+'%</td><td>'+Number(r.cumulative_reward).toFixed(3)+'</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>'});
get('stats').innerHTML=table;get('plot').innerHTML=svg}
document.addEventListener('input',draw);draw();
</script></html>"""


def plot(root=ROOT, joint=False, labels=None):
    with (root / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    methods = dict(det="Deterministic", gaussian="Gaussian", gmm="GMM-4", fm="FM")
    html = HTML
    if joint:
        methods.update(direct="Transformer", direct_ip="Transformer + IP")
        html = html.replace('<option value="latent_mse">Initial latent MSE</option>', "").replace(
            "Latent posterior", "Joint PPO"
        )
    else:
        methods.update(teacher="Teacher", goal="Goal-only")
    if labels:
        methods = labels
        html = html.replace("'#84949c'", "'#84949c','#B98400'")
    assert len(rows) == (2 * len(methods) + 2 if joint else 2 * len(methods) - 2) * 160
    (root / "curves.html").write_text(
        html.replace("MODELS", json.dumps(methods)).replace("DATA", json.dumps(rows))
    )


if __name__ == "__main__":
    plot()
