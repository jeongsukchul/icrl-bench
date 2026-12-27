"""Generate a self-contained viewer with readouts per evaluation split and episode."""
from audit_cross_task import D, f
import pandas as pd
import json
def build():
    q=pd.read_csv(D/'scores.csv')
    c=pd.read_csv(D/'episodes.csv')
    assert (c.episode>0).all()
    methods={str(i):list(g.method.unique()) for i,g in q.groupby('id')}
    meta={i:(*f.TASKS[e][:3],2 if e==90 else f.TASKS[e][3],f.eval_seed(e)) for i,e in f.ENV.items()}
    curves={f'{i}/{sp}/{seed}/{m}':g.iloc[:,6:].round(6).values.tolist()
            for (i,sp,seed,m),g in c.groupby(['id','split','seed','method'])}
    stuff=json.dumps([meta,methods,curves],separators=(',',':')).replace('NaN','null')
    page="""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ICRL · Episode and seed comparison</title><style>
*{box-sizing:border-box}body{background:#f4f6f8;color:#132b40;font:15px/1.5 system-ui;margin:0}main{max-width:1170px;margin:auto;padding:3vw}h1{font-size:28px;letter-spacing:-1px;margin:6px 0}small,p{color:#4b6073}b{color:#005b5b}header{border-top:4px solid #12695f;padding:18px 0}section{background:white;border:1px solid #dae3ea;border-radius:12px;padding:18px;margin:14px 0;overflow:auto}select{padding:8px;border:1px solid #a1b5c1;border-radius:6px;font:inherit;color:inherit;background:#fff}label{display:inline-grid;gap:4px;font-size:14px;margin:3px 8px 6px 0}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}th,td{padding:6px 10px;border-bottom:1px solid #e6edf1}th{background:#e6eef2;color:#314a5d;position:sticky;top:0}td:first-child,th:first-child{text-align:left}tr:hover{background:#eef7f6}svg{display:block;min-width:580px;width:100%;margin:10px auto}summary{cursor:pointer;font-weight:bold;margin:6px 0}h3{margin:6px 0}#note{margin:6px 0}.wrap{overflow:auto;max-height:640px}</style>
<main><header><b>ICRL-BENCH　 /　 E80 – E112</b><h1>Training seeds and adaptation curves compared on the same task</h1>
<small>The history of completed transitions is kept across episodes. Short uses only the recent window. Truth·Expert are ground-truth-input diagnostics. Scores are in the units of each environment, and tasks without safety metrics are shown as —.</small></header>
<label>Task<select id="task"></select></label><label>Split<select id="split"><option>OOD</option><option>ID</option></select></label>
<label>Training seed<select id="seed"><option value="mean">3-seed mean</option><option>42</option><option>43</option><option>44</option></select></label>
<p id="note"></p>
<section><label style="color:#007267">Method A<select id="a"></select></label><label style="color:#b6501b">Method B<select id="b"></select></label><label>Adaptation curve<select id="measure"></select></label>
<div id="curve"></div><div id="pair"></div><details><summary>Per-episode raw and cumulative metrics</summary><div id="all"></div></details></section>
<section><h3>Cumulative Return ranking and per-seed variation</h3><p>The three per-seed columns are the cumulative Return of that seed. The other columns use the training seed selected at the top.</p><div id="list"></div>
<p>The Full policy refers to the whole history directly, while BC·Adapt·Visit·Est receive only the current observation and the episode-start code. FMStudent keeps only the code for the episode in the existing Full policy. The two FM rows of Alchemy are the same run. In Push the expert goal differs between Adapt and Visit. Seed 43 of DarkPoint has a reproduction mismatch and is exploratory.</p></section>
</main><script>
const [meta,methods,data]=DATA_HERE;
const el=x=>document.getElementById(x),val=x=>el(x).value,options=(id,x)=>el(id).innerHTML=x.map(([v,t])=>'<option value="'+v+'">'+t+'</option>').join('');
const metrics=['Episode Return','Episode success %','Episode Cost','Episode violation %','Cumulative Return','Mean success %','Cumulative Cost','Mean Cost','Cumulative violation rate %'];
options('task',Object.entries(meta).map(([i,t])=>[i,'E'+i+' · '+t[0]]));el('task').value='103';
options('measure',metrics.map((t,i)=>[i,t]));el('measure').value=4;
const num=x=>typeof x==='number'?x.toLocaleString('ko',{minimumFractionDigits:2,maximumFractionDigits:3}):x??'—';
function table(headers,rows){return '<div class="wrap"><table><thead><tr>'+headers.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+num(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function reset(){let mm=methods[val('task')];for(let id of ['a','b']){let prev=val(id);options(id,mm.map(x=>[x,x]));el(id).value=mm.includes(prev)?prev:id==='a'?(mm.includes('VisitFM')?'VisitFM':'AdaptFM'):'EstFM';if(!val(id))el(id).value='DPTFull'} draw()}
function draw(){
let i=val('task'),sp=val('split'),sd=val('seed'),ms=[val('a'),val('b')], [name,n,k,h,es]=meta[i],metric=+val('measure');
el('note').textContent='Evaluation seed '+es+'　·　per split '+n+' tasks　·　K = '+k+'　·　H = '+h+'　·　'+(i<104?'budget restored every episode':'Cost undefined');
let series=(m,s=sd)=>data[[i,sp,s,m].join('/')],end=(m,s)=>series(m,s).at(-1),summary=m=>{let v=end(m);return [m,v[4],v[5],v[6],v[7],v[8],...[42,43,44].map(s=>end(m,s)[4])]};
let y=ms.map(m=>series(m).map(r=>r[metric])),lo=Math.min(0,...y.flat()),hi=Math.max(0.001,...y.flat()),X=j=>96+850*j/(k-1),Y=v=>216-(v-lo)/(hi-lo)*198,svg='<svg viewBox="0 0 980 255" font-size="13" fill="#40566d">';
for(let j=0;j<=4;j++){let v=lo+(hi-lo)*j/4;svg+='<path stroke="#d5dfe6" d="M96 '+Y(v)+'H946"/><text text-anchor="end" x="88" y="'+(Y(v)+4)+'">'+num(v)+'</text>'}
for(let j=0;j<k;j++)if(!j||j===k-1||(j+1)%Math.max(1,Math.floor(k/5))===0)svg+='<text text-anchor="middle" x="'+X(j)+'" y="241">'+(j+1)+'</text>';
y.forEach((rr,l)=>{let col=['#007267','#c4581c'][l];svg+='<polyline fill="none" stroke="'+col+'" stroke-width="3" points="'+rr.map((v,j)=>X(j)+','+Y(v)).join(' ')+'"/>';rr.forEach((v,j)=>svg+='<circle r="3" fill="'+col+'" cx="'+X(j)+'" cy="'+Y(v)+'"><title>'+ms[l]+' · episode '+(j+1)+' '+num(v)+'</title></circle>')});
el('curve').innerHTML=y[0][0]===null?'This metric is not available for this task.':svg+'</svg>';
let head=['Method',...metrics.slice(4),'s42','s43','s44'],p=ms.map(summary);
el('pair').innerHTML=table(head,[...p,['A − B',...p[0].slice(1).map((x,j)=>x===null?null:x-p[1][j+1])]]);
el('all').innerHTML=table(['Episode','Method',...metrics],Array.from({length:k},(_,j)=>ms.map(m=>[''+(j+1),m,...series(m)[j]])).flat());
let rows=methods[i].map(summary).sort((a,b)=>b[1]-a[1]),priv=r=>/^(Truth|Expert|Sawyer)/.test(r[0]);
el('list').innerHTML=table(head,rows.filter(r=>!priv(r)))+'<h4>Ground-truth-input or hand-written-controller diagnostics</h4>'+table(head,rows.filter(priv))}
el('task').onchange=reset;for(let id of ['split','seed','a','b','measure'])el(id).onchange=draw;reset()
</script></html>"""
    (D/'viewer.html').write_text(page.replace('DATA_HERE',stuff))
if __name__=='__main__':build()
