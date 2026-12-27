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
<title>ICRL · 회차와 시드 비교</title><style>
*{box-sizing:border-box}body{background:#f4f6f8;color:#132b40;font:15px/1.5 system-ui;margin:0}main{max-width:1170px;margin:auto;padding:3vw}h1{font-size:28px;letter-spacing:-1px;margin:6px 0}small,p{color:#4b6073}b{color:#005b5b}header{border-top:4px solid #12695f;padding:18px 0}section{background:white;border:1px solid #dae3ea;border-radius:12px;padding:18px;margin:14px 0;overflow:auto}select{padding:8px;border:1px solid #a1b5c1;border-radius:6px;font:inherit;color:inherit;background:#fff}label{display:inline-grid;gap:4px;font-size:14px;margin:3px 8px 6px 0}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}th,td{padding:6px 10px;border-bottom:1px solid #e6edf1}th{background:#e6eef2;color:#314a5d;position:sticky;top:0}td:first-child,th:first-child{text-align:left}tr:hover{background:#eef7f6}svg{display:block;min-width:580px;width:100%;margin:10px auto}summary{cursor:pointer;font-weight:bold;margin:6px 0}h3{margin:6px 0}#note{margin:6px 0}.wrap{overflow:auto;max-height:640px}</style>
<main><header><b>ICRL-BENCH　 /　 E80 – E112</b><h1>같은 과제에서 비교한 학습 시드와 적응 곡선</h1>
<small>회차 사이에 완료 전이 이력을 유지합니다. Short는 최근 창만 사용합니다. Truth·Expert는 정답 입력 진단입니다. 점수는 각 환경 단위이며 안전 지표가 없는 과제는 —로 표시합니다.</small></header>
<label>과제<select id="task"></select></label><label>분할<select id="split"><option>OOD</option><option>ID</option></select></label>
<label>학습 시드<select id="seed"><option value="mean">3시드 평균</option><option>42</option><option>43</option><option>44</option></select></label>
<p id="note"></p>
<section><label style="color:#007267">방법 A<select id="a"></select></label><label style="color:#b6501b">방법 B<select id="b"></select></label><label>적응 곡선<select id="measure"></select></label>
<div id="curve"></div><div id="pair"></div><details><summary>회차별 원 지표와 누적 지표</summary><div id="all"></div></details></section>
<section><h3>누적 Return 순위와 시드별 변동</h3><p>시드별 세 열은 해당 시드의 누적 Return입니다. 나머지 열에는 상단에서 선택한 학습 시드가 적용됩니다.</p><div id="list"></div>
<p>Full의 정책은 전체 이력을 직접 참조하고, BC·Adapt·Visit·Est는 현재 관측과 회차 시작 코드만 받습니다. FMStudent는 기존 Full 정책에서 코드만 회차 동안 유지합니다. Alchemy의 두 FM 행은 같은 실행입니다. Push는 Adapt와 Visit 간 전문가 목표가 달라집니다. DarkPoint의 시드 43은 재현 불일치가 있어 탐색용입니다.</p></section>
</main><script>
const [meta,methods,data]=DATA_HERE;
const el=x=>document.getElementById(x),val=x=>el(x).value,options=(id,x)=>el(id).innerHTML=x.map(([v,t])=>'<option value="'+v+'">'+t+'</option>').join('');
const metrics=['회차 Return','회차 성공 %','회차 Cost','회차 위반 %','누적 Return','평균 성공 %','누적 Cost','평균 Cost','누적 위반율 %'];
options('task',Object.entries(meta).map(([i,t])=>[i,'E'+i+' · '+t[0]]));el('task').value='103';
options('measure',metrics.map((t,i)=>[i,t]));el('measure').value=4;
const num=x=>typeof x==='number'?x.toLocaleString('ko',{minimumFractionDigits:2,maximumFractionDigits:3}):x??'—';
function table(headers,rows){return '<div class="wrap"><table><thead><tr>'+headers.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+num(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function reset(){let mm=methods[val('task')];for(let id of ['a','b']){let prev=val(id);options(id,mm.map(x=>[x,x]));el(id).value=mm.includes(prev)?prev:id==='a'?(mm.includes('VisitFM')?'VisitFM':'AdaptFM'):'EstFM';if(!val(id))el(id).value='DPTFull'} draw()}
function draw(){
let i=val('task'),sp=val('split'),sd=val('seed'),ms=[val('a'),val('b')], [name,n,k,h,es]=meta[i],metric=+val('measure');
el('note').textContent='평가 시드 '+es+'　·　분할별 '+n+'과제　·　K = '+k+'　·　H = '+h+'　·　'+(i<104?'매회 예산 복원':'Cost 미정의');
let series=(m,s=sd)=>data[[i,sp,s,m].join('/')],end=(m,s)=>series(m,s).at(-1),summary=m=>{let v=end(m);return [m,v[4],v[5],v[6],v[7],v[8],...[42,43,44].map(s=>end(m,s)[4])]};
let y=ms.map(m=>series(m).map(r=>r[metric])),lo=Math.min(0,...y.flat()),hi=Math.max(0.001,...y.flat()),X=j=>96+850*j/(k-1),Y=v=>216-(v-lo)/(hi-lo)*198,svg='<svg viewBox="0 0 980 255" font-size="13" fill="#40566d">';
for(let j=0;j<=4;j++){let v=lo+(hi-lo)*j/4;svg+='<path stroke="#d5dfe6" d="M96 '+Y(v)+'H946"/><text text-anchor="end" x="88" y="'+(Y(v)+4)+'">'+num(v)+'</text>'}
for(let j=0;j<k;j++)if(!j||j===k-1||(j+1)%Math.max(1,Math.floor(k/5))===0)svg+='<text text-anchor="middle" x="'+X(j)+'" y="241">'+(j+1)+'</text>';
y.forEach((rr,l)=>{let col=['#007267','#c4581c'][l];svg+='<polyline fill="none" stroke="'+col+'" stroke-width="3" points="'+rr.map((v,j)=>X(j)+','+Y(v)).join(' ')+'"/>';rr.forEach((v,j)=>svg+='<circle r="3" fill="'+col+'" cx="'+X(j)+'" cy="'+Y(v)+'"><title>'+ms[l]+' · '+(j+1)+'회 '+num(v)+'</title></circle>')});
el('curve').innerHTML=y[0][0]===null?'이 과제에는 해당 지표가 없습니다.':svg+'</svg>';
let head=['방법',...metrics.slice(4),'s42','s43','s44'],p=ms.map(summary);
el('pair').innerHTML=table(head,[...p,['A − B',...p[0].slice(1).map((x,j)=>x===null?null:x-p[1][j+1])]]);
el('all').innerHTML=table(['회차','방법',...metrics],Array.from({length:k},(_,j)=>ms.map(m=>[''+(j+1),m,...series(m)[j]])).flat());
let rows=methods[i].map(summary).sort((a,b)=>b[1]-a[1]),priv=r=>/^(Truth|Expert|Sawyer)/.test(r[0]);
el('list').innerHTML=table(head,rows.filter(r=>!priv(r)))+'<h4>정답 입력 또는 수작업 제어기 진단</h4>'+table(head,rows.filter(priv))}
el('task').onchange=reset;for(let id of ['split','seed','a','b','measure'])el(id).onchange=draw;reset()
</script></html>"""
    (D/'viewer.html').write_text(page.replace('DATA_HERE',stuff))
if __name__=='__main__':build()
