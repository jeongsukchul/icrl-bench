from e44_stats import get,ROOT,write
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import json,numpy as np
out=ROOT/'reports/E44'
data={}
results=[]
for seed in range(42,47):
    z=get('Start',seed)
    for scale in (0,1):
        for name,x in z.items():
            y=x if scale==0 else (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True)
            h=np.stack([np.histogram(v,np.linspace(-5,5,1001))[0] for v in y])
            for b in (20,35,50):
                d=gaussian_filter1d(h.astype(float),b,axis=1,mode='constant')/5.12
                n=[len(find_peaks(t,prominence=t.max()*.10)[0]) for t in d]
                results.append(dict(seed=seed,method=name,normalized=scale,width=b/100,count=n))
                data[f'{seed}-{scale}-{b}-{name}']=d[:,150:850:4].round(5).tolist()
write(out/'peaks.json',rows=results)
for m in ('prior','fm','gaussian'):
    print(m,[(b,np.mean([np.mean(np.array(t['count'])>1) for t in results if t['method']==m and t['normalized']==1 and t['width']==b])) for b in (.2,.35,.5)])
html="""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DarkPoint · 초기 코드 분포</title>
<style>body{margin:6vh auto;width:min(92%,900px);background:#f5f6f8;color:#172c42;font:16px/1.6 system-ui}article{background:white;border-radius:12px;padding:3%}select{padding:7px;margin:4px;font:inherit}h1{margin:.2em 0;font-size:1.7em}svg{width:100%}label{white-space:nowrap}small{color:#516578}b{margin-right:24px}</style>
<small>E44　/　DarkPoint　/　사후 탐색</small><h1>시작 관측에서 Teacher 코드의 두 봉우리를 복원하는가?</h1>
<p>시드마다 Teacher의 첫 주성분 축을 고정했다. 관측 하나당 표본 512개다. 관측을 바꾸면 같은 잡음 수로 생성한 세 분포를 비교할 수 있다.</p>
<article><label>모델 시드 <select id="seed"></select></label>
<label>관측 <select id="obs"></select></label><label>평활 폭 <select id="width"><option value="20">0.20</option><option selected value="35">0.35</option><option value="50">0.50</option></select></label>
<label>표준화 <select id="scale"><option value="0">Teacher 기준</option><option value="1">각 분포별</option></select></label>
<p><b style="color:#172c42">Teacher 사전 재표집</b><b style="color:#037d70">FM</b><b style="color:#c45017">Gaussian</b></p>
<svg viewBox="0 0 800 390" id="plot" role="img" aria-label="세 방법의 첫 주성분 밀도 곡선"></svg>
<small>세로축은 추정 밀도다. 각 분포별 표준화에서는 표본 평균을 빼고 표본 표준편차로 나눠 폭의 차이를 제거했다. Teacher 사전은 저장한 지도 812개를 재표집했다.</small></article>
<p>이 그림은 32차원 코드의 한 투영만 보여 준다. 이후 회차나 다른 관측 과제의 모드 수를 나타내지 않는다.</p>
<script>const curves=DATA, el=id=>document.getElementById(id);
for(let i=42;i<=46;i++)el('seed').add(new Option(i,i));
for(let i=0;i<16;i++)el('obs').add(new Option(i+1,i));
function render(){
const a=['prior','fm','gaussian'].map(m=>curves[[el('seed').value,el('scale').value,el('width').value,m].join('-')][el('obs').value]);
let ymax=Math.ceil(Math.max(...a.flat())*5)/5, buf='';
for(let i=0;i<=4;i++){let y=330-i*72;buf+='<path d="M62 '+y+'H770" stroke="#dde3e9"/><text x="52" y="'+(y+5)+'" text-anchor="end">'+(i*ymax/4).toFixed(2)+'</text>'}
for(let i=-3;i<=3;i++)buf+='<text x="'+(416+i*708/7)+'" y="355" text-anchor="middle">'+i+'</text>';
a.forEach((v,i)=>buf+='<path d="'+v.map((y,j)=>(j?'L':'M')+(62+(j*4+.5)*708/700)+' '+(330-288*y/ymax)).join(' ')+'" stroke="'+['#172c42','#037d70','#c45017'][i]+'" fill="none" stroke-width="3.4"/>');
el('plot').innerHTML=buf+'<text x="416" y="382" text-anchor="middle">첫 주성분 (표준편차 단위)</text>'}
document.querySelectorAll('select').forEach(a=>a.onchange=render);render();</script></html>"""
(out/'start.html').write_text(html.replace('DATA',json.dumps(data,separators=(',',':'))))
