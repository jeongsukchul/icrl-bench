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
<title>DarkPoint · Initial code distribution</title>
<style>body{margin:6vh auto;width:min(92%,900px);background:#f5f6f8;color:#172c42;font:16px/1.6 system-ui}article{background:white;border-radius:12px;padding:3%}select{padding:7px;margin:4px;font:inherit}h1{margin:.2em 0;font-size:1.7em}svg{width:100%}label{white-space:nowrap}small{color:#516578}b{margin-right:24px}</style>
<small>E44　/　DarkPoint　/　post-hoc exploration</small><h1>Does it recover the two peaks of the Teacher code from the starting observation?</h1>
<p>For each seed the first principal axis of the Teacher is held fixed. There are 512 samples per observation. Changing the observation lets you compare the three distributions generated with the same noise count.</p>
<article><label>Model seed <select id="seed"></select></label>
<label>Observation <select id="obs"></select></label><label>Smoothing width <select id="width"><option value="20">0.20</option><option selected value="35">0.35</option><option value="50">0.50</option></select></label>
<label>Standardization <select id="scale"><option value="0">Teacher baseline</option><option value="1">Per distribution</option></select></label>
<p><b style="color:#172c42">Teacher prior resampling</b><b style="color:#037d70">FM</b><b style="color:#c45017">Gaussian</b></p>
<svg viewBox="0 0 800 390" id="plot" role="img" aria-label="First principal component density curves of the three methods"></svg>
<small>The y-axis is estimated density. Per-distribution standardization subtracts the sample mean and divides by the sample standard deviation to remove differences in width. The Teacher prior resamples the 812 stored maps.</small></article>
<p>This figure shows only one projection of the 32-dimensional code. It does not indicate the number of modes in later episodes or in tasks with other observations.</p>
<script>const curves=DATA, el=id=>document.getElementById(id);
for(let i=42;i<=46;i++)el('seed').add(new Option(i,i));
for(let i=0;i<16;i++)el('obs').add(new Option(i+1,i));
function render(){
const a=['prior','fm','gaussian'].map(m=>curves[[el('seed').value,el('scale').value,el('width').value,m].join('-')][el('obs').value]);
let ymax=Math.ceil(Math.max(...a.flat())*5)/5, buf='';
for(let i=0;i<=4;i++){let y=330-i*72;buf+='<path d="M62 '+y+'H770" stroke="#dde3e9"/><text x="52" y="'+(y+5)+'" text-anchor="end">'+(i*ymax/4).toFixed(2)+'</text>'}
for(let i=-3;i<=3;i++)buf+='<text x="'+(416+i*708/7)+'" y="355" text-anchor="middle">'+i+'</text>';
a.forEach((v,i)=>buf+='<path d="'+v.map((y,j)=>(j?'L':'M')+(62+(j*4+.5)*708/700)+' '+(330-288*y/ymax)).join(' ')+'" stroke="'+['#172c42','#037d70','#c45017'][i]+'" fill="none" stroke-width="3.4"/>');
el('plot').innerHTML=buf+'<text x="416" y="382" text-anchor="middle">First principal component (standard deviation units)</text>'}
document.querySelectorAll('select').forEach(a=>a.onchange=render);render();</script></html>"""
(out/'start.html').write_text(html.replace('DATA',json.dumps(data,separators=(',',':'))))
