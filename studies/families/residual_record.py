from residual_spec import *
import json,fcntl,sys
def record(i,msg):
    p=out(i).parent/f'E{i}.md'
    assert p.exists() and 'Verification complete' in p.read_text() and len(msg)>80
    section=f"## E{i} · [Verdict and limitations](../runs/track_a_1215/families_1218/reports/E{i}.md) · 2026-12-20\n\n{msg.strip()}\n"
    with (ROOT/'refresh.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name in ['RESEARCH_TREE','SYNTHESIS','EXPERIMENT_REGISTRY','DECISION_LOG']:
            path=REPO/'research'/(name+'.md')
            txt=path.read_text()
            if section in txt:continue
            if name in ('RESEARCH_TREE','SYNTHESIS'):
                pos=txt.index('**Verdict reflected** ')
                end=txt.index('\n',pos)
                current=txt[pos:end]
                assert f'E{i}' not in current
                if current.endswith('–E'+str(i-1)):
                    current=current[:-len(str(i))]+str(i)
                else:current+=f', E{i}'
                txt=txt[:pos]+current+'\n\n'+section+txt[end:]
            else:txt+='\n'+section
            path.write_text(txt)
if __name__=='__main__':record(int(sys.argv[1]),sys.stdin.read())
