"""Bind an E20 replay receipt to the frozen evaluator, launch manifest and E18 reference."""
from config_next import BASE, ROOT, HERE, REPO, sha, read, LEGACY, PLAN, PROTOCOL

def validate_replay():
    record=read(ROOT/'checks/E20-replay.json')
    manifest={line.split(maxsplit=1)[1]:line.split()[0] for line in (ROOT/'checks/launch.sha256').read_text().splitlines()}
    for p in (HERE/'discovery.py',LEGACY/'handoff.py',HERE/'config_next.py',PROTOCOL,PLAN):
        if manifest[str(p.relative_to(REPO))]!=sha(p):
            raise ValueError('E20 registered input changed: '+p.name)
    if record['source']!=sha(HERE/'discovery.py') or record['matched_tasks']!=256:
        raise ValueError('Stale E20 replay receipt')
    p=BASE/'raw/E18-42-ID.npz'
    if not record['reference']==sha(p)==read(BASE/'reports/E18/verified.json')['files'][p.name]:
        raise ValueError('E18 reference changed')
    return record

if __name__=='__main__':validate_replay()
