"""Build one preparation view per (Teacher condition, seed) for the unchanged general Student trainer.

The Student never calls the Teacher: it receives z from a frozen history estimator whose labels
came from that Teacher's encoder. The blind prior archive is Teacher-independent, so its data are
shared and only the lineage receipt names the relabelling Teacher. run_student always opens
models/fm for the z statistics; here that slot holds the same Gaussian adapter (recorded as a shim).
"""
import json,shutil,sys
from pathlib import Path
here=Path(__file__).resolve().parent
shared=Path(sys.argv[1])              # original preparation folder holding archive/data.npz
incoming=here/'incoming'
orig=json.loads((shared/'archive/fit.json').read_text())
for folder in sorted(incoming.glob('*_s*')):
    name=folder.name
    teacher=json.loads((folder/'teacher/fit.json').read_text())
    adapter=json.loads((folder/'gaussian/fit.json').read_text())
    assert adapter['method']=='gaussian' and adapter['teacher_sha256']==teacher['sha256'] and adapter['archive_sha256']==orig['sha256']
    prep=here/'prep'/name
    for sub in ('teacher','archive','models/fm'):(prep/sub).mkdir(parents=True,exist_ok=True)
    for f in ('policy.msgpack','fit.json'):shutil.copy2(folder/'teacher'/f,prep/'teacher'/f)
    link=prep/'archive/data.npz'
    if not link.exists():link.symlink_to(shared/'archive/data.npz')
    (prep/'archive/fit.json').write_text(json.dumps(dict(orig,teacher_sha256=teacher['sha256'],relabelled_from=orig['teacher_sha256']),indent=1))
    shutil.copy2(folder/'gaussian/model.msgpack',prep/'models/fm/model.msgpack')
    (prep/'models/fm/fit.json').write_text(json.dumps(dict(adapter,method='fm',shim_for='gaussian'),indent=1))
    dest=here/'models'/name/'gaussian';dest.mkdir(parents=True,exist_ok=True)
    for f in ('model.msgpack','fit.json'):shutil.copy2(folder/'gaussian'/f,dest/f)
    print('prepared',name,teacher['steps'],adapter['test']['mean_mse'])
