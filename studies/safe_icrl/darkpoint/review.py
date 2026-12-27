"""Regenerate the local review on completed evidence. Writes no training inputs."""
import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import time
import traceback
from pathlib import Path
from zoneinfo import ZoneInfo
from evidence import (ROOT, REPORT, METHODS, SPLITS, read_all, screen, write, save_csv, sha,
                      np, json, YES, NO, WAIT, MIX)
from cross_report import analyze
from decompose import explore
from deliver import render
import sys
import subprocess

def kst():
    return datetime.now(ZoneInfo('Asia/Seoul'))


def describe(rows,train):
    groups=defaultdict(list)
    for r in rows:
        groups[r['split'],r['estimator']].append(r)
    result=[]; summary=[]; losses=[]
    for sp in SPLITS:
        result+=['## '+sp,'','|Method|First MSE|Episodes 16–20 MSE|Reduction|First R / C / V|Episodes 16–20 R / C / V|',
                 '|---|---:|---:|---:|---:|---:|']
        corr=[]
        for label in METHODS:
            records=groups[sp,label]
            def value(k,name):
                x=[r[name] for r in records if k(r['k']) and r[name] is not None]
                return np.mean(x) if x else np.nan
            def rcv(select):
                return ' / '.join(f'{value(select,n):.3f}' for n in ['R','C','V'])+'%'
            start=lambda k:k==1
            late=lambda k:k>=16
            a,b=value(start,'mse'),value(late,'mse')
            result.append(f'|{label}|{a:.4f}|{b:.4f}|{100*(1-b/a):.1f}%|{rcv(start)}|{rcv(late)}|')
            corr.append('|'+label+'|'+'|'.join(f'{value(late,k):.4f}' for k in ['seen_rate','mse_seen','mse_unseen','corr_R','corr_C','corr_V'])+'|')
            for i in range(1,21):
                summary.append(dict(split=sp,method=label,k=i,**{k:value(lambda t:t==i,k) for k in ('mse','seen_rate','R','C','V')}))
        result+=['','|Late phase|Fraction reached before|MSE with reach history|MSE without|Error–R correlation|Error–C correlation|Error–V correlation|',
                 '|---|---:|---:|---:|---:|---:|---:|',*corr,'']
    result+=['## Training diagnostics','','|Estimator|First loss|Final loss|Validation energy first / final|Final test energy|',
             '|---|---:|---:|---:|---:|']
    for label in METHODS:
        t=[r for r in train if r['method']==label]
        def mean(k,idx):
            return np.mean([r[k] for r in t if r['epoch']==idx and r[k] is not None])
        result.append(f"|{label}|{mean('train_loss',1):.4f}|{mean('train_loss',11):.4f}|{mean('validation_energy',1):.4f} / {mean('validation_energy',11):.4f}|{mean('test_energy',11):.4f}|")
    save_csv('e05_curve.csv',summary)
    write("e05.md",'\n'.join(['# E05 post-hoc exploration','',
        'Evaluation 2026121911, training 42–46, 256 tasks each for ID and OOD, K=20, H=75. History is kept across episodes. R, C and V for the first episode and episodes 16–20 are per-episode values, and V is in %. Each method receives the history it produced itself. This is the 32-dimensional MSE of the one sample used for the actual action; inference variance is separated in the [same-history analysis](matched.md).',
        '','[Per-episode re-aggregation of raw data](episodes.csv) · [Estimation error and performance](e05_by_seed.csv) · [Training history](learning.csv) · [Full adaptation curves](../reports/episodes.md)','',
        'Reached indicates whether the goal was reached at least once before that episode started. Correlation is the simple mean of Pearson coefficients computed per task within the same seed and episode. Group sizes differ and reaching depends on actions, so it cannot be interpreted as a causal effect.','',
        *result,'','The absolute sizes of per-model losses are not compared directly. The 11th epoch contains the last batches truncated to match the transition count. E05 validation happens only twice, at the first episode and at the final point, so convergence is hard to judge.']))

def run():
    data,rows,train=read_all()
    verdicts,pairs=screen(data)
    describe(rows,train)
    cross=analyze()
    matched_ready = all(len(v['complete']) == 5 for v in cross.values())
    if matched_ready:
        explore()
    now=kst()
    student_files = sorted(f"{name.split('.')[0]}/{seed}/{sp}" for (sp,name),runs in data.items()
                           if name.startswith('student_') and name.endswith('.sample8') for seed in runs)
    status={'rules':verdicts,'matched':cross,'student_files':student_files}
    old=REPORT/'state.json'
    prior=json.loads(old.read_text()) if old.exists() else {}
    changes=[f'{k} → {v}' for k,v in verdicts.items() if prior.get("rules",{}).get(k)!=v]
    for sp,v in cross.items():
        if prior.get("matched",{}).get(sp)!=v:
            changes.append(f"{sp} same-history verification {len(v['complete'])}/5 · E07 {v['E07']} · E08 {v['E08']}")
    new = sorted(set(student_files) - set(prior.get('student_files',[])))
    lost = sorted(set(prior.get('student_files',[])) - set(student_files))
    changes.extend(f'Final evaluation verification complete · {item}' for item in new)
    changes.extend(f'Earlier evaluation disappeared · {item}' for item in lost)
    if changes:
        review="## "+now.strftime('%Y-%m-%d %H:%M KST')+"\n\n"+"\n".join('- '+c for c in changes)
        log=REPORT/'events.md'
        write('events.md',(log.read_text() if log.exists() else '# Verdict change log\n')+'\n'+review+'\n')
    d4=verdicts["E04"]
    ready = all(len(data.get((sp,f"student_{tag}.sample8"),{}))==3
                for sp in SPLITS for tag in ("goal","raw"))
    next_steps = [
        "# Next review · E04", "",
        "Final ID·OOD of the 6 Students obtained. Awaiting independent review." if ready else "Waiting for the 6 final evaluation pairs. Transfer is not judged from training curves.", "",
        "|Training seed|goal ID|goal OOD|raw ID|raw OOD|","|---|---|---|---|---|"]
    for seed in range(42,45):
        cells=["complete" if seed in data.get((sp,f"student_{tag}.sample8"),{}) else "waiting"
               for tag in ("goal","raw") for sp in SPLITS]
        next_steps.append(f"|{seed}|"+'|'.join(cells)+'|')
    next_steps.extend(["",f"Rule verdict {d4} · {verdicts['E04_next']}", "",
        "1. In the [plan](../../../../research/protocols/20261217_student_eval.md) and [per-seed episodes](episodes.csv), verify the sample8 contrast and identical tasks, budgets and total transitions.",
        "2. In the [differences](contrasts.csv), check the per-model signs, ID safety and OOD return. Keep episode as an auxiliary analysis.",
        "3. If the direction differs from the frozen-Teacher result, first review the policy's history path and whether the Student uses z. If the direction is the same, separate low inference accuracy from policy sensitivity.",
        "4. Give Fable the protocol, raw-data summary and code, and verify the points it raises. No automatic expansion before review. Record counterexamples and next actions in the [decision log](../../../../research/DECISION_LOG.md)."])
    write("queue.md",'\n'.join(next_steps))
    items=[f'# Research journal · {now:%Y-%m-%d %H:%M} KST','',
          '[Reports by hypothesis](REPORTS.md) · [W&B guide](../../../../research/WANDB.md) · [Research synthesis](../../../../research/SYNTHESIS.md) · [Status changes](events.md) · [Registered comparisons](contrasts.csv) · [E05 post-hoc analysis](e05.md) · [E07·E08](matched.md) · [Run status](../reports/status.md)','',
          'Automatically computed verdicts are review material. New training or changes to paper claims go through independent review and raw-data checks.','',
          '## Reviewed evidence and registered verdicts','',
          f"- Re-verified fact · In E01 and E06, in the first episode on ID, the policy using an estimated sample had a higher violation rate than with an independent goal. On OOD it was not consistent across seeds.",
          f"- Scope of refutation · The GMM4 advantage at the current 813 updates is {verdicts['E05_gmm4_vs_gmm1']}. A verdict on multimodality in general is withheld.",
          f"- Reduced uncertainty · Whether the interval of the violation-rate difference between E06 fixed noise and IID is within ±5%p: ID {verdicts['E06_tape_equivalence_ID']}, OOD {verdicts['E06_tape_equivalence_OOD']}.",
          '- Unexpected phenomena · The late sample error of GMM4, the ID/OOD rank reversal of FM, and the difference in early and late direction of goal-code projection are being tracked.',
          f"- Stopped · The E02 expansion verdict is {verdicts['E02_expand']}. The violation rate rose in 2 of 3 seeds.",
          f"- Scope of claim · E04 is {d4}. {verdicts['E04_next']}. Observations with the frozen Teacher and evidence from independent Students are reported separately.",
          '- Researcher decision · Additional Student training is on hold until the E04 results are reviewed.' if len(data.get(('OOD','student_goal.sample8'),{}))<3 or len(data.get(('OOD','student_raw.sample8'),{}))<3 else '- Researcher decision · Whether to expand is decided after checking ID·OOD of all E04 seeds and the independent review.',
          '','## Verdict table','','|Comparison|Result|','|---|---|']
    items.extend(f'|{k}|{v}|' for k,v in verdicts.items())
    for sp,v in cross.items():
        items.append(f"|{sp} E07 / E08 · {len(v['complete'])}/5|{v['E07']} / {v['E08']}|")
    items+=['','## Changes in this update','']+(['- '+x for x in changes] if changes else ['No verdict has changed since the previous aggregation. Change times are preserved in the status change log.'])
    if matched_ready:
        items.extend(['','## Post-hoc exploration results checked on December 17','',
                      'On identical history, the OOD distribution score of FM improved, but the mean-sample error advantage disappeared. GMM4 gave little weight to the component near the correct answer. The heterogeneity across the 5 seeds and alternative explanations are covered in the synthesis document.'])
    log=REPORT/'events.md'
    daily=[v for v in log.read_text().split('## ') if v.startswith(now.strftime('%Y-%m-%d'))] if log.exists() else []
    items.extend(['','## Cumulative changes today',''] + (['### '+v for v in daily] or ['No verdict or final evaluation file changed today.']))
    items.extend(['', '[E04 review queue](queue.md) · [All episodes](episodes.csv)'])
    if matched_ready:
        items.extend(['', '[History and estimator decomposition](decomposition.md) · [Cross-evaluation figure](matrix.png) · [Adaptation curves](adaptation.png)'])
    write('today.md','\n'.join(items))
    # All links in the live daily document are relative to its directory.
    write(f'daily/{now:%Y-%m-%d}.md','\n'.join(items).replace('](','](../'))
    snapshot=sha(REPORT/'inputs.csv')
    for sp in SPLITS:
        for s in cross[sp]['complete']:
            snapshot+=' '+sha(ROOT/'matched'/str(s)/f'scores_{sp}.npz')
    write("state.json",json.dumps(dict(status,inputs=snapshot),ensure_ascii=False,indent=2))
    render(status)
    print(now.isoformat(),len(changes),'updates',cross,flush=True)

def fingerprint():
    files=[p for pat in ('out/*/ID.npz','out/*/OOD.npz','matched/*/*.npz','first/*/*.npz','reports/seeds.csv','bw/training/*/config.json') for p in ROOT.glob(pat)]
    return kst().date(), sorted((str(p),p.stat().st_mtime_ns) for p in files if p.is_file())

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--watch',action="store_true")
    arg.add_argument('--publish-local',action='store_true', help='Mirror verified results to loopback W&B')
    args=arg.parse_args()
    (REPORT/'daily').mkdir(exist_ok=True,parents=True)
    lock=(REPORT/'watch.lock').open('a')
    if args.watch:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prev=None
    publishing=None
    pending=False
    retry_at=0
    while True:
        try:
            state=fingerprint()
            if state!=prev:
                with (REPORT/'refresh.lock').open('a') as refresh:
                    fcntl.flock(refresh,fcntl.LOCK_EX)
                    run()
                prev=state
                pending=args.publish_local
                (REPORT/'error.txt').unlink(missing_ok=True)
            if publishing is not None and publishing.poll() is not None:
                if publishing.returncode:
                    pending=True
                    retry_at=time.time()+300
                    write("publish_error.txt","Local W&B pending. See logs/publish.log")
                else:
                    (REPORT/'publish_error.txt').unlink(missing_ok=True)
                    render(json.loads((REPORT/'state.json').read_text()))
                publishing=None
            if pending and publishing is None and time.time()>=retry_at:
                with (ROOT/'logs/publish.log').open('a') as log:
                    publishing=subprocess.Popen([sys.executable,str(Path(__file__).with_name('publish.py'))],
                                                stdout=log,stderr=subprocess.STDOUT)
                pending=False
        except Exception:
            write('error.txt',traceback.format_exc())
            if not args.watch:raise
            traceback.print_exc()
        if not args.watch or (REPORT/'STOP').exists():break
        time.sleep(15)
