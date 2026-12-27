"""Check local receipts and expose exactly one final report per completed hypothesis."""
import fcntl
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from results import *
import notify_chat as chat

def checked_text(e, report, info):
    """Enrolled reports must satisfy the same verdict check as the review watcher."""
    text='\n'.join(report)+'\n'
    if (ROOT/'chat/main-review'/f'{e}.json').is_file():
        verdict=info.get('verdict')
        if not isinstance(verdict,str) or not verdict.strip() or verdict not in text:
            raise ValueError(f'{e} verdict text check failed, aborting before publication')
    return text


def finalize(e,review):
    d=outdir(e)
    info=json.loads((d/'check.json').read_text())
    for name,sha in info['sha256'].items():
        assert hashlib.sha256((ROOT/'raw'/name).read_bytes()).hexdigest()==sha
    from belief_specs import SPECS
    TASK.update({i: item[0]+' Belief' for i,item in SPECS.items()})
    TASK.update(E63='DarkPoint commitment', E64='XLand commitment')
    TASK.update(E65='XLand actor transfer', E66='DarkPoint actor transfer', E67='XLand Transformer')
    TASK['E68']='DarkPoint temporal noise'
    TASK['E69']='DarkPoint P1 distillation'
    from screen_spec import TASKS
    TASK.update({'E'+str(i):t[0]+' transfer' for i,t in TASKS.items()})
    from commit_specs import TASKS as commitment_tasks
    TASK.update({'E'+str(i):t[0]+' commitment' for i,t in commitment_tasks.items()})
    from prefix_spec import TASKS as prefix_tasks
    TASK.update({f"E{i}": t[0]+" Full history" for i,t in prefix_tasks.items()})
    TASK['E91']='Push goal control'
    from control_spec import SOURCE
    TASK.update({f'E{i}': prefix_tasks[src][0]+' goal control' for i,src in SOURCE.items()})
    from feedback_spec import ENV
    TASK.update({f'E{i}': prefix_tasks[src][0]+' estimated feedback' for i,src in ENV.items()})
    TASK['E113']='Reacher10 ordered progress'
    TASK.update(E114='Reacher10 context control', E115='Push phase control')
    TASK.update(E116='HiddenRoute history and projection', E117='Reacher10 current estimate')
    TASK['E118']='Reacher5 current goal'
    TASK.update(E119='Reacher4 current goal', E120='HiddenRoute success memory')
    TASK['E121']='HiddenRoute first success'
    TASK.update(E122='HiddenRoute replication', E123='Matched reward probes')
    TASK['E124']='Context and loss'
    TASK['E125']='Context VAE'
    TASK['E126']='VAE decoder'
    TASK.update(E127='Reader reliability', E128='Joint decoder ablation', E129='First location memory')
    TASK.update(E130='HiddenRoute code outcomes', E131='DarkPoint code outcomes')
    from transfer_outcome_spec import ENV as transferred
    TASK.update({f'E{i}': prefix_tasks[src][0]+' code outcomes' for i,src in transferred.items()})
    from partial_spec import ENV as partial_tasks
    TASK.update({f'E{i}': prefix_tasks[src][0]+' partial context' for i,src in partial_tasks.items()})
    TASK.update(E141='HiddenRoute estimator history', E142='DarkPoint estimator history', E144='HiddenRoute failure evidence')
    TASK.update(E148='HiddenRoute excluded mass replication', E149='HiddenRoute decision replication', E150='HiddenRoute repair replication')
    TASK.update(E152='HiddenRoute fresh maps', E153='HiddenRoute learned correction')
    TASK.update(E154='HiddenRoute matched aggregation', E155='HiddenRoute closed loop aggregation')
    TASK['E158']='HiddenRoute AllMax new maps'
    TASK['E161']='DarkPoint scoring replication'
    TASK.update(E162='Alchemy EventTransfer',E163='XLand EventTransfer')
    TASK['E164']='XLand matched history'
    from evidence_spec import env as evidence_env
    for i in range(165,173):
        TASK[f'E{i}']=prefix_tasks[evidence_env(i)][0]+(' memory content' if i<169 else ' memory access')
    TASK.update(E173="HiddenRoute command length", E174="HiddenRoute matched risk",
                E175="HiddenRoute matched labels", E176="Alchemy matched labels")
    TASK['E160']='DarkPoint valid maps and evidence'
    TASK['E159']='DarkPoint AllMax transfer'
    TASK['E157']='HiddenRoute AllMax proposal count'
    TASK['E156']='HiddenRoute AllMax proposal source'
    TASK['E151']='HiddenRoute matched failure forks'
    TASK.update(E145='HiddenRoute excluded mass', E146='HiddenRoute belief decision', E147='HiddenRoute selective repair')
    from parity_spec import TASK as parity_tasks
    TASK.update({f'E{i}': t[0]+f' H{t[3]} matched labels' for i,t in parity_tasks.items()})
    TASK['E210']='MetaFrozenLake ASTEROID replay'
    from intervention_spec import BASE as extra_studies,label as intervention_label
    TASK.update({f'E{i}':intervention_label(i) for i in extra_studies})
    from success_spec import BASE as success_studies,label as success_label
    TASK.update({f'E{i}':success_label(i) for i in success_studies})
    TASK['E211']='HiddenRoute cross success'
    from cross_recheck import BASES as cross_bases, label as cross_label
    TASK.update({f'E{i}':cross_label(i) for i in cross_bases})
    from matched_spec import BASE as study_base,label as study_label
    TASK.update({f'E{i}':study_label(i) for i in study_base})
    TASK['E232']='Alchemy latent training controls'
    TASK['E233']='DarkPointCorners seed handoff'
    TASK['E234']='DarkPoint seed handoff'
    TASK['E235']='Ambiguous Door interaction evidence'
    TASK['E240']='Ambiguous Door observed displacement'
    TASK['E334']='DarkRoom Exposure'
    TASK['E335']='DarkRoom Bridge'
    TASK['E336']='DarkRoom Feedback'
    TASK['E337']='DarkRoom Access'
    TASK['E338']='DarkRoom CrossSeed'
    TASK['E339']='DarkRoom Restore'
    TASK['E340']='DarkRoom Transfer'
    TASK['E341']='Alchemy fullset'
    TASK['E351']='DarkRoom location'
    TASK['E352']='DarkRoom handoff'
    TASK['E353']='DarkRoom persistence'
    TASK['E389']='Push Bar failure ranking'
    TASK['E388']='Push Bar profile'
    TASK['E387']='Push Bar exposure'
    TASK['E386']='Push Bar scale'
    TASK['E385']='Push Bar guidance'
    TASK['E384']='DarkRoom support'
    TASK['E383']='Alchemy representative'
    TASK['E382']='Alchemy older'
    TASK['E381']='DarkRoom adjacent'
    TASK['E380']='DarkRoom escape'
    TASK['E379']='Push Bar height'
    TASK['E378']='Alchemy rank'
    TASK['E377']='Alchemy vote'
    TASK['E376']='Alchemy transfer'
    TASK['E375']='Alchemy color'
    TASK['E374']='Alchemy null'
    TASK['E373']='Alchemy replan'
    TASK['E372']='Alchemy persistence'
    TASK['E371']='DarkRoom radius'
    TASK['E370']='DarkRoom fork'
    TASK['E369']='DarkRoom axis'
    TASK['E368']='DarkRoom redraw'
    TASK['E367']='DarkRoom novelty'
    TASK['E366']='Push Bar candidates'
    TASK['E365']='Push Bar fusion'
    TASK['E364']='Push Bar timing'
    TASK['E363']='Push Bar commands'
    TASK['E362']='Alchemy mass'
    TASK['E361']='Alchemy rank'
    TASK['E360']='Alchemy public ties'
    TASK['E359']='Alchemy ties'
    TASK['E358']='Alchemy lookahead'
    TASK['E357']='DarkRoom direction'
    TASK['E356']='DarkRoom frontier'
    TASK['E355']='DarkRoom exclusion'
    TASK['E354']='DarkRoom temporal'
    TASK['E350']='Alchemy reveal'
    TASK['E349']='Alchemy refresh'
    TASK['E348']='Alchemy continuity'
    TASK['E347']='Alchemy variation'
    TASK['E346']='Alchemy scarcity'
    TASK['E345']='Alchemy selection'
    TASK['E344']='Alchemy signal'
    TASK['E343']='Alchemy routing'
    TASK['E342']='Alchemy recovery'
    TASK['E333']='DarkRoom Paths'
    TASK['E332']='DarkRoom Twins'
    TASK['E331']='DarkRoom centroid'
    TASK['E330']='DarkRoom Hard prefix repair'
    TASK['E329']='DarkRoom phase'
    TASK['E328']='DarkPoint suffix control'
    TASK['E327']='DarkPoint supported goal'
    TASK['E326']='DarkPoint original maps'
    TASK['E325']='DarkPoint matched switches'
    TASK['E324']='DarkRoom Easy Hard sample spread'
    TASK['E323']='DarkPoint public options'
    TASK['E322']='DarkPoint hazard options'
    TASK['E321']='DarkPoint hazard path'
    TASK['E320']='Push Bar response detail'
    TASK['E319']='Push Bar assignment'
    TASK['E318']='Push Bar free'
    TASK['E317']='Push Bar branch'
    TASK['E316']='Push Bar probe'
    TASK['E315']='Push Bar pool'
    TASK['E314']='Push Bar mask'
    TASK['E313']='Push Bar frame'
    TASK['E312']='Push Bar reset'
    TASK['E311']='Push Bar action and environment'
    TASK['E310']='Reacher3 memory'
    TASK['E309']='Reacher2 prior'
    TASK['E308']='Reacher2 reveal'
    TASK['E307']='Reacher2 geometry'
    TASK['E306']='Push Bar matched'
    TASK['E305']='Push Bar distance'
    TASK['E304']='Push Bar twins'
    TASK['E303']='Push Bar transfer'
    TASK['E302']='Push Bar matching'
    TASK['E301']='Push Bar context'
    TASK['E300']='Alchemy nested'
    TASK['E298']='Alchemy consistency'
    TASK['E297']='Alchemy adaptive'
    TASK['E296']='Alchemy bound'
    TASK['E295']='Alchemy direction'
    TASK['E294']='Alchemy paired reaction'
    TASK['E292']='Alchemy feedback'
    TASK['E291']='Alchemy choice'
    TASK['E290']='DarkPoint paired residual'
    TASK['E289']='DarkPoint residual action'
    TASK['E287']='DarkPoint channel memory'
    TASK['E286']='DarkPoint key search'
    TASK['E285']='DarkPoint delayed reward · offline'
    TASK['E284']='DarkPoint collector training'
    TASK['E283']='DarkPoint shared failures · offline'
    TASK['E282']='DarkPoint matched collectors'
    TASK['E281']='DarkPoint archive transfer · offline'
    TASK['E280']='DarkPoint loss rank · offline'
    TASK['E279']='DarkPoint FM factors · offline'
    TASK['E278']='DarkPoint training first hit · offline'
    TASK['E277']='DarkPoint estimator vs collector · offline'
    TASK['E276']='DarkPoint first success center'
    TASK['E275']='First success response · offline'
    TASK['E274']='HiddenRoute conditional shape'
    TASK['E273']='HiddenRoute first progress'
    TASK['E272']='Door first reaction'
    TASK['E271']='Door FM noise schedule'
    TASK['E270']='Door deterministic controls'
    TASK['E269']='Door SCOUT spatial feedback'
    TASK['E267']='Door SCOUT response'
    TASK['E262']='Door SCOUT baseline'
    TASK['E260']='Door contact pairing'
    TASK['E258']='Door sensor transfer'
    TASK['E256']='Door observed feedback'
    TASK['E241']='Ambiguous Door verifier transfer'
    cross_bases={**cross_bases,**study_base,232:209,233:179,234:178}
    from fixed_trial import BASE as fixed_base
    cross_bases.update(fixed_base)
    for number,title in ((252,'XLand latent dynamics'),(253,'SymbolicAlchemy latent dynamics'),(254,'XLand code access'),(255,'SymbolicAlchemy code access')):
        if (ROOT/'reports'/f'E{number}'/'manifest.json').exists():
            cross_bases[number]=191 if number in (252,254) else 209
            TASK[f'E{number}']=title
    for i in fixed_base:
        file=ROOT/'reports'/f'E{i}'/'manifest.json'
        if file.exists():TASK[f'E{i}']=json.loads(file.read_text())['comparison_suite']
    if int(e[1:]) in cross_bases or e in ('E211','E235','E240','E241','E256','E258','E260','E262','E267','E269','E270','E271','E272','E273','E274','E275','E276','E277','E278','E279','E280','E281','E282','E283','E284','E285','E286','E287','E289','E290','E291','E292','E294','E295','E296','E297','E298','E300','E301','E302','E303','E304','E305','E306','E307','E308','E309','E310','E311','E312','E313','E314','E315','E316','E317','E318','E319','E320','E321','E322','E323','E324','E325','E326','E327','E328','E329','E330','E331','E332','E333','E334','E335','E336','E337','E338','E339','E340','E341','E342','E343','E344','E345','E346','E347','E348','E349','E350','E351','E352','E353','E354','E355','E356','E357','E358','E359','E360','E361','E362','E363','E364','E365','E366','E367','E368','E369','E370','E371','E372','E373','E374','E375','E376','E377','E378','E379','E380','E381','E382','E383','E384','E385','E386','E387','E388','E389') or int(e[1:]) in parity_tasks or int(e[1:]) in extra_studies or int(e[1:]) in success_studies:
        entries=json.loads((d/'entries.json').read_text())
    elif e in ('E173','E174','E175','E176','E141','E142','E144','E145','E146','E147','E148','E149','E150','E151','E152','E153','E154','E155','E156','E157','E158','E159','E160','E161','E162','E163','E164','E165','E166','E167','E168','E169','E170','E171','E172') or int(e[1:]) in partial_tasks or int(e[1:]) in transferred or e in ('E127','E128','E129','E130','E131'):
        from residual_report import records
        entries=records(int(e[1:]))
    elif e=='E126':
        from decoder_jobs import jobs as decoder_jobs
        entries=decoder_jobs()
    elif e=='E125':
        from vae_jobs import jobs as vae_jobs
        entries=vae_jobs()
    elif e=='E124':
        from context_jobs import jobs as context_jobs
        entries=context_jobs()
    elif e=='E123':
        from reward_probe_report import jobs as probe_jobs
        entries=probe_jobs()
    elif e=='E122':
        from reward_rep_report import jobs as rep_jobs
        entries=rep_jobs()
    elif e=='E121':
        from route_anchor_report import jobs as anchor_jobs
        entries=anchor_jobs()
    elif e=='E120':
        from route_memory_report import jobs as memory_jobs
        entries=memory_jobs()
    elif e=='E119':
        from reacher4_report import jobs as four_jobs
        entries=four_jobs()
    elif e=='E118':
        from reacher5_report import jobs as five_jobs
        entries=five_jobs()
    elif e in ('E116','E117'):
        from usage_report import jobs as usage_jobs
        entries=usage_jobs(int(e[1:]))
    elif e in ('E114','E115'):
        from control_checks_report import jobs as diagnostic_jobs
        entries=diagnostic_jobs(int(e[1:]))
    elif e=='E113':
        from reacher10_report import jobs as reach_jobs
        entries=reach_jobs()
    elif int(e[1:]) in ENV:
        from feedback_report import jobs as feedback_jobs
        entries=feedback_jobs(int(e[1:]))
    elif int(e[1:]) in SOURCE:
        from control_report import jobs as control_jobs
        entries=control_jobs(int(e[1:]))
    elif e=='E91':
        from push91_report import runs
        entries=runs()
    elif int(e[1:]) in prefix_tasks:
        from prefix_report import jobs as prefix_jobs
        entries=prefix_jobs(int(e[1:]))
    elif int(e[1:]) in commitment_tasks:
        from commit_report import jobs as commitment_jobs
        entries=commitment_jobs(int(e[1:]))
    elif int(e[1:]) in TASKS:
        from screen_report import jobs_screen
        entries=jobs_screen(int(e[1:]))
    elif e=='E69':
        from e69_report import jobs69
        entries=jobs69()
    elif e=='E68':
        from e68_report import jobs68
        entries=jobs68()
    elif e in ('E65','E66','E67'):
        from transfer_report import entries as transfer_entries
        entries=transfer_entries(e)
    elif e in ('E63','E64'):
        from commitment_report import jobs as commitment_jobs
        entries=commitment_jobs(e)
    elif e in SPECS:
        # Long-running report workers own the version of the specification they loaded.
        main = sys.modules.get('__main__')
        if Path(getattr(main,'__file__','')).name == 'belief_report.py':
            belief_entries = main.entries
        else:
            from belief_report import entries as belief_entries
        entries=belief_entries(e)
    elif e in ('E53','E54'):
        from grid_report import grid_jobs
        entries=grid_jobs(e)
    elif e in ('E51','E52'):
        from reuse_report import jobs_reuse
        entries=jobs_reuse(e)
    elif e=='E50':
        from e50_report import jobs50
        entries=jobs50()
    elif e=='E49':
        from e49_report import jobs49
        entries=jobs49()
    elif e=='E48':
        from e48_report import jobs48
        assert len(info["training_files"]) == 3
        for name,sha in info["training_files"].items():
            assert hashlib.sha256((ROOT/"models"/e/name).read_bytes()).hexdigest()==sha
        entries=jobs48()
    elif e=='E47':
        from e47_report import jobs47
        entries=jobs47()
    elif e=='E46':
        from e46_report import jobs46
        entries=jobs46()
    elif e=='E45':
        from e45_report import jobs45
        entries=jobs45()
    elif e=='E44':
        from e44_report import jobs44
        entries=jobs44()
    elif e=='E42':
        from e42_report import jobs42
        entries=jobs42()
    elif e=='E43':
        from e43 import jobs43
        entries=jobs43()
    elif e=='E41':
        from e41_report import jobs41
        entries=jobs41()
    elif e=='E40':
        from e40_report import jobs40
        entries=jobs40()
    elif e=='E32':
        from e32_report import jobs32
        entries=jobs32()
    elif e=='E33':
        from e33_report import jobs33
        entries=jobs33()
    elif e=='E34':
        from e34_report import jobs34
        entries=jobs34()
    else:
        entries=jobs(e,load(e)[3])
    pending=0
    for meta,rows in entries:
        receipt_path=ROOT/'reports/wandb'/(meta['id']+'.json')
        if (int(e[1:]) in cross_bases or e in ('E211','E235','E240','E241','E256','E258','E260','E262','E267','E269','E270','E271','E272','E273','E274','E275','E276','E277','E278','E279','E280','E281','E282','E283','E284','E285','E286','E287','E289','E290','E291','E292','E294','E295','E296','E297','E298','E300','E301','E302','E303','E304','E305','E306','E307','E308','E309','E310','E311','E312','E313','E314','E315','E316','E317','E318','E319','E320','E321','E322','E323','E324','E325','E326','E327','E328','E329','E330','E331','E332','E333','E334','E335','E336','E337','E338','E339','E340','E341','E342','E343','E344','E345','E346','E347','E348','E349','E350','E351','E352','E353','E354','E355','E356','E357','E358','E359','E360','E361','E362','E363','E364','E365','E366','E367','E368','E369','E370','E371','E372','E373','E374','E375','E376','E377','E378','E379','E380','E381','E382','E383','E384','E385','E386','E387','E388','E389') or int(e[1:]) in success_studies or int(e[1:]) in parity_tasks or int(e[1:]) in extra_studies or e in ('E173','E174','E175','E176','E141','E142','E144','E145','E146','E147','E148','E149','E150','E151','E152','E153','E154','E155','E156','E157','E158','E159','E160','E161','E162','E163','E164','E165','E166','E167','E168','E169','E170','E171','E172','E113','E114','E115','E116','E117','E118','E119','E120','E121','E122','E123','E124','E125','E126','E127','E128','E129','E130','E131') or int(e[1:]) in partial_tasks or int(e[1:]) in transferred or int(e[1:]) in ENV or int(e[1:]) in SOURCE or e=='E91' or int(e[1:]) in prefix_tasks or int(e[1:]) in commitment_tasks or int(e[1:]) in TASKS or e in SPECS or e in ('E49','E50','E51','E52','E53','E54','E63','E64','E65','E66','E67','E68','E69')) and not receipt_path.exists():
            pending+=1
            continue
        receipt=json.loads(receipt_path.read_text())
        assert receipt['length']==len(rows) and receipt['sha']==meta['config']['data_sha256']
    reviewfile=ROOT/'checks'/f'{review}-review.md'
    reviewed=reviewfile.exists() and reviewfile.stat().st_size>130 and 'limit' not in reviewfile.read_text()[:80].lower()
    reviewed_text=f'[Fable original text](../checks/{review}-review.md)' if reviewed else 'Fable response unverified. Only automatic verification results are provided.'
    with (ROOT/'refresh.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ready=json.loads((ROOT/'ready.json').read_text())
        if e not in ready:
            date=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%F %H:%M KST')
            report=(d/'draft.md').read_text().splitlines()
            extra=ROOT/'checks'/f'{e}-note.md'
            summary=extra.read_text() if extra.exists() else ''
            action=f"**Verification complete {date}** · no missing seeds · {info['runs']} local W&B runs verified · {reviewed_text}"
            if pending:
                action=f"**Verification complete {date}** · no missing seeds · local W&B {info['runs']-pending}/{info['runs']} verified, sync of the rest unverified · {reviewed_text}"
            report[1:1]=['',action,'',summary]
            file=f'reports/{e}.md'
            (ROOT/file).write_text(checked_text(e, report, info))
            size=len(info['sha256'])
            ready[e]=dict(file=file,completed=date,verified=size,target=size)
            write(ROOT/'ready.json',**ready)
        links=['# E23–E389 results by task family','', '[Pre-registration](../../../research/protocols/20261218_families.md) · [Local W&B]('+LINK+')','']
        for key,title in TASK.items():
            if key in ready:
                links.append(f"- [{key} {title}]({ready[key]['file']}) · {ready[key]['completed']}")
            elif key=='E29': links.append('- E29 goal-only experiment stopped · replaced by E30, which uses the full map')
            else: links.append(f'- {key} {title} · incomplete')
        (ROOT/'REPORTS.md').write_text('\n'.join(links)+'\n')
    # Only flag decisions for review. A stale index must never suppress a report.
    try:
        subprocess.run([sys.executable, str(REPO/'tools/check_research_queue.py'), '--write'],
                       timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        note("Review index refresh failed", exc)
    with (ROOT/'chat/notify.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        confirmed=chat.load(ROOT.parent/'action_match/chat/delivery.json')['thread']
        assert chat.load(ROOT/'chat/delivery.json')['thread']==confirmed==os.environ['CODEX_THREAD_ID']
        chat.tick(ROOT)
if __name__=='__main__': finalize(*sys.argv[1:])
