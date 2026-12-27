"""Local queue watchdog. Run only registered jobs. A review wakes the authorized chat."""
import fcntl,hashlib,subprocess as sub,sys,time
from main_review_watch import REPO,ROOT,paused,bound,log,chat,status
from check_research_queue import ids
D=ROOT/'reports/main-cycle'
# Explicit allowlist and immutable manifests. Do not execute text from a report.
JOBS={
    389:'18a8efe299e7ab55a8434a7311783c82a8f15674ce90b5ed978b025b0fe0e5a2',
    388:'febbed9ba1595a13de657e0e56e78d61568c6aee66a4e3cb6bbeb7b5f52d5de8',
    387:'03a2c3faada33dda00ac9ac48d781fd030d6e8f1b2ad112a632b29da50c7195b',
    386:'76a490edaad1348716a134ae33d733934c7c44be998334c6400ed3f887ae16df',
    384:'7f81a333e09189f562bbcdf65259f0dbbbf12f24d49cb271aa77de073e43fbc1',
    385:'8fd4fa54886bdc304e633a8769314ddc94d121d8489eb313fc53503c367166da',
    383:'4359c3c66f540d1e96fb279913866c5161238e228d6bea67d1b8f9f37d91ab05',
    382:'3e477b8ad197f5896612a4c3c2fb9ca4ececa90857b7b799cbde70c0bdb9bc5b',
    381:'ac2356227158a36246772c360dec14a1a811d15b6b743830ee4def51af448ce7',
    380:'30c67a36a8f91c07771d838e99cae33adec7a567cb82479bc208f82d7dc48425',
    379:'d20c96d5cd59a4f0a0262ecd1f65bf6c94726ea92f38fa89c9428cd5ff755120',
    378:'298273f5fd5892ee8e620c9fb8f385c54dfcb19d6263cc5787cd8ea01a186863',
    377:'a80cb0a981c71f911c7dc0a002069bb06950887362ba569f3e843e06e46e6ef2',
    376:'b075040093103da2dc2b8bdc6eda53cc0c58ce2e7671d2dd05056f326345d0c6',
    375:'727551187822c653082e17d5f2c9517507a2fcb8820bb89032b5ebe70b9803f5',
    374:'3fcfa1d33008071350d33be14767b364266eec9299e16511dc2c159179f8baa2',
    373:'1029102a8e482af31adb7bb2687270aed48fe7e63a15bf0176d71ec8e8916a26',
    372:'f02abf03e7caa50574d70a5e9aeb02798e0efd8a4d9710cc725167e134db16ae',
    371:'31cd4c4443a9781891ce027c399cd6b315bd16817d5917bcaac5bb20f1c80cd1',
    370:'04598cff13b34671293d3ec48bc27106292e8161def5f9b1d01f4a1624a7545f',
    369:'3a92b315a5e1e97cef489c0f13c76c8ab243af4a4a23f17700b57c9481ca93e3',
    368:'36b378d44a4ed34273fb6d4207f65662a2005395286bfef186aec651194bab4c',
    367:'a84c55b778633ce9d860cce29fdae75be2a82eda89d3c22f9c77a5ebd41fee2d',
    366:'aaf35ea292838818b5953120f180a314e0bb61266207d0868770a749f50e14e6',
    365:'d6cab4d88055b56a23de91d9e2af75b2cdeba47d75f5cb8b8b1b63fdd92fa7a6',
    364:'d10adb6f3f79b7d78bc23766bb54b7ea1d6a0d3cd31e16e813bfc3990df5e494',
    363:'9c8476c518bc1a71cc671f71463746fa4777a19fa21bb84731b7a6d2e8f00430',
    362:'bb6ef1042aa05f0645c2301be60ebd38369e72ef5149d0b804d57e2637b1d643',
    361:'90d2599eca23e926a8e31f4589a98d50cebded269208fbb97ccfce736554d304',
    360:'8272f3c41b78acc9abeb6fad15eeb82b39fe0c01cb08c5c0ea43e77bfb094799',
    359:'d0614b4c9092ee03e6316fc1fc57f1e18002dd04af2d708a29d02af4442b821b',
    358:'a74a10652f82680d45af78f818441d41e0e507ca5d5fad26722898f48211f208',
    357:'f7bd4cf611640b9144782e1f3373d53cc474fd3109af8ced1afc9a0cf32eeb52',
    356:'f1794e83c888955e6d931a97941d689ef5eefd910c1fa76c8dca66bec710abee',
    355:'12a582456b183a5061035408fd4702a1e4b4f0fc4cdfa4ed57880a8bded6f3a7',
    354:'f13c630d95eaaa5fed030d40026a24479e4a67bcdeab7b9534007459335aecc3',
    353:'062f126b30df0c342014b1fad2f7146f1e650d203b675dd790d4c4f55f24808b',
    352:'79a277212d8e7f0597c149f4017e0552edf65241cbcc99db8d0e855f78eb05de',
    351:'edb49ef52c26a8d8642bb0a0b9644ba002f6667147fa9cd38c1485d2e78e96c5',
    350:'2dc923a7754509ad1016e500712370922982bea4978660d36f7279bbc9cf66d4',
    349:'f2b5a0d123a6b1eff1107e2770f899337a0c0876fc43da80beaeb39053cd75dd',
    348:'eabee4093730eb47cfa10dba025f60911c5f26c8ddd0618a17e4e74751cd7958',
    347:'46c1dece6617fa79f28675448387f2bfceab24479cb8cd9aa7e84a99a4980007',
    346:'bb9e3e2cd071c4d737829d2a3aabb11fbd923f2848a27464e0c88c1cacccbf12',
    345:'d1efa3820f43d6078dbd61a498f7859e1f315fb0426cf982bf87a4712d4979ea',
    344:'eb979b4d8c18b4ab25a4736d52b097228da917d983d76f02e61a8924a6968a7f',
    343:'6b713e7ded8f297dc0077fce8058be85edb38780bffd29970f2e7d880dafdaa4',
    342:'b95122ad1dab907813be7706025d47e4dceb7e7333237e4394e1a46f887ec0ad',
    341:'59aa44ad183f372663a43f1348f0249e162d8b2a8ff8256f712b80896c34cb7e',
    340:'e153ebf0065b8a57679519c76ea70e12fc5022f38b8b68d6c78c9cc6b5b1090b',
    339:'390f0e94900da615f5938cdad69d8d8de11057899099e38bd9f6f1167d91bde9',
    338:'48022ce98648d1ea6f08809fbc2eaf853f5820e0e31eac0b0f7c9fc04381251a',
    337:'af1997109801cba1511fdefed58a949eb90c6e016b2e726f9a0b5e377d16c578',
    336:'e743de7c7be00cf82f4b25104acfb2f6313b00e9c43212bb47cbb9ba3f654a31',
    335:'6acd13d49af56db0a480469942ef07463e88cef5c6bd5d0dd8685880d80c548b',
    334:'bb3ea5ffaaeef952dfe24e4663b2efece40cb32f093e5e02d86bcc19b6981403',
    333:'e1b8cfd54cc1005860bc1e824026d34cd71187d5485902e1481ab9548575cdad',
    332:'83a25e6740895d409f5c9f3a7d7d3a3dcc682609a4aa23f2c069376e470fcb70',
    331:'5bf1ab7b21b3f9c6c903bacd5796dcffcc6561785260f8499553bf5fe07f6826',
    330:'fa009519feca835285f26cf239937b6837de9a1e4ee43b58716d549097bcf4a1',
    329:'a73052d792c764d42eab8d569c7cc4b56907d3a99a856fd27e8e917a00099b08',
    328:'62a036f0d5a7d33884934b50830fb97926f098530d465e2081836bbb8c6827d7',
    327:'9526915ee202ac4506dbe47d5e13729638b8456266b532edc1fb06ab8e244c9e',
    326:'f2155b5d70104e532a15a0ba9275fb357affb3790b002eee1639e7cd93420e6a',
    325:'5fd7837e9da51a2f63fbb57e358e9e10e9579c0dea0af5f4db00ac1ccdb352ba',
    324:'6388137a52d426c500844758d7a8a0b3cc02f0c71fbf5923e96bc8a32b3b339c',
    323:'de3465be78e62e75cec538a2c2a933de66e7834a52f223cab37845f732434fe9',
    322:'a5e4eb2b8dc8eba1f9173dec1266e7c7e1a19f7ab53525cb4027e290cc6ee6e0',
    321:'6aefa84b587ef51e6c0f3643552294c069b2ceba036671617664d395673b0977',
    320:'c7463c7e36fb96abae42bcfe8906136a9cbf11d1e0aa123c02c9bac067653cf6',
    319:'0e4171e0c90f1b5b29dc4f3fbf1c963f0fa72381051ae33fec60f7ed45b283dc',
    318:'4870179b427793231a1e0d074c378a992d2aa6417335fa2d9f831ecf5f45f007',
    317:'add067dbc69e409c92ba3c61fa952c62290d32c315e14258ba31da83771914fb',
    316:'9d953979b9a967c2d09b1d483f359d49a146eb25278aa3c21c6e6943134e7ba1',
    315:'b40b68e8901559e6b36d749ac26a63ad2fa996aa3a7a6a42bd4d9db9281e0723',
    314:'3d4c73f2d7bbb2b398e5fe5ccbf641cea8e0e78770ef3f750f0fcc194cfe2075',
    313:'4ae5c9325918482d4601029b86b79a41e77a67c73a6ca0bca97560875e5406a8',
    312:'b933858eef1fa796136a3c12fbd46f22bc4112d302bc9b6140a43bc39bc1699a',
    311:'308500235e619f77d75cb2da880c91ba80bc74ab7f253a2874e93a480b1ec64c',
    310:'0dc5575f7d307f2c12a84177c2e4245b3dd856ec78dbfee5f9bd3cfd427a9d67',
    309:'3d6f46d111173f5ca95783f1b78f695bb290e467d9d2ac89e7699928ba865e75',
    308:'28ec8e948d608db2d8fe9f82ebc85220357b248de1e3ff5a8f6cec4e37cff8c3',
    307:'b41dc700fc7d29d152d47521cb0d33c614d4c5ee47196fd311d5889c901c5fcc',
    306:'fc8929e938c2f08d02b923167874604b7f885e0492dc4510916d45a80a30e7f9',
    305:'d27da9606c88b7f41d82b6134fbc8a7432f85f5f2558dada458d724ed892e6e1',
    304:'8a5070c7c6255b9431026772f8192b9c1e9804c9d37d0f7305fc89ca4fa2f1de',
    303:'7d0ffaa8c5007e0265b24abdb8965ff3b036d502789f4f412fce8d495d70751a',
    302:'b55985fc0d96d58f3125684ce4fdafc7ad5ef8e1463d01f227504f5a10f5657e',
    301:'880286cf4a5156801c701bd5350c9871ba9d39f702145e95034cae189dbdeeb7',
    300:'f5428aca2217ee88aab81ecd6faab9708764cd8af4534e510a053280dd335195',
    298:'abbcf801eedce0c769e27d864e96109bb2cc0b412988e9c776024abfd568c504',
    297:'85ea644d344f601b8079130e4e0bec7e02bea8c7f7f4bbd3ec36a5c174f9425f',
    296:'8c4e5571a3c46558643746c828a48bbfdf285ab1b7f17990fb0eb6429d740e0a',
    295:'6527eeaa0a4a80db0b5943d1ad6098a72d2d9c954d8802baa9464dda838cd5bc',
    294:'52064016859c4cc5f20cd8979bc07e0003fdd572374d5d7649f274ccc43bf9ba',
    292:'745c961e940e20c0e8852db18e78db540f06ae1d9cf4bf3015f9aea07a2a1e5b',
    291:'4e9a48aacf5c6a50667972e7fb4be1fe133505d2876b0b786b191bc2e9096e7b',
    290:'2ef95eb7dacae796c7a5b75610b5a5cae5264ca3fa4c6d6cd6c293e15ed9e98c',
    289:'bdf8b4fa98eb475139765fe8c64537bbb31f5d997ccfbf7c3a4434b0c99468d0',
    287:'9bbf0ca09f32b7ba937509290370090e15eeb8fce8b1cb0f7d4cee780bb6cb0a',
    286:'82f9c06f7a572859e7bf199d2b379d5d713cc67c946f42441c28b9f508bec004',
    285:'1f303f6f5fb51ee1d6475d7ea8b340e1eb0363f071cbd129043259921f873087',
    284:'847b7d1204e191ac276ecd950be274753deed786456ce968c2008322a7e490ef',
    283:'34ea70b175fcfba31c5e5314f9a69b0aa5c4b8b87a82444a742bc2ce6eb6c23c',
    282:'c9bc06283bbc248e1af042710d24cdd31a986f1d98bbfa17ea5bcec0168fa80e',
    281:'437d2e58addf2cfd1c39a4f62911d496455e22b1056c1f6ae3575bcbe7343c31',
    280:'70ada8f652fc2f1f8b05b15db10faba2578dc316a94a4d7bba3bf62291be2488',
    279:'6fe41699c784fa7c2aa080b035564b1ec5b7b7d917397a736646457e50cc34ca',
    278:'caae8f65d37517f16e91388bd9747cd503e446dcb3e8c7505dd6ca299c7ef645',
    277:'4a2da586e784d317f587fd9dc89ae16cb187edd14e0b51bf09c6aaa292dba3c1',
    276:'e27fd658c9c6a191e55411e3fe2353a42520efedd7975f2660857fa44895c2b2',
    275:'44c8f777a59fa64640a05563bd4a4eb717a52e7fcdfc8dc61af2e61c0455dd9a',
    274:'1b0d4b794667c0ed73d649d1cb0a042207bc8bc385aa5a8d544a28fbf79b5c07',
    273:'064b206ae661224505382f3a14fc398fbc486188901b11d12060c300281d2d2a',
    272:'c1829d104b97b72c59cd96418e9fa663b8514ef8d05645263d219aef8a13a0fd',
    271:'952503a8730c63a1a2dae341d2f718c5c4f28352375084cd69dd7d270f132fe2',
    270:'d0484119703cc1fd83c06cb1021d7975a155cd81f948302e8e8608193fe8c726',
    269:'474f3edd024b37ae43ac61e9fb2a67d4f9689059e6524336484643114029aab6',
    267:'41cb8ba9743f7fb14c9635eee0fae553cd5d9f4bcc5e6fc27cc8e641a217f0b5',
    262:'e39860b9614f6e253f4fcb881e9c71a42655ccd1ac5ab730b2cdfcf7fcdc3da1',
    254:'9935cd671a44baf8fd17922faa7c09c8cabae6331a2543a79a4a2dfb1e23bbe4',
    255:'2f1b3ab2a3f6c850e6c66448704726755bddbb2059c57bfc90fce9369ca7807a',
    256:'0bf05dceeeb61e36f3c5fabe57f00e3cd7271c306e4d60821161a16a81cf5314',
    258:'bd21e2f6d85fdfbb5516d03832110ae3879f22a6b37c7088ea0cfdd6d5224cc6',
    260:'da83f2153b25ab660670d43c690850cf0c0cc53aef2a87fd654bee5f09c594d1',
}
def fit_counts(root,experiment,seeds,methods):
    # Count saved fits even before the remote seed archive has arrived.
    counts=[]
    for seed in seeds:
        if (root/'raw'/f'{experiment}-{seed}.npz').is_file():
            counts.append(len(methods))
            continue
        saved=set()
        try:
            with (root/'logs'/f'{experiment}-{seed}.log').open(errors='replace') as src:
                for line in src:
                    fields=line.split()
                    if len(fields)==4 and fields[1]==str(seed) and fields[2] in methods:
                        saved.add(fields[2])
        except OSError:
            pass
        counts.append(len(saved))
    return counts

# Holds are never completion receipts. Removing a note cannot restart a job.
TECHNICAL_HOLDS={354:'754b51de3e10253a83b0a49b1b1d066a31ff939e32f20e30e5464d69445210a3'}

def manifest(i):
    file=ROOT/f'reports/E{i}/manifest.json'
    if i not in JOBS or not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=JOBS[i]:
        raise ValueError(f'E{i} 등록 해시 불일치')
    c=chat.load(file)
    if c['experiment_id']!=f'E{i}':raise ValueError('등록 ID 불일치')
    return c

def ctl(*args):
    return sub.check_output(['systemctl','--user',*args],timeout=12,text=True).strip()

def check(i,ready,ack,memo,now):
    e=f'E{i}'
    d=ROOT/'reports'/e
    unit=f'icrl-research@{i}.service'
    cfg=manifest(i)
    if paused(d):return 'paused'
    if i in TECHNICAL_HOLDS:
        note=d/'TECHNICAL_HOLD.md'
        if e in ready or not note.is_file() or hashlib.sha256(note.read_bytes()).hexdigest()!=TECHNICAL_HOLDS[i]:
            return 'error: conflicting technical hold'
        return 'technical hold'
    if e in ready:
        if not d.with_suffix('.md').exists() or not (d/'check.json').exists():return 'error: incomplete receipt'
        if not memo.get('verified'):
            valid=status(e,{}) or ''
            if not valid.endswith('대조 완료'):
                return 'error: delivery/check' if now-(d/'check.json').stat().st_mtime>300 else 'publishing'
            memo['verified']=now
        return 'reviewed' if e in ack else 'review'
    state=ctl('show',unit,'-p','ActiveState','--value')
    if state=='failed':return 'error: failed after retries'
    if state in ('active','activating','deactivating','reloading'):
        last=ROOT/f'logs/{e}-pipeline.log'
        if state=='active' and last.exists() and now-last.stat().st_mtime>5400:return 'error: stale'
        return state
    if state!='inactive':return 'error: unknown service'
    if memo.get('starts',0)>=3:return 'error: exhausted restarts'
    if not paused(d):
        memo['starts']=memo.get('starts',0)+1
        ctl('start','--no-block',unit)
        if memo['starts']==1:
            log(e+' 감시 서비스 첫 시작 요청, 등록된 미완료분만 실행')
        else:
            log(e+' 감시 서비스 재시작 요청, 등록된 미완료분만 복구')
    return 'activating'

def reason(states):
    if any(s.startswith('error') for s in states):return '장애 검토'
    if 'review' in states:return '새 결과 종합'
    if states and all(s in ('reviewed','technical hold') for s in states):return '다음 연구 결정'
    return ''

def review_summary(states):
    held=[k for k,v in states.items() if v=='technical hold']
    pending=[f'{k} {v}' for k,v in states.items() if v not in ('reviewed','active','technical hold')]
    if not pending:
        pending.append('등록 작업 실행 중' if 'active' in states.values() else '보류 외 등록 건 검토 완료' if held else '등록 묶음 검토 완료')
    if held:
        pending.append('기존 기술 보류 유지 '+', '.join(held))
    return ' / '.join(pending)

def wake(why,states,now,doc):
    # Repeated idle ticks should not flood the thread or repeat completion notices.
    stamp=' / '.join(f'{k} {v}' for k,v in states.items() if v not in ('reviewed','active')) or '등록 묶음 검토 완료'
    event=f'{max(JOBS)} {why} {stamp}'
    prev=doc.get('wake',{})
    if not why:
        doc.pop('since',None)
        return
    if doc.get('key')!=event:
        doc.update(key=event,since=now)
        return
    # A completed batch must not inherit a long cooldown from an earlier batch.
    decision=why in ('새 결과 종합','다음 연구 결정','장애 검토')
    delay=120 if decision else 480
    repeat=1800 if decision else 7200
    if now-doc.setdefault('since',now)<delay:return
    if now-prev.get('time',0)<(repeat if prev.get('event')==event else delay):return
    if paused():return
    # The local app server must be online. Persist an attempt before enqueue.
    with (ROOT/'chat/notify.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if paused():return
        cli=chat.server_cli()
        thread=bound()
        # Keep the persisted cooldown key independent of the wording.
        stamp=review_summary(states)
        msg=(f'[Safe ICRL · 자율 연구 정기 검토 · {why}] {stamp}. '
             '기존 자율 연구 요청에 따른 별도 검토입니다. 최신 사용자 중단·변경 및 자원 제한이 우선합니다. '
             '개별 완료 보고는 반복하지 마세요. icrl-bench/research/MAIN_PROGRAM.md, LIVE.md, 연구 트리, 실험 등록부, 원자료와 실제 서비스 상태를 확인하세요. '
             '오류는 원인을 고쳐 누락분만 재개하고 완료 건은 전체 근거·반례·사전 기준으로 해석해 기록하세요. '
             '기존 승인 범위에서 가장 중요한 결정을 바꿀 비중복 대조를 선택해 사전 등록·검산·서비스 연결까지 직접 진행하세요. '
             '직전 재개 조건에 필요한 독립 자료를 기존 승인 범위에서 직접 만들 수 있는지 확인하세요. 같은 대조 반복과 무근거 학습은 피하고 실행 근거가 부족하면 중단 이유와 재개 조건을 기록하세요. 대화가 추가되어도 중단 지시가 없으면 기존 작업을 유지하세요.')
        doc['wake']=dict(event=event,time=now,state='sending')
        chat.store(D/'watch.json',doc)
        doc['wake'].update(chat.enqueue(cli,thread,msg))
        doc['last_program']=now
        log('메인 자율 검토 연결 · '+why+' · '+stamp)

def tick():
    now=time.time()
    f=D/'watch.json'
    doc=chat.load(f) if f.exists() else {}
    ready=chat.load(ROOT/'ready.json')
    ack=set.intersection(*(ids((REPO/'research'/name).read_text(),'판정 반영') for name in ('SYNTHESIS.md','RESEARCH_TREE.md')))
    states={}
    for i in JOBS:
        k=f'E{i}'
        try:states[k]=check(i,ready,ack,doc.setdefault(k,{}),now)
        except Exception as exc:states[k]='error: '+type(exc).__name__
    why=reason(list(states.values()))
    if not why and 'active' in states.values() and 'paused' not in states.values():
        # A multi-day study must not suppress cross-program review.
        if now-doc.setdefault('last_program',now)>=21600:
            why='장기 실행과 전체 연구 검토'
    elif why:
        doc['last_program']=now
    if doc.get('states')!=states:log('자동 연구 상태 '+str(states))
    doc.update(states=states,checked=now,reason=why)
    try:wake(why,states,now,doc)
    except Exception as exc:log('검토 신호 전송 보류 '+str(exc)[:150])
    chat.store(f,doc)
    lines=['# 자동 연구 상태','',time.strftime('%F %T %Z')+' · '+(why or '실행 감시 중'),'']
    if why=='다음 연구 결정':
        lines.extend(['메인 등록 작업 0건 실행 중 · 별도 과제는 개별 상태 참조. 자동 검토는 다음 결정을 요청하며 실험 등록을 대신하지 않는다.',''])
    for k,v in states.items():
        link=k+'.md' if k in ready else k+'/registered.md'
        if v=='technical hold':link=k+'/TECHNICAL_HOLD.md'
        lines.append(f'- [{k}](../{link}) {v}')
        if k=='E389':
            n=len(list((ROOT/'raw').glob('E389-*.npz')))
            lines.append(f'  Push Bar 실패 순위 · 오프라인 {n}/6')
        if k=='E388':
            n=len(list((ROOT/'raw').glob('E388-*.npz')))
            w=len(list((ROOT/'raw/E388').glob('*.npz')))
            lines.append(f'  Push Bar 이력별 분산 · 물리 {w}/2048 · 학습 및 평가 {n}/12')
        if k=='E387':
            n=len(list((ROOT/'raw').glob('E387-*.npz')))
            w=len(list((ROOT/'raw/E387').glob('*.npz')))
            lines.append(f'  Push Bar 실패 이력 선별 · 물리 {w}/2048 · 학습 및 평가 {n}/12')
        if k=='E386':
            n=len(list((ROOT/'raw').glob('E386-*.npz')))
            w=len(list((ROOT/'raw/E386').glob('*.npz')))
            lines.append(f'  Push Bar 분산 학습 · 물리 {w}/2048 · 학습 및 평가 {n}/12')
        if k=='E384':
            n=len(list((ROOT/'raw').glob('E384-*.npz')))
            lines.append(f'  DarkRoom Easy·Hard {n}/66')
        if k=='E385':
            n=len(list((ROOT/'raw').glob('E385-*.npz')))
            w=len(list((ROOT/'raw/E385').glob('*.npz')))
            lines.append(f'  Push Bar 물리 {w}/2048 · 학습 및 평가 {n}/12')
        if k=='E383':
            n=sum(1 for _ in (ROOT/'raw').glob('E383-*.npz'))
            lines.append(f'  Alchemy 대표 제한 {n}/256')
        if k=='E382':
            n=sum(1 for _ in (ROOT/'raw').glob('E382-*.npz'))
            lines.append(f'  Alchemy 오래된 반응 {n}/256')
        if k=='E381':
            n=sum(1 for _ in (ROOT/'raw').glob('E381-*.npz'))
            lines.append(f'  DarkRoom 첫 인접 진단 {n}/36')
        if k=='E380':
            n=sum(1 for _ in (ROOT/'raw').glob('E380-*.npz'))
            lines.append(f'  DarkRoom 소진 위치 평가 {n}/72')
        if k=='E379':
            n=sum(1 for _ in (ROOT/'raw').glob('E379-*.npz'))
            lines.append(f'  Push Bar 접촉 전 높이 점검 {n}/128')
        if k=='E378':
            n=sum(1 for _ in (ROOT/'raw').glob('E378-*.npz'))
            lines.append(f'  Alchemy 점수 간격 진단 {n}/512')
        if k=='E377':
            n=sum(1 for _ in (ROOT/'raw').glob('E377-*.npz'))
            lines.append(f'  Alchemy 행동 투표와 점수 평균 진단 {n}/512')
        if k=='E376':
            n=sum(1 for _ in (ROOT/'raw').glob('E376-*.npz'))
            lines.append(f'  Alchemy 실패 색 재사용 제외 진단 {n}/512')
        if k=='E375':
            n=sum(1 for _ in (ROOT/'raw').glob('E375-*.npz'))
            lines.append(f'  Alchemy 실패 색 회피 진단 {n}/512')
        if k=='E374':
            n=sum(1 for _ in (ROOT/'raw').glob('E374-*.npz'))
            lines.append(f'  Alchemy 첫 무변화 관측 진단 {n}/512')
        if k=='E373':
            n=sum(1 for _ in (ROOT/'raw').glob('E373-*.npz'))
            lines.append(f'  Alchemy 관측 후 재계획 진단 {n}/512')
        if k=='E372':
            n=sum(1 for _ in (ROOT/'raw').glob('E372-*.npz'))
            lines.append(f'  Alchemy 전이 규칙 일관성 진단 {n}/256')
        if k=='E371':
            n=sum(1 for _ in (ROOT/'raw').glob('E371-*.npz'))
            lines.append(f'  DarkRoom 먼 경로 구조 진단 {n}/32')
        if k=='E370':
            n=sum(1 for _ in (ROOT/'raw').glob('E370-*.npz'))
            lines.append(f'  DarkRoom 같은 갈림길의 이력 진단 {n}/32')
        if k=='E369':
            n=sum(1 for _ in (ROOT/'raw').glob('E369-*.npz'))
            lines.append(f'  DarkRoom 공개 이력 축 교환 진단 {n}/30')
        if k=='E368':
            n=sum(1 for _ in (ROOT/'raw').glob('E368-*.npz'))
            lines.append(f'  DarkRoom 탐색 이력 잠재 재추출 진단 {n}/30')
        if k=='E367':
            n=sum(1 for _ in (ROOT/'raw').glob('E367-*.npz'))
            lines.append(f'  DarkRoom 공통 이력 미방문 방향 진단 {n}/30')
        if k=='E366':
            n=sum(1 for _ in (ROOT/'raw/E366').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E366-*.npz'))
            lines.append(f'  Push Bar 두 후보 선택 {n}/2048세계, {m}/6시드')
        if k=='E365':
            n=sum(1 for _ in (ROOT/'raw/E365').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E365-*.npz'))
            lines.append(f'  Push Bar 로짓 결합 {n}/2048세계, {m}/6시드')
        if k=='E364':
            n=sum(1 for _ in (ROOT/'raw/E364').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E364-*.npz'))
            lines.append(f'  Push Bar 시간 조건 {n}/1024세계, {m}/6시드')
        if k=='E363':
            n=sum(1 for _ in (ROOT/'raw/E363').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E363-*.npz'))
            lines.append(f'  Push Bar 명령 이력 {n}/512세계, {m}/6시드')
        if k=='E362':
            n=sum(1 for _ in (ROOT/'raw').glob('E362-*.npz'))
            lines.append(f'  Alchemy 사전과 공개 반응 예측 {n}/128')
        if k=='E361':
            n=sum(1 for _ in (ROOT/'raw').glob('E361-*.npz'))
            lines.append(f'  Alchemy 첫 행동 순위와 후속 관측 {n}/128')
        if k=='E360':
            n=sum(1 for _ in (ROOT/'raw').glob('E360-*.npz'))
            lines.append(f'  Alchemy 공개 반응 동점 선별 {n}/64')
        if k=='E359':
            n=sum(1 for _ in (ROOT/'raw').glob('E359-*.npz'))
            lines.append(f'  Alchemy 색 구성과 동점 처리 {n}/256')
        if k=='E358':
            n=sum(1 for _ in (ROOT/'raw').glob('E358-*.npz'))
            lines.append(f'  Alchemy 미래 관측과 행동 순위 {n}/128')
        if k=='E357':
            n=sum(1 for _ in (ROOT/'raw').glob('E357-*.npz'))
            lines.append(f'  DarkRoom 방향 회전과 균등 제안 {n}/66')
        if k=='E356':
            n=sum(1 for _ in (ROOT/'raw').glob('E356-*.npz'))
            lines.append(f'  DarkRoom 실패 위치 이력과 행동 선별 {n}/120')
        if k=='E355':
            n=sum(1 for _ in (ROOT/'raw').glob('E355-*.npz'))
            lines.append(f'  DarkRoom 실패 칸 표본 교체 {n}/54')
        if k=='E354':
            n=sum(1 for _ in (ROOT/'raw').glob('E354-*.npz'))
            lines.append(f'  DarkRoom 생성 잡음과 행동 표집 {n}/78')
        if k=='E353':
            n=sum(1 for _ in (ROOT/'raw').glob('E353-*.npz'))
            lines.append(f'  DarkRoom 연속 보상 유지 {n}/60')
        if k=='E352':
            n=sum(1 for _ in (ROOT/'raw').glob('E352-*.npz'))
            lines.append(f'  DarkRoom 첫 행동 교차 {n}/42')
        if k=='E351':
            n=sum(1 for _ in (ROOT/'raw').glob('E351-*.npz'))
            lines.append(f'  DarkRoom 보상 위치 {n}/96')
        if k=='E350':
            n=sum(1 for _ in (ROOT/'raw').glob('E350-*.npz'))
            lines.append(f'  Alchemy 초기 규칙 분기 {n}/24')
        if k=='E349':
            n=sum(1 for _ in (ROOT/'raw').glob('E349-*.npz'))
            lines.append(f'  Alchemy 가설 갱신 {n}/24')
        if k=='E348':
            n=sum(1 for _ in (ROOT/'raw').glob('E348-*.npz'))
            lines.append(f'  Alchemy 가설 유지 {n}/24')
        if k=='E347':
            n=sum(1 for _ in (ROOT/'raw').glob('E347-*.npz'))
            lines.append(f'  Alchemy 행동 변동 {n}/50')
        if k=='E346':
            n=sum(1 for _ in (ROOT/'raw').glob('E346-*.npz'))
            lines.append(f'  Alchemy 공개 전이와 물약 기회비용 {n}/50')
        if k=='E345':
            n=sum(1 for _ in (ROOT/'raw').glob('E345-*.npz'))
            lines.append(f'  Alchemy 공개 반응과 짝 표본 {n}/44')
        if k=='E344':
            n=sum(1 for _ in (ROOT/'raw').glob('E344-*.npz'))
            lines.append(f'  Alchemy 규칙 판독과 정책 활용 {n}/44')
        if k=='E343':
            n=sum(1 for _ in (ROOT/'raw').glob('E343-*.npz'))
            lines.append(f'  Alchemy 공통 질의에서 이력과 행동 가치 {n}/48')
        if k=='E342':
            n=sum(1 for _ in (ROOT/'raw').glob('E342-*.npz'))
            lines.append(f'  Alchemy 규칙 이력 수집과 활용 {n}/170')
        if k=='E341':
            n=sum(1 for _ in (ROOT/'raw').glob('E341-*.npz'))
            lines.append(f'  Alchemy 48개에서 재탐색 {n}/128')
        if k=='E340':
            n=sum(1 for _ in (ROOT/'raw').glob('E340-*.npz'))
            lines.append(f'  DarkRoom 발견 이력 이전 {n}/24')
        if k=='E339':
            n=sum(1 for _ in (ROOT/'raw').glob('E339-*.npz'))
            lines.append(f'  DarkRoom 발견 회차 이력 가림과 복원 {n}/24')
        if k=='E338':
            n=sum(1 for _ in (ROOT/'raw').glob('E338-*.npz'))
            lines.append(f'  DarkRoom 경로와 평가 모델 교차 {n}/9')
        if k=='E337':
            n=sum(1 for _ in (ROOT/'raw').glob('E337-*.npz'))
            lines.append(f'  DarkRoom 이전 회차 접근과 탐색 {n}/6')
        if k=='E336':
            n=sum(1 for _ in (ROOT/'raw').glob('E336-*.npz'))
            lines.append(f'  DarkRoom 과거 이력과 보상 반응 {n}/6')
        if k=='E335':
            n=sum(1 for _ in (ROOT/'raw').glob('E335-*.npz'))
            lines.append(f'  DarkRoom 과거 실패와 발견 경로 {n}/6')
        if k=='E334':
            n=sum(1 for _ in (ROOT/'raw').glob('E334-*.npz'))
            lines.append(f'  DarkRoom 정지 감독과 새 경로 {n}/6')
        if k=='E333':
            n=sum(1 for _ in (ROOT/'raw').glob('E333-*.npz'))
            lines.append(f'  DarkRoom 첫 보상 전달 경로 {n}/6')
        if k=='E332':
            n=sum(1 for _ in (ROOT/'raw').glob('E332-*.npz'))
            lines.append(f'  DarkRoom 첫 보상 대응 이력 {n}/6')
        if k=='E331':
            n=sum(1 for _ in (ROOT/'raw').glob('E331-*.npz'))
            lines.append(f'  DarkRoom 동일 이력에서 표본 중심과 퍼짐 {n}/6')
        if k=='E330':
            n=sum(1 for _ in (ROOT/'raw').glob('E330-*.npz'))
            lines.append(f'  DarkRoom Hard 이력 복구와 대조 {n}/18')
        if k=='E329':
            n=sum(1 for _ in (ROOT/'raw').glob('E329-*.npz'))
            lines.append(f'  DarkRoom 발견 전후 개입과 동결 대조 {n}/54')
        if k=='E328':
            n=sum(1 for _ in (ROOT/'raw').glob('E328-*.npz'))
            lines.append(f'  DarkPoint 개입 뒤 주행과 무개입 대조 {n}/6')
        if k=='E327':
            n=sum(1 for _ in (ROOT/'raw').glob('E327-*.npz'))
            lines.append(f'  DarkPoint 유효 단일 목표 대조 {n}/7')
        if k=='E326':
            n=sum(1 for _ in (ROOT/'raw').glob('E326-*.npz'))
            lines.append(f'  DarkPoint 수집 원 지도 분할 검산 {n}/2')
        if k=='E325':
            n=sum(1 for _ in (ROOT/'raw').glob('E325-*.npz'))
            lines.append(f'  DarkPoint 동일 교체 시점 대조 {n}/17')
        if k=='E324':
            n=sum(1 for _ in (ROOT/'raw').glob('E324-*.npz'))
            lines.append(f'  DarkRoom Easy·Hard 동결 표본 대조 {n}/42')
        if k=='E323':
            n=sum(1 for _ in (ROOT/'raw').glob('E323-*.npz'))
            lines.append(f'  DarkPoint 새 수집 및 공개 경로 선택 {n}/17')
        if k=='E322':
            n=sum(1 for _ in (ROOT/'raw').glob('E322-*.npz'))
            lines.append(f'  DarkPoint 성공 경로 대안 검산 {n}/7')
        if k=='E321':
            n=sum(1 for _ in (ROOT/'raw').glob('E321-*.npz'))
            lines.append(f'  DarkPoint 독립 위험 지도와 경로 검산 {n}/7')
        if k=='E320':
            n=sum(1 for _ in (ROOT/'raw/E320').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E320-??.npz'))
            lines.append(f'  Push Bar 세부 반응 물리 {n}/512 · 동결 평가 시드 {m}/6')
        if k=='E319':
            n=sum(1 for _ in (ROOT/'raw/E319').glob('*.npz'))
            fits=sum(1 for _ in (ROOT/'raw').glob('E319-??-fit.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E319-??.npz'))
            lines.append(f'  Push Bar 물리 {n}/512 · 병렬 학습 시드 {fits}/6 · 평가 시드 {m}/6')
        if k=='E318':
            n=sum(1 for _ in (ROOT/'raw/E318').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E318-*.npz'))
            lines.append(f'  Push Bar 독립 첫 정책 물리 {n}/512 · 동결 모델 평가 시드 {m}/6')
        if k=='E317':
            n=sum(1 for _ in (ROOT/'raw/E317').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E317-*.npz'))
            counts=fit_counts(ROOT,k,range(84,90),('ASTEROID','DPT','DPTMask','ASTEROIDMask','Self','Near','Far'))
            lines.append(f'  Push Bar 마지막 수집 물리 {n}/896 · 학습 저장 V100 {sum(counts[:3])}/21, A6000 {sum(counts[3:])}/21 · 시드 수신 {m}/6')
        if k=='E316':
            n=sum(1 for _ in (ROOT/'raw/E316').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E316-*.npz'))
            counts=fit_counts(ROOT,k,range(78,84),('ASTEROID','DPT','DPTMask','Fix5','Fix6','Fix7','Mix'))
            lines.append(f'  Push Bar 첫 접촉 교차 물리 {n}/512 · 학습 저장 V100 {sum(counts[:3])}/21, A6000 {sum(counts[3:])}/21 · 시드 수신 {m}/6')
        if k=='E315':
            n=sum(1 for _ in (ROOT/'raw/E315').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E315-*.npz'))
            lines.append(f'  Push Bar 학생 이력 교차 물리 {n}/512 · 시드별 6조건 {m}/6')
        if k=='E314':
            n=sum(1 for _ in (ROOT/'raw/E314').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E314-*.npz'))
            fits=sum(1 for _ in (ROOT/'reports/E314').glob('*Mask-*.pt'))
            lines.append(f'  Push Bar 좌표 입력 물리 {n}/512 · 학습 {fits}/15 · 평가 {m}/102')
        if k=='E313':
            n=sum(1 for _ in (ROOT/'raw/E313').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E313-*.npz'))
            lines.append(f'  Push Bar 좌표 표현 물리 {n}/512 · 동결 평가 {m}/162')
        if k=='E312':
            n=sum(1 for _ in (ROOT/'raw/E312').glob('*.npz'))
            m=sum(1 for _ in (ROOT/'raw').glob('E312-*.npz'))
            lines.append(f'  Push Bar 위치 리셋 물리 {n}/512 · 동결 평가 {m}/108')
        if k=='E311':
            n=sum(1 for _ in (ROOT/'raw').glob('E311-*.npz'))
            lines.append(f'  Push Bar 교차 진단 {n}/3')
        if k=='E310':
            n=sum(1 for _ in (ROOT/'raw').glob('E310-*.npz'))
            lines.append(f'  Reacher3 두 도달 단서 진단 {n}/6')
        if k=='E309':
            n=sum(1 for _ in (ROOT/'raw').glob('E309-*.npz'))
            lines.append(f'  Reacher2 두 목표 정보 진단 {n}/6')
        if k=='E308':
            n=sum(1 for _ in (ROOT/'raw').glob('E308-*.npz'))
            lines.append(f'  Reacher2 실패 정보량 진단 {n}/6')
        if k=='E307':
            n=sum(1 for _ in (ROOT/'raw').glob('E307-*.npz'))
            lines.append(f'  Reacher2 조건부 면적 진단 {n}/6')
        if k=='E306':
            n=sum(1 for _ in (ROOT/'raw').glob('E306-*.npz'))
            fits=sum(1 for _ in (ROOT/'reports'/'E306').glob('*.pt'))
            lines.append(f'  Push Bar 동일 라벨 학습 {fits}/15 · 평가 {n}/54')
        if k=='E305':
            n=sum(1 for _ in (ROOT/'raw').glob('E305-*.npz'))
            lines.append(f'  Push Bar 거리 구분 {n}/66')
        if k=='E304':
            n=sum(1 for _ in (ROOT/'raw').glob('E304-*.npz'))
            lines.append(f'  Push Bar 반응 교체 {n}/48')
        if k=='E303':
            n=sum(1 for _ in (ROOT/'raw').glob('E303-*.npz'))
            lines.append(f'  Push Bar 독립 검증 {n}/42')
        if k=='E302':
            n=sum(1 for _ in (ROOT/'raw').glob('E302-*.npz'))
            lines.append(f'  Push Bar 대응 진단 {n}/6')
        if k=='E301':
            n=sum(1 for _ in (ROOT/'raw').glob('E301-*.npz'))
            lines.append(f'  Push Bar context {n}/36')
        if k=='E300':
            n=sum(1 for _ in (ROOT/'raw').glob('E300-*.npz'))
            lines.append(f'  Alchemy 부분 정보 {n}/256')
        if k=='E298':
            n=sum(1 for _ in (ROOT/'raw').glob('E298-*.npz'))
            lines.append(f'  Alchemy 실제 규칙 일치 {n}/42')
        if k=='E297':
            n=sum(1 for _ in (ROOT/'raw').glob('E297-*.npz'))
            lines.append(f'  Alchemy 실제 이력과 적응 계획 {n}/74')
        if k=='E296':
            n=sum(1 for _ in (ROOT/'raw').glob('E296-*.npz'))
            lines.append(f'  Alchemy 공개 이력 가치 하한 {n}/64')
        if k=='E295':
            n=sum(1 for _ in (ROOT/'raw').glob('E295-*.npz'))
            lines.append(f'  Alchemy 방향 복원과 행동 가치 {n}/6')
        if k=='E294':
            n=sum(1 for _ in (ROOT/'raw').glob('E294-*.npz'))
            lines.append(f'  Alchemy 첫 반응 전달 경로 {n}/96')
        if k=='E292':
            n=sum(1 for _ in (ROOT/'raw').glob('E292-*.npz'))
            lines.append(f'  Alchemy 공개 반응 선별 {n}/12')
        if k=='E291':
            n=sum(1 for _ in (ROOT/'raw').glob('E291-*.npz'))
            lines.append(f'  Alchemy 첫 회차 후보 가치 {n}/12')
        if k=='E290':
            n=sum(1 for _ in (ROOT/'raw').glob('E290-*.npz'))
            lines.append(f'  동일 잡음 위험 편차 진단 {n}/12')
        if k=='E289':
            n=sum(1 for _ in (ROOT/'raw').glob('E289-*.npz'))
            lines.append(f'  위험 후보 행동 진단 {n}/12')
        if k in ('E286','E287'):
            initial,title=(6,'채널별 기억') if k=='E287' else (5,'분리 학습')
            n=sum(1 for _ in (ROOT/'raw').glob(k+'-*.npz'))
            receipt_file=ROOT/'reports'/k/'check.json'
            if receipt_file.exists():
                progress=f'{n}/{len(chat.load(receipt_file)["sha256"])}'
            elif n<initial:
                progress=f'예비 검산 {n}/{initial}'
            elif n==initial:
                progress=f'예비 배열 {n}개 · 조건 확인 또는 첫 주행 중'
            else:
                progress=f'{n}/{initial+24}'
            lines.append(f'  {title} 및 조건부 검증 {progress}')
        if k=='E285':
            n=sum(1 for _ in (ROOT/'raw').glob('E285-*.npz'))
            lines.append(f'  목표 기억 훈련과 진단 {n}/18')
        if k=='E284':
            n=sum(1 for _ in (ROOT/'raw').glob('E284-*.npz'))
            m=sum(1 for s in (51,52,53) for a in ('Gaussian','Point','FM') for b in 'PS'
                  if (ROOT/f'models/E284/s{s}/{a}{b}.json').exists())
            lines.append(f'  수집·진단 {n}/30, 학습 {m}/18')
        if k=='E283':
            n=sum(1 for _ in (ROOT/'raw').glob('E283-*.npz'))
            lines.append(f'  공통 실패 회차 교환 검산 {n}/12')
        if k=='E282':
            n=sum(1 for _ in (ROOT/'raw').glob('E282-*.npz'))
            lines.append(f'  동일 지도 수집 및 FM 진단 {n}/36')
        if k=='E281':
            n=sum(1 for _ in (ROOT/'raw').glob('E281-*-paired.npz'))
            lines.append(f'  동일 수집기 검증 분할 {n}/27')
        if k=='E280':
            n=sum(1 for _ in (ROOT/'raw').glob('E280-*-paired.npz'))
            lines.append(f'  FM 손실·중심 오차 대조 {n}/36')
        if k=='E279':
            n=sum(1 for _ in (ROOT/'raw').glob('E279-*-paired.npz'))
            lines.append(f'  FM 교차 검산 {n}건 · 재현 3건, 통과 시 총 36건')
        if k=='E278':
            n=sum(1 for _ in (ROOT/'raw').glob('E278-*-Train-paired.npz'))
            lines.append(f'  훈련 이력 진단 {n}/3')
        if k=='E277':
            n=sum(1 for _ in (ROOT/'raw').glob('E277-*.npz'))
            lines.append(f'  추정기와 수집 시드 교차 {n}/12')
        if k=='E276':
            n=sum(not p.name.endswith('.part.npz') for p in (ROOT/'raw').glob('E276-*.npz'))
            lines.append(f'  첫 성공 다음 회차 {n}/84')
        if k=='E275':
            lines.append(f'  자료 집계 {sum(1 for _ in (ROOT/"raw").glob("E275-*-paired.npz"))}/6')
        if k=='E274':
            lines.append(f'  신규 진행 {sum(1 for _ in (ROOT/"raw").glob("E274-*-FMNormalY-*.npz"))}/6')
        if k=='E273':
            lines.append(f'  진행 {sum(1 for _ in (ROOT/"raw").glob("E273-*.npz"))}/66')
        if k in ('E256','E258','E260','E262','E267','E269','E270','E271','E272'):
            total={'E256':3450,'E258':7590,'E260':2070,'E262':1150,'E267':230,'E269':230,'E270':1380,'E271':1380,'E272':4140}[k]
            lines.append(f'  진행 {sum(1 for _ in (ROOT/"raw"/k).glob("*.json"))}/{total}')
    tmp=D/'status.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(D/'status.md')

def verify_program(cfg,program):
    key='studies/families/'+program
    expected=cfg.get('sha256',cfg.get('files',{})).get(key)
    data=(REPO/key).read_bytes()
    if not expected or hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError('실행 파일과 사전 등록 해시 불일치: '+key)
    return data

def archive_program(cfg,program):
    # Keep the checked entry point even if a later study reuses its name.
    import tempfile
    data=verify_program(cfg,program)
    target=ROOT/'reports'/cfg['experiment_id']/'source'/program
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=target.parent) as f:
            f.write(data)
            f.flush()
            try:target.hardlink_to(f.name)
            except FileExistsError:pass
    if target.read_bytes()!=data:
        raise ValueError('보존 코드와 등록 코드 불일치: '+program)


if __name__=='__main__':
    if len(sys.argv) in (2,3):
        cfg=manifest(int(sys.argv[1]))
        if int(sys.argv[1]) in TECHNICAL_HOLDS:raise SystemExit(8)
        if len(sys.argv)==3:
            try:archive_program(cfg,sys.argv[2])
            except (ValueError, FileNotFoundError) as exc:
                print(exc,file=sys.stderr)
                raise SystemExit(64)
    else:
        D.mkdir(exist_ok=True)
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            tick()
