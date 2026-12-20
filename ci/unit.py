"""Linux runner. One process group per unit. Observe the whole process tree before admitting more."""
import hashlib,re,os,sys,subprocess as sp,tempfile,json,time,math
from pathlib import Path
base=Path(__file__).resolve().parent
manifest=(base/'plan.json').read_bytes()
plan=json.loads(manifest)
def digest(b):return hashlib.sha256(b).hexdigest()
root=base.parent
os.chdir(root)
bucket=sys.argv[1]
pending=list(plan['groups'].get(bucket,[bucket]))
snapshot=sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
def windows():
    import shlex,psutil
    if bucket!='winjob' or os.name!='nt':raise ValueError('Windows runner required')
    failed=False
    high=0
    for key in pending:
        cmd=plan['units'][key]['cmd']
        start=time.monotonic()
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/'output'
            with log.open('wb') as output:
                child=sp.Popen(shlex.split(cmd),cwd=root/'terminal',stdout=output,stderr=sp.STDOUT)
                rss=0
                cpu=0
                while child.poll() is None:
                    try:
                        proc=psutil.Process(child.pid)
                        processes=[proc]+proc.children(recursive=True)
                        rss=max(rss,sum(p.memory_info().rss for p in processes)//1024)
                        cpu=max(cpu,sum(sum(p.cpu_times()[:2]) for p in processes))
                    except psutil.Error:pass
                    time.sleep(.10)
            out=log.read_bytes()
        elapsed=time.monotonic()-start
        high=max(high,rss)
        skip=bool(re.search(rb'\b[1-9]\d* (?:skipped|xfailed|deselected)',out))
        m=re.findall(rb'\b(\d+) passed\b',out)
        count=int(m[-1]) if m else 0
        rc=child.returncode or (3 if skip else 0 if count else 4)
        row=dict(plan=digest(manifest),command=digest(cmd.encode()),output=digest(out),passed=count,
                 skipped=skip,source=plan['sha'],snapshot=snapshot,unit=key,executor='github',
                 seconds=round(elapsed,3),cpu_seconds=round(cpu,3),peak_kib=rss,job_peak_kib=high,
                 width=1,group=bucket,rc=rc)
        print('RECEIPT '+json.dumps(row),flush=True)
        with open(os.environ['RECEIPTS'],'a') as f:print(json.dumps(row),file=f)
        failed|=bool(rc)
    sys.exit(int(failed))
if bucket=='winjob':windows()
job_peak=0
def diagnosis(data):
    # Never upload raw output, paths or environment. Static categories only.
    pats=[(b'out of memory','out of memory'),(b'Killed signal','compiler killed'),(b'No space left','disk full'),
          (b'No such file','missing input'),(b'No module named','Python import'),
          (b'undefined reference','link symbol'),(b'error:','compiler error'),(b'AssertionError','assertion'),
          (b'FAIL','test failure'),(b'Timeout','timeout'),(b'skipped','skipped cases')]
    tags=[name for x,name in pats if x in data]
    tags+=sorted(set(x.decode() for x in re.findall(rb'\[-W[\w=-]+\]',data)))
    # Only refer to source lines already published in this snapshot.
    for file,num in re.findall(rb'([\w.-]+\.(?:cpp|hpp|cu|cuh|py|sh)):(\d+)',data):
        if len(tags)>=10:break
        label=file.decode()+':'+num.decode()
        if label not in tags and any(root.rglob(file.decode())):tags.append(label)
    return ', '.join(tags) or 'unit failed, inspect locally'
cpus=len(os.sched_getaffinity(0))
ticks=os.sysconf('SC_CLK_TCK')
page=os.sysconf('SC_PAGE_SIZE')/1024
def free():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
budget=free()*.80
if not os.getenv('GITHUB_ACTIONS'):
    # Respect the local admission assigned by the caller.
    cpus=min(cpus,int(os.getenv('ONE_JOB_CORES','1')))
    budget=min(budget,int(os.getenv('ONE_JOB_RAM_MIB','2048'))*1024)
def sample(active):
    global job_peak
    sums={pid:[0,0] for pid in active}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            f=path.read_bytes().rsplit(b') ',1)[1].split()
            gid=int(f[2])
            if gid in sums:
                sums[gid][0]+=sum(map(int,f[11:15]))/ticks
                sums[gid][1]+=int(f[21])*page
        except (OSError,IndexError,ValueError):continue
    job_peak=max(job_peak,int(sum(x[1] for x in sums.values())))
    now=time.monotonic()
    for pid,(cpu,ram) in sums.items():
        j=active[pid]
        j['rss']=max(j['rss'],ram)
        j['live']=ram
        j['peak']=max(j['peak'],(cpu-j['cpu'])/max(.01,now-j['last']))
        j.update(cpu=cpu,last=now)
def launch(key):
    scratch=Path(os.environ.get('RUNNER_TEMP',root.parent)).resolve()
    if scratch.is_relative_to('/tmp'):raise ValueError('scratch under /tmp')
    tmp=tempfile.TemporaryDirectory(dir=scratch)
    log=open(Path(tmp.name)/'unit.log','wb')
    env=dict(os.environ,S=str(root),D=str(root/'engine/tests/one'),O=tmp.name,TMPDIR=tmp.name,HOME=tmp.name,
             C=str(root/'engine/src/one/core'),P=str(root/'engine/src/one/opt'),
             F=plan['flags'],PYTHONDONTWRITEBYTECODE='1',NO_SYNTAX='',CUDA_INC='/usr/local/cuda-13.0/include')
    if key.startswith('link-'):
        prior=history.get(key,{})
        env['BUILD_WIDTH']=str(build_width(prior,cpus,budget))
    if key=='e3/I-SEAM' and len(plan['groups'][bucket])==1 and key in history:
        env['ISEAM_JOBS']=str(mutation_width(history[key],cpus,budget))
        env['ISEAM_SKIP_MUTATION']='0'
    start=time.monotonic()
    child=sp.Popen(['bash','-eu','-o','pipefail','-c',plan['units'][key]['cmd']],env=env,start_new_session=True,stdout=log,stderr=sp.STDOUT)
    log.close()
    return dict(key=key,tmp=tmp,child=child,mutation_workers=int(env.get("ISEAM_JOBS",0)),start=start,last=start,cpu=0,peak=0,rss=0,live=0)
active={}
def mutation_width(prior,cores,available):
    # One measured peak covers the entire previously successful worker group.
    # Reserve another full peak for each additional worker, with 50% headroom.
    groups=int(available/(prior['peak_kib']*1.5))
    if groups<1:return 1
    return min(cores,prior.get('proven_workers',1)+groups-1)
def build_width(prior,cores,available):
    # Budget already withholds 20% of available RAM. Keep additional per-worker headroom.
    measured=prior.get('worker_kib')
    rss=math.ceil(measured*1.10) if measured else 2*2090496
    return max(1,min(cores,int(available/rss)))
history={k:plan['profile'][k] for k in pending if k in plan.get('profile',{})}
pending.sort(key=lambda k:-history.get(k,{}).get('seconds',0))
def costs(key):
    h=history.get(key)
    if not h:return None
    return h['cpu_cost'],h['peak_kib']
def admit(key):
    if not active:return True
    if cpus==1:return False
    used=reserved=0
    for j in active.values():
        age=j['last']-j['start']
        prev=costs(j['key'])
        if age<.5 and not prev:return False
        # Use the peak for CPU work. Discount peaks only for measured wait time.
        duty=max(0,j['cpu'])/max(.01,age)
        used+=max(prev[0] if prev else 0,1/cpus,max(1,math.ceil(min(j['peak'],duty*1.25)-.25)) if duty>=.7 else min(j['peak'],duty*1.25))
        reserved+=max(j['rss'],prev[1] if prev else 0)
    # Cold start uses the largest observed peer until the first sample of this unit.
    peak=max([j['rss'] for j in active.values()]+[r['peak_kib'] for r in history.values()])
    cpu,ram=costs(key) or (1,peak)
    return (used+max(1/cpus,cpu)<=cpus+.02 and
            (reserved+ram)*1.5<budget and ram*1.5<free()*.8)
failed=False
width=0
while pending or active:
    if active:sample(active)
    for pid,j in list(active.items()):
        done,status,usage=os.wait4(pid,os.WNOHANG)
        if not done:continue
        rc=os.waitstatus_to_exitcode(status)
        j['child'].returncode=rc
        del active[pid]
        elapsed=time.monotonic()-j['start']
        cpu=usage.ru_utime+usage.ru_stime
        avg=cpu/max(.01,elapsed)
        peak=max(avg,j['peak'])
        tmp=Path(j['tmp'].name)
        output=(tmp/'unit.log').read_bytes()
        if (tmp/'result').is_file():output+=b'\n'+(tmp/'result').read_bytes()
        skip=bool(re.search(rb'(?im)(?:^[ \t]*(?:SKIP|OWED|XFAIL)(?:\s|:)|\b[1-9]\d* (?:skipped|xfailed|deselected)|skipped=[1-9]|Ran 0 tests|no tests ran)',output))
        passed=re.findall(rb'\b(\d+) passed\b',output)
        count=int(passed[-1]) if passed else None
        if skip and rc==0:rc=3
        if ' -m pytest ' in plan['units'][j['key']]['cmd'] and not count and not rc:rc=4
        row=dict(plan=digest(manifest),command=digest(plan['units'][j['key']]['cmd'].encode()),
                 output=digest(output),passed=count,skipped=skip,source=plan['sha'],snapshot=snapshot,unit=j['key'],executor='github' if os.getenv('GITHUB_ACTIONS') else 'pc',
                 seconds=round(elapsed,3),cpu_seconds=round(cpu,3),peak_cores=round(peak,3),
                 cpu_cost=round(max(1/cpus,min(peak,avg*1.25) if avg<.7 else max(1,math.ceil(min(peak,avg*1.25)-.25))),3),
                 peak_kib=int(max(j['rss'],usage.ru_maxrss)),group=bucket,width=width,rc=rc)
        if j['key'].startswith('link-'):
            binary=Path(os.environ.get('RUNNER_TEMP',tmp))/'linked'
            row.update(binary_bytes=sum(p.stat().st_size for p in binary.glob('strata-*')))
            row.update(worker_kib=usage.ru_maxrss,build_width=int((Path(j['tmp'].name)/'width').read_text()) if (Path(j['tmp'].name)/'width').exists() else 0)
        if j['mutation_workers']:
            row.update(mutation_workers=j['mutation_workers'])
        row.update(job_peak_kib=job_peak,budget_kib=int(budget),cpu_limit=cpus)
        if j['key'] in ('test_web_history','test_web_preview'):
            row.update(mock_sha256=digest((root/'terminal/tools/webtest/mock.mjs').read_bytes()))
        if bucket.startswith('host'):
            row.update(compiler=sp.check_output(['g++','-dumpfullversion'],text=True).strip())
        if rc:row["diagnostic"]=diagnosis(output)
        history[j['key']]=row
        print('RECEIPT '+json.dumps(row),flush=True)
        if os.getenv('RECEIPTS'):
            with open(os.environ['RECEIPTS'],'a') as f:print(json.dumps(row),file=f)
        failed|=bool(rc)
        j['tmp'].cleanup()
    while pending:
        # Fill available CPU or RAM with a smaller ready unit if the longest does not fit.
        nxt=next((k for k in pending if admit(k)),None)
        if nxt is None:break
        pending.remove(nxt)
        j=launch(nxt)
        active[j['child'].pid]=j
        width=max(width,len(active))
    if active:time.sleep(.25)
print('peak concurrent units',width,flush=True)
sys.exit(int(failed))
