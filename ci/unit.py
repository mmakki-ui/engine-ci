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
    sums={pid:[0,0] for pid in active}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            f=path.read_bytes().rsplit(b') ',1)[1].split()
            gid=int(f[2])
            if gid in sums:
                sums[gid][0]+=sum(map(int,f[11:15]))/ticks
                sums[gid][1]+=int(f[21])*page
        except (OSError,IndexError,ValueError):continue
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
        # One compile worker needs a CPU. A cold profile reserves twice the
        # observed 2 GiB OOM lower bound. Use a larger measured peak on rerun.
        prior=history.get(key,{})
        rss=max(2*2090496,prior.get('worker_kib',0)*1.5)
        env['BUILD_WIDTH']=str(max(1,min(cpus,int(budget/rss))))
    start=time.monotonic()
    child=sp.Popen(['bash','-eu','-o','pipefail','-c',plan['units'][key]['cmd']],env=env,start_new_session=True,stdout=log,stderr=sp.STDOUT)
    log.close()
    return dict(key=key,tmp=tmp,child=child,start=start,last=start,cpu=0,peak=0,rss=0,live=0)
active={}
history={}
cache=os.getenv('UNIT_PROFILE')
if cache and Path(cache).is_file():
    for row in Path(cache).read_text().splitlines():
        r=json.loads(row)
        if r['rc']==0 and r['group']==bucket and r['peak_kib']>0 and r['cpu_cost']>0:history[r['unit']]=r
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
            row.update(worker_kib=usage.ru_maxrss,build_width=int((Path(j['tmp'].name)/'width').read_text()) if (Path(j['tmp'].name)/'width').exists() else 0)
        history[j['key']]=row
        print('RECEIPT '+json.dumps(row),flush=True)
        if os.getenv('RECEIPTS'):
            with open(os.environ['RECEIPTS'],'a') as f:print(json.dumps(row),file=f)
        failed|=bool(rc)
        j['tmp'].cleanup()
    while pending and admit(pending[0]):
        j=launch(pending.pop(0))
        active[j['child'].pid]=j
        width=max(width,len(active))
    if active:time.sleep(.25)
print('peak concurrent units',width,flush=True)
sys.exit(int(failed))
