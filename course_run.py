"""Run from project root. Existing, fully written episodes are reused."""
import sys,os,platform,time,hashlib,json,csv,subprocess,random
from pathlib import Path
from dataclasses import asdict
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from shapely.geometry import LineString,box
from navlab.evaluation.runner import run, SharedRoute, write_csv, KINDS
from navlab.environment.worlds import generate,astar
from navlab.environment.obstacles import MovingObstacle,PausingObstacle,DYNAMIC_KINDS,DOOR_KINDS
from navlab.methods import load_method, PlanningFailure
from navlab.methods.rrt_connect import rrt_connect, Parameters
root=Path('output/course_final')
data=root/'data'
traces=root/'raw'
static=range(42000,42010)
seeds=[17,31,73]
shared=['rrt_connect','neupan','exact_mppi']
def movers(k,i):
    dy=[-.68,-.32,.06,.32,.68][i]
    v=.4+.05*i
    if k=='crossing':return (MovingObstacle(0,(10.,10-8.4*v+dy),(0.,v),.3),)
    if k=='head_on':return (MovingObstacle(0,(16.,10+dy),(-v,0.),.3),)
    if k=='overtaking':return (MovingObstacle(0,(6.,10+dy),(v-.05,0.),.3),)
    if k in DOOR_KINDS:
        v=(-1)**i*(.425+.05*i)
        stop=57+i
        resume={'door_wait':stop+6+i,'door_reopen':stop+60+10*i}.get(k)
        return (PausingObstacle(0,(9.2,10-v*stop*.1),(0.,v),.37,stop,resume),)
    return ()
def jobs():
    for phase,methods in [('core',['apf','dwa']),('weight',['dwa']),('upgrade',['apf_escape','apf_virtual','astar_dwa']),('extended',shared+['rrt_guided','rrt_online','rrt_cached']),('moving',['rrt_online','rrt_cached'])]:
        for k in (DYNAMIC_KINDS+DOOR_KINDS if phase=='moving' else ('narrow',) if phase=='weight' else KINDS):
            for n in (range(43000,43005) if phase=='moving' else static):
                for seed in (seeds if phase in ['extended','moving'] else [n]):
                    offset=(n+seeds.index(seed) if seed in seeds else n)%len(methods)
                    for m in methods[offset:]+methods[:offset]:
                        for w in ([.1,1.] if phase=='weight' else [None]):
                            kw={}
                            if w:kw=dict(obstacle_weight=w)
                            if m=='neupan':kw=dict(guidance='rrt')
                            if m=='exact_mppi':kw=dict(guidance='rrt',profile='paired',footprint='circle',time_steps=15,batch_size=1024,cruise_fraction=.75,paired_margin=.34,steering_accel=1.5)
                            yield phase,k,n,m,seed,kw
def freeze(p,x):
    s=json.dumps(x,ensure_ascii=False,indent=1,default=str)
    if p.exists():
        if p.read_text(encoding='utf8')!=s:raise ValueError(f'Configuration changed: {p}')
    else:p.write_text(s,encoding='utf8')
def main():
    data.mkdir(parents=True,exist_ok=True)
    traces.mkdir(exist_ok=True)
    Path('tmp/course').mkdir(parents=True,exist_ok=True)
    tasks=list(jobs())
    assert len(tasks)==920
    env=data/'environment.json'
    if not env.exists():
        freeze(env,dict(python=sys.version,platform=platform.platform(),cpu=platform.processor(),cores=os.cpu_count(),git=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip() if Path('.git').exists() else 'source snapshot d036511',packages=subprocess.check_output([sys.executable,'-m','pip','freeze']).decode().splitlines(),threads=1,created=time.strftime('%Y-%m-%d %H:%M:%S')))
    freeze(data/'code.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('navlab').rglob('*.py'))})
    manifest={}
    for phase,k,n,m,seed,kw in tasks:
        key=f'{k}_{n}'
        if key in manifest:continue
        scene=generate(k,n)
        item=dict(scene=asdict(scene),movers=[asdict(o) for o in movers(k,n%5)])
        if k in KINDS:
            path=LineString(astar(scene))
            assert all(path.distance(box(x-w/2,y-h/2,x+w/2,y+h/2))>.2 for x,y,w,h in scene.rectangles)
            item['grid_length']=path.length
        manifest[key]=item
    freeze(data/'scenes.json',manifest)
    freeze(data/'tasks.json',tasks)
    # NumPy 2.4+ rejects implicit scalar conversion in upstream initial_path.
    # Patch a private copy of the adapted module, never the user's ml environment.
    from importlib.util import find_spec
    import shutil
    original=Path(find_spec('neupan').origin).parent
    target=Path('tmp/course/neupan_compat/neupan')
    shutil.copytree(original,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    module=target/'blocks/initial_path.py'
    module.write_text(module.read_text(encoding='utf8').replace('math.hypot(x2 - x1, y2 - y1)','math.hypot((x2 - x1).item(), (y2 - y1).item())'),encoding='utf8')
    sys.path.insert(0,str(target.parent.resolve()))
    pars={m:load_method(m).Parameters(**kw).dict() for phase,k,n,m,seed,kw in tasks if phase!='weight'}
    freeze(data/'parameters.json',dict(methods=pars,weights=[.1,.4,1.],seeds=seeds,dt=.1,max_steps=1200,budget_ms=[5000,1000]))
    rows=[]
    for j,(phase,k,n,m,seed,kw) in enumerate(tasks,1):
        job=f'{j:04d}'
        folder=traces/job
        rec=folder/'row.json'
        if rec.exists():
            row=json.loads(rec.read_text())
            assert (folder/(row['trace_id']+'.npz')).exists()
        else:
            scene=generate(k,n)
            ref=None
            if m in shared:
                dest=traces/f'{k}_{n}_{seed}.npz'
                if not dest.exists():
                    t=time.perf_counter()
                    try:path=rrt_connect(scene,Parameters(),seed=seed)
                    except PlanningFailure:path=np.empty((0,2))
                    np.savez(dest,path=path,ms=(time.perf_counter()-t)*1000)
                with np.load(dest) as z:ref=SharedRoute(z['path'] if len(z['path']) else None,float(z['ms']))
            random.seed(seed); np.random.seed(seed)
            row=run(scene,m,load_method(m).Parameters(**kw),folder,algorithm_seed=seed,movers=movers(k,n%5),shared_route=ref)
            row=dict(job=job,phase=phase,**row)
            with np.load(folder/(row['trace_id']+'.npz')) as z:
                a=z['applied']; t=z['decision_ms']
                row['p95_ms']=float(np.percentile(t,95)) if len(t) else ''
                if len(a):
                    row['v_mean']=float(a[:,0].mean())
                    row['w_rms']=float(np.sqrt(np.mean(a[:,1]**2)))
                    row['alpha_rms']=float(np.sqrt(np.mean((np.diff(a[:,1],prepend=0)/.1)**2)))
                if row['success']:row['efficiency']=float(np.linalg.norm(np.subtract(scene.start[:2],scene.goal[:2]))/row['path_length_m'])
            temp=rec.with_suffix('.tmp')
            temp.write_text(json.dumps(row,default=lambda x:x.item()),encoding='utf8')
            temp.replace(rec)
            print(job,phase,k,n,m,seed,row['failure_reason'] or 'OK',round(row['episode_wall_s'],2),flush=True)
        rows.append(row)
        if j%10==0:write_csv(rows,data/'episodes.csv')
    print('COMPLETE',len(rows))
if __name__=='__main__':main()
