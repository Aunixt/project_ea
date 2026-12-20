"""Recompute trajectory statistics directly from clearances, poses and controls."""
import csv,json,math,hashlib,sys
from pathlib import Path
import numpy as np
from shapely.geometry import LineString,Point,box
from collections import defaultdict, Counter
from statistics import mean,stdev
root=Path('output/course_final')
data=root/'data'
raw=root/'raw'
def readjson(p):return json.loads(p.read_text(encoding='utf8'))
def emit(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)
def trace(r):return np.load(raw/r['job']/(r['trace_id']+'.npz'),allow_pickle=False)
scenes=readjson(data/'scenes.json')
tasks=readjson(data/'tasks.json')
def world(r):return scenes[f"{r['scene']}_{r['seed']}"]['scene']
def check(r):
    phase,k,n,m,s,kw=tasks[int(r['job'])-1]
    assert (phase,k,n,m,s)==(r['phase'],r['scene'],r['seed'],r['method'],r.get('algorithm_seed',n))
    p=json.loads(r['parameters_json'])
    assert all(p[a]==b for a,b in kw.items())
    sc=world(r)
    with trace(r) as z:
        state=z['states']; act=z['applied']; cmd=z['actions']; ms=z['decision_ms']; path=z['global_path']
        t=r['steps']
        assert state.shape==(t+1,3) and cmd.shape==act.shape==(t,2)
        assert len(ms)==t+int(r['failure_reason']=='decision_budget')
        assert np.isfinite(ms).all() and np.isfinite(state).all()
        assert np.allclose(state[0],sc['start']) and np.allclose(act,cmd,atol=1e-7)
        assert np.all((act>=[-1e-8,-1.5000001])&(act<=[1.0000001,1.5000001]))
        assert np.all(abs(np.diff(np.vstack([[0,0],act]),axis=0))<=[.150001,.300001])
        xy=state[:,:2]; h=state[:,2]
        dxy=np.diff(xy,axis=0)
        assert np.allclose(dxy,.1*act[:,0,None]*np.stack([np.cos(h[:-1]),np.sin(h[:-1])],axis=1),atol=1e-8)
        assert np.allclose((np.diff(h)-.1*act[:,1]+np.pi)%(2*np.pi)-np.pi,0,atol=1e-7)
        length=np.linalg.norm(dxy,axis=1).sum()
        assert abs(length-r['path_length_m'])<1e-7 and abs(.1*t-r['sim_time_s'])<1e-7
        assert abs((ms.mean() if len(ms) else 0)-r['decision_mean_ms'])<1e-7
        shape=LineString(xy) if t else Point(xy[0])
        static=min([np.minimum(xy,20-xy).min()]+[shape.distance(box(x-w/2,y-l/2,x+w/2,y+l/2)) for x,y,w,l in sc['rectangles']])-.2
        moving=math.inf
        if 'moving_obstacles' in z:
            o=z['moving_obstacles']
            assert o.shape==(t+1,1,5)
            assert np.allclose(np.diff(o[:,:,:2],axis=0),.1*o[:-1,:,2:4],atol=1e-7)
            rel=xy[:,None,:]-o[:,:,:2]; dr=np.diff(rel,axis=0)
            tau=np.clip(-(rel[:-1]*dr).sum(2)/np.maximum((dr*dr).sum(2),1e-24),0,1)
            moving=(np.linalg.norm(rel[:-1]+tau[:,:,None]*dr,axis=2)-o[:-1,:,4]-.2).min() if t else np.linalg.norm(rel[0,0])-.2-o[0,0,4]
            assert abs(moving-r['min_dynamic_clearance_m'])<1e-6
        gap=min(moving,static)
        assert abs(gap-r['min_clearance_m'])<.00501
        assert gap>0 or r['collision']
        assert bool(r['collision'])==(r['failure_reason']=='collision')
        dist=np.linalg.norm(xy[-1]-sc['goal'][:2])
        assert abs(dist-r['goal_distance_m'])<1e-6 and bool(r['success'])==(dist<.3 and not r['collision'])
        if r['failure_reason'].startswith('timeout'):assert t==1200
        if m in ['neupan','rrt_connect','exact_mppi']:
            with np.load(raw/f'{k}_{n}_{s}.npz') as ref:
                assert np.array_equal(path,ref['path'])
        r.update(static_gap_m=static,decision_n=len(ms))
        if 'cost_choices' in z:r.update(choices=len(z['cost_choices']))
def summarize(rows):
    out=[]
    groups=defaultdict(list)
    for r in rows:
        m=r['method']; k=r['scene']; ph=r['phase']
        if ph=='moving':
            groups['动态',k,m].append(r)
            if k!='door_closed':groups['动态','可通行',m].append(r)
        elif ph!='weight':
            groups['静态',k,m].append(r)
            groups['静态','总计',m].append(r)
        if k=='narrow' and m=='dwa':groups['权重',str(r['obstacle_weight']),m].append(r)
    for (group,kind,m),rs in groups.items():
        ok=[r for r in rs if r['success']]
        c=Counter(r['failure_reason'] for r in rs)
        vals=dict(group=group,scene=kind,method=m,n=len(rs),success=len(ok),collision=c['collision'],timeout=c['timeout']+c['timeout_stalled'],other=len(rs)-len(ok)-c['collision']-c['timeout']-c['timeout_stalled'],rate=len(ok)/len(rs),collision_rate=c['collision']/len(rs))
        for field in ['success','path_length_m','sim_time_s','efficiency','min_clearance_m','static_gap_m','min_dynamic_clearance_m','decision_mean_ms','p95_ms','decision_max_ms','global_planning_ms','backend_setup_ms','v_mean','w_rms','alpha_rms','wait_s','replan_attempts','replan_successes','cache_hits','deferred_routes','no_safe_steps']:
            samples=ok if field in ('path_length_m','sim_time_s','efficiency','v_mean','w_rms','alpha_rms') else rs
            maps=defaultdict(list)
            for r in samples:
                if r.get(field,'')!='':maps[r['scene'],r['seed']].append(float(r[field]))
            xs=[mean(a) for a in maps.values()]
            if xs:
                vals[field+'_avg']=mean(xs)
                vals[field+'_sd']=stdev(xs) if len(xs)>1 else ''
                if field=='sim_time_s':vals['success_maps']=len(xs)
        vals['step_weighted_ms']=sum(r['decision_mean_ms']*r['decision_n'] for r in rs)/max(1,sum(r['decision_n'] for r in rs))
        out.append(vals)
    return out
def audit(limit=920):
    rows=[]
    for i in range(1,limit+1):
        f=raw/f'{i:04d}'/'row.json'
        try:
            r=readjson(f);assert r['job']==f'{i:04d}';check(r)
        except Exception:
            print('Failed audit',f);raise
        rows.append(r)
    print(len(rows),'verified',Counter(r['failure_reason'] for r in rows))
    if limit==920:
        emit(data/'episodes.csv',rows);emit(data/'summary.csv',summarize(rows))
        emit(data/'failures.csv',[r for r in rows if not r['success']])
    return rows
if __name__=='__main__':audit(int(sys.argv[1]) if len(sys.argv)>1 else 920)
