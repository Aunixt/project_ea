"""Create an offline, synchronized browser replay from archived trial folders."""
import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

from .cross_report import VARIANTS
from .frontier_replay import packed
from .frontier_report import table


def collect(roots):
    cases = {}
    for root in roots:
        code = root.name.removeprefix("cross_")
        suffix = "_"+VARIANTS[code] if code in VARIANTS else ""
        checks = {r["trace_id"]: r for r in table(root/"audit.csv")}
        for r in table(root/"episodes.csv"):
            uid, seed = r["trace_id"], r["algorithm_seed"]
            key = f"{r['scene']}_{r['seed']}"
            scene = json.loads((root/"traces"/"scenes"/(key+".json")).read_text(encoding="utf8"))
            case = cases.setdefault(key, dict(scene=scene, runs={}))
            if scene != case["scene"]:
                raise ValueError("Mismatched scene")
            name = r["configuration"]+suffix
            choices = case["runs"].setdefault(seed, {})
            if name in choices:
                raise ValueError(f"Duplicate {key} {seed} {name}")
            with np.load(root/"traces"/(uid+".npz")) as z:
                data = packed(z, dict(r, policy="wide",
                                      min_clearance_m=checks[uid]["continuous_gap_m"]))
                data["ok"] = r["success"] == "1"
                data["rms"] = round(float(r["angular_rms"]), 3)
                if "force_modes" in z and len(z["force_modes"]) == len(z["states"])-1:
                    data["modes"] = z["force_modes"].tolist()
                    data["targets"] = np.round(z["force_targets"], 3).tolist()
                blob = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
                choices[name] = base64.b64encode(gzip.compress(blob, compresslevel=4, mtime=0)).decode()
    return cases


def render(roots, output):
    data = collect(roots)
    output.parent.mkdir(exist_ok=True, parents=True)
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False)
    output.write_text(PAGE.replace("__RECORDS__", encoded), encoding="utf8")
    print(len(data), "maps,", sum(len(v) for d in data.values() for v in d["runs"].values()),
          "trials,", output.stat().st_size, "bytes", flush=True)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同图双车回放 · 点云导航</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff3f5;color:#102a3c;font:15px/1.55 'Microsoft YaHei',sans-serif}
main{max-width:1080px;margin:auto;padding:18px 26px 28px}h1{font-size:24px;margin:0 0 4px}
header,.row,footer{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:12px}
label,footer,.note{font-size:13px;color:#436070}
select,button{font:inherit;border-radius:7px;border:1px solid #bfd0d9;background:white;color:#112f45;padding:5px 9px;cursor:pointer}
select:hover,button:hover{border-color:#097b82}button:focus-visible,select:focus-visible{outline:3px solid #f7ab50}
#play{background:#134965;color:white;width:76px}#tick{flex:1;min-width:145px;accent-color:#106872}
#clock{min-width:104px;font-size:15px;font-variant-numeric:tabular-nums}#bar{background:#fff;border-radius:10px;padding:10px;margin:10px 0}
#examples{gap:7px;font-size:13px;color:#446177}
#examples button{color:#245475;padding:4px 10px;font-size:13px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}article{padding:12px;background:white;border-radius:12px;min-width:0}
article select{max-width:100%;font-weight:600}article .row{justify-content:space-between}
canvas{width:100%;display:block;margin:9px 0;border-radius:5px;background:#21384d}
.stats{font-size:14px;font-variant-numeric:tabular-nums}b{font-size:14px}
footer{gap:15px;margin:13px 0 6px}i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:4px}
@media(max-width:700px){main{padding:10px}.grid{grid-template-columns:1fr}article{padding:9px}}
</style>
<main>
<header><div><h1>点云导航 · 同图双车回放</h1><div class="note">20 × 20 m　激光量程 6 m　栅格 0.1 m　每步 0.1 s</div></div>
<div class="row"><select id="map" aria-label="场景"></select><label>算法种子 <select id="seed"></select></label></div></header>
<div class="row" id="examples"></div>
<div class="row" id="bar"><button id="play">播放</button><button id="reset">归零</button><button id="next">下次规划</button>
<input id="tick" type="range" aria-label="仿真时间" value="0" min="0" max="0"><output id="clock"></output>
<select id="speed" aria-label="播放速度"><option value="1">1×</option><option value="3" selected>3×</option><option value="8">8×</option></select>
<label><input type="checkbox" id="truth">叠加真值</label></div>
<div class="grid" id="panes"></div>
<footer>
<span><i style="background:#263e54"></i>未知区</span><span><i style="background:#dbe8e9"></i>已观测空地</span>
<span><i style="background:#ed8053"></i>障碍回波</span><span>紫色虚线为最近发布的引导路径</span>
<span>橙圈为引导终点或 APF 目标</span><span>红旗为终点</span>
</footer>
<div class="note" id="note"></div>
<div class="note">两车按仿真时钟同步，先结束的一侧停在最后一帧。净距为事后沿整条实际轨迹复核的最小车身间隙。
真值仅供回放对照。紫线保留到下次发布，期间可能已经失效。橙圈超出场地或没有相应记录时不显示。</div>
</main>
<script>
const db=__RECORDS__;
const $=id=>document.getElementById(id), sides=['left','right'], colors=['#007a72','#2459bc'];
const names={random:'随机障碍',u_shape:'U 形',narrow:'窄门',trap:'深 U 形',slalom:'交错三门',detour:'盲巷绕行'};
const title={none_apf:'直接 APF',none_wall:'APF 沿墙脱困',astar_virtual:'APF 停滞后启用 A*',none_dwa:'直接 DWA'};
for(const [p,a] of [['astar','A*'],['rrt','RRT-Connect']]){
 for(const [c,b] of Object.entries({dwa:'DWA 3 s',mppi:'EXACT-MPPI',apf:'APF',apf_slow:'APF 近障减速',dwa_short:'DWA 1.5 s',dwa_weight:'DWA 3 s 加路径项',dwa_both:'DWA 1.5 s 加路径项'}))title[p+'_'+c]=a+' + '+b;
}
const reason={initial:'首次规划',extend:'延伸',blocked:'发现阻挡',stall:'停滞换点',retry:'重试',recovery:'启用探索'};
for(const id of sides)$('panes').insertAdjacentHTML('beforeend','<article><div class="row"><select aria-label="方法" id="'+id+'"></select><b id="'+id+'Tag"></b></div><canvas width="800" height="800" id="'+id+'Plot"></canvas><div class="stats" id="'+id+'Stats"></div><div class="note" id="'+id+'Path"></div></article>');
function options(id,entries,pref){
 const el=$(id);el.replaceChildren(...entries.map(([k,t])=>new Option(t,k)));
 for(const v of pref)if(entries.some(([k])=>k===v)){el.value=v;return}
}
options('map',Object.keys(db).sort((a,b)=>db[a].scene.seed-db[b].scene.seed||a.localeCompare(b)).map(k=>[k,names[db[k].scene.kind]+'  '+db[k].scene.seed]),['random_42002']);
let pair=[],scene,version=0,playing=false,offset=0,begin=0;
function bytes(s){return Uint8Array.from(atob(s),c=>c.charCodeAt(0))}
async function decode(s){
 const stream=new Blob([bytes(s)]).stream().pipeThrough(new DecompressionStream('gzip'));
 const d=await new Response(stream).json();
 for(const k of ['first_seen','first_hit'])d[k]=new Int16Array(bytes(d[k]).buffer);
 d.layer=document.createElement('canvas');d.layer.width=d.layer.height=d.n;
 return d;
}
function stop(){playing=false;$('play').textContent='播放'}
function mapChanged(start=0,preferred=[]){
 options('seed',Object.keys(db[$('map').value].runs).map(x=>[x,x]),[preferred.length?'17':$('seed').value,'17']);
 seedChanged(start,preferred);
}
function seedChanged(start=0,preferred=[]){
 const entries=Object.keys(db[$('map').value].runs[$('seed').value]).map(k=>[k,title[k]||k]);
 options('left',entries,[preferred[0],$('left').value,'astar_dwa']);
 options('right',entries,[preferred[1],$('right').value,'astar_mppi','rrt_dwa']);
 load(start);
}
for(const [label,map,a,b,t] of [
 ['DWA 绕圈','random_42002','astar_dwa','astar_mppi',185],
 ['短预测窗的反例','random_64007','astar_dwa','astar_dwa_short',240],
 ['门前停滞','narrow_42003','astar_apf','astar_apf_slow',125],
 ['U 形脱困','u_shape_42000','none_dwa','rrt_dwa',130],
 ['盲巷绕行','detour_65003','rrt_apf_slow','rrt_mppi',390]]){
 const trials=db[map]?.runs['17'];
 if(!trials?.[a]||!trials?.[b])continue;
 const btn=document.createElement('button');btn.textContent=label;
 btn.onclick=()=>{$('map').value=map;mapChanged(t,[a,b])};
 $('examples').append(btn);
}
async function load(start){
 stop();const v=++version, item=db[$('map').value], group=item.runs[$('seed').value];
 $('note').textContent='读取轨迹…';pair=[];
 try{
 const tracks=await Promise.all(sides.map(k=>decode(group[$(k).value])));
 if(v!==version)return;
 scene=item.scene;pair=tracks;
 $('tick').max=Math.max(...pair.map(d=>d.states.length-1));
 $('tick').value=start;
 draw();
 }catch(e){$('note').textContent='请使用支持 gzip 解码的新版浏览器。'+e.message;throw e}
}
function plot(d,i,t){
 const side=sides[i],c=$(side+'Plot').getContext('2d'),layer=d.layer.getContext('2d');
 const count=d.states.length-1, k=Math.min(t,count), color=colors[i], done=k===count;
 const image=layer.createImageData(d.n,d.n), pixel=new Uint32Array(image.data.buffer);
 for(let j=0;j<pixel.length;j++)pixel[j]=(d.first_hit[j]>=0&&d.first_hit[j]<=k)?0xff5380ed:(d.first_seen[j]>=0&&d.first_seen[j]<=k)?0xffe9e8db:0xff543e26;
 layer.putImageData(image,0,0);c.imageSmoothingEnabled=false;c.drawImage(d.layer,0,0,800,800);
 const xx=p=>p[0]*40,yy=p=>800-p[1]*40;
 function line(pts,col,w,dash=[]){
  c.beginPath();c.lineWidth=w;c.strokeStyle=col;c.setLineDash(dash);
  pts.forEach((p,j)=>j?c.lineTo(xx(p),yy(p)):c.moveTo(xx(p),yy(p)));c.stroke();c.setLineDash([]);
 }
 function dot(p,r,col,border){
  c.beginPath();c.arc(xx(p),yy(p),r,0,Math.PI*2);c.fillStyle=col;c.fill();
  if(border){c.strokeStyle=border;c.lineWidth=3;c.stroke()}
 }
 if($('truth').checked)for(const [x,y,w,h] of scene.rectangles){
  c.fillStyle='rgba(254,188,113,.38)';c.strokeStyle='#ce7040';c.lineWidth=2;
  c.fillRect(40*(x-w/2),40*(20-y-h/2),40*w,40*h);c.strokeRect(40*(x-w/2),40*(20-y-h/2),40*w,40*h);
 }
 const guides=d.routes.filter(r=>r.t<=k), g=guides.at(-1);
 if(g){line(g.path,'#9b65ca',5,[11,7]);dot(g.path.at(-1),9,'#ffffff77','#e48418')}
 if(d.targets&&k<d.targets.length&&d.targets[k].every(Number.isFinite))dot(d.targets[k],7,'#ffc149','#ad6310');
 const p=d.states[k],q=scene.goal;
 line(d.states.slice(0,k+1),'#ffffff99',9);line(d.states.slice(0,k+1),color,5);
 dot(scene.start,7,'#fff',color);dot(q,6,'#fc5d57','white');
 c.lineWidth=3;c.strokeStyle='#fff';c.beginPath();c.moveTo(xx(q),yy(q));c.lineTo(xx(q),yy(q)-36);c.stroke();
 c.fillStyle='#f35952';c.beginPath();c.moveTo(xx(q),yy(q)-36);c.lineTo(xx(q)+25,yy(q)-26);c.lineTo(xx(q),yy(q)-16);c.fill();
 dot(p,8,color,'white');line([p,[p[0]+.48*Math.cos(p[2]),p[1]+.48*Math.sin(p[2])]],color,5);
 const tag=$(side+'Tag');tag.style.color=done&&!d.ok?'#b43828':color;
 tag.textContent=done?(d.ok?'到达':d.reason.includes('timeout')?'超时':d.reason):'行驶中';
 $(side+'Stats').textContent='全程 '+(count/10).toFixed(1)+' s　路长 '+d.length.toFixed(2)+' m　最小净距 '+(100*d.gap).toFixed(1)+' cm';
 $(side+'Path').textContent='已发 '+guides.length+' 条引导'+(g?' · '+reason[g.reason]+' '+(g.t/10).toFixed(1)+' s':'')+(d.modes&&d.modes[k]==='wall'?' · 沿墙中':'')+'　单步 P95 '+d.timing+' ms';
}
function draw(){
 if(!pair.length)return;
 const t=+$('tick').value;
 $('clock').textContent=(t/10).toFixed(1)+' / '+(+$('tick').max/10).toFixed(1)+' s';
 pair.forEach((d,i)=>plot(d,i,t));
 const [a,b]=pair, diff=(a.states.length-b.states.length)/10;
 $('note').textContent=(a.ok&&b.ok?(diff===0?'两侧同时到达':(diff<0?'左侧':'右侧')+'提前 '+Math.abs(diff).toFixed(1)+' s 到达'):'存在未到达的回合，不能直接比较完成时间')+'。全程角加速度均方根为左侧 '+a.rms+'、右侧 '+b.rms+' rad/s²，越低表示转向变化越小。';
}
$('map').onchange=()=>mapChanged();$('seed').onchange=()=>seedChanged();
sides.forEach(id=>$(id).onchange=()=>load(+$('tick').value));
$('reset').onclick=()=>{stop();$('tick').value=0;draw()};
$('next').onclick=()=>{stop();const t=+$('tick').value;$('tick').value=Math.min(+$('tick').max,...pair.flatMap(x=>x.routes.filter(g=>g.t>t).map(g=>g.t)));draw()};
$('tick').oninput=()=>{stop();draw()};$('truth').onchange=draw;
function frame(now){
 if(!playing)return;
 const t=Math.floor(offset+(now-begin)*.01*(+$('speed').value));
 if(t!==+$('tick').value){$('tick').value=t;draw()}
 if(t>=+$('tick').max)stop();else requestAnimationFrame(frame)
}
function anchor(){begin=performance.now();offset=+$('tick').value}
$('speed').onchange=anchor;
$('play').onclick=()=>{if(playing)return stop();if(!pair.length)return;
 if(+$('tick').value===+$('tick').max)$('tick').value=0;
 playing=true;$('play').textContent='暂停';anchor();requestAnimationFrame(frame)};
mapChanged(120);
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    render(args.roots, args.output)
