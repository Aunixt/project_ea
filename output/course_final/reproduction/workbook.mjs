import fs from 'node:fs/promises';
import {Workbook,SpreadsheetFile,FileBlob} from '@oai/artifact-tool';
const {rows,summary}=JSON.parse(await fs.readFile('tmp/course/book.json','utf8'));
const wb=Workbook.create(),root='output/course_final/',out=root+'实验结果汇总.xlsx';
const stats=['静态总览','场景对照','动态与堵门','权重对照'];
const sheets=[...stats,'逐回合'].map(n=>wb.worksheets.add(n));
const font={name:'Helvetica Neue',size:10,color:'#142F48'};
const col=i=>String.fromCharCode(65+i);
const data=rows.map(r=>[r.job,r.phase,r.scene,r.method,r.seed,r.algorithm_seed??null,r.success,r.collision,r.failure_reason||'到达',r.sim_time_s,r.path_length_m,r.min_clearance_m,r.decision_mean_ms,r.p95_ms||null,r.decision_max_ms,r.global_planning_ms,r.obstacle_weight===''?null:r.obstacle_weight,r.wait_s??null,r.replan_attempts??null,r.min_dynamic_clearance_m??null]);
const raw=sheets[4],last=rows.length+1;
raw.getRange('A1:T'+last).values=[['回合编号','阶段','场景','算法','地图种子','算法种子','成功','碰撞','终止原因','仿真时长 (s)','里程 (m)','净距 (m)','平均决策 (ms)','P95 (ms)','最慢步 (ms)','规划 (ms)','障碍权重','等待 (s)','重规划次数','动态净距 (m)'],...data];
raw.getRange('A1:T'+last).format.font=font;
raw.getRange('A1:T'+last).format.rowHeight=17;
raw.tables.add('A1:T'+last,true,'Episodes').style='TableStyleMedium2';
raw.getRange('A1:T1').format.rowHeight=26;
raw.getRange('A1:T1').format.font={...font,bold:true,color:'#FFFFFF'};
raw.getRange('A2:A'+last).setNumberFormat('0000');
raw.getRange('J2:T'+last).setNumberFormat('0.000');
raw.getRange('S2:S'+last).setNumberFormat('0');
raw.getRange('A1:T1').format.columnWidth=17;
raw.getRange('C1:D1').format.columnWidth=21;raw.getRange('I1').format.columnWidth=24;
raw.freezePanes.freezeRows(1);
const groups=[summary.filter(x=>x.group==='静态'&&x.scene==='总计'),summary.filter(x=>x.group==='静态'&&x.scene!=='总计'),summary.filter(x=>x.group==='动态'),summary.filter(x=>x.group==='权重').sort((a,b)=>a.scene-b.scene)];
const src=x=>"'逐回合'!$"+x+"$2:$"+x+"$"+last;
for(let i=0;i<4;i++){
 const sh=sheets[i],g=groups[i],end=g.length+6;
 sh.showGridLines=false;
 sh.getRange('A1:Q'+end).format.font=font;
 sh.getRange('A1:Q'+end).format.verticalAlignment='center';
 sh.getRange('A1:Q'+end).format.rowHeight=18;
 sh.getRange('A1').format.columnWidth=2;
 sh.getRange('B1:C1').format.columnWidth=21;
 sh.getRange('D1:J1').format.columnWidth=10;
 sh.getRange('K1:Q1').format.columnWidth=14;
 sh.getRange('B2').values=[[['静态导航表现','三类地图分组结果','移动障碍下的表现','窄门障碍权重实验'][i]]];
 sh.getRange('B2:Q2').format.borders={bottom:{style:'thin',color:'#9EB8C9'}};
 sh.getRange('B2').format.font={...font,size:14,bold:true};sh.getRange('B2').format.rowHeight=28;
 sh.getRange('B3').values=[[stats[i]]];
 sh.getRange('B5').values=[['来源为逐回合记录与分组统计。长度和时间仅计成功样本，连续指标先按地图平均。空白表示不适用或无样本。']];
 sh.getRange('B5').format.font={...font,italic:true,color:'#446376'};
 sh.getRange('B6:Q6').values=[[i===3?'障碍权重':'场景','算法','回合','到达','到达率','碰撞','碰撞率','超时','其他失败','长度 (m)','时间 (s)','净距 (m)','平均决策 (ms)','P95 (ms)','等待 (s)','重规划次数']];
 sh.getRange('B6:Q6').format={fill:'#163752',font:{...font,bold:true,color:'#FFFFFF'},horizontalAlignment:'center',verticalAlignment:'center',wrapText:true,rowHeight:32};
 sh.getRange('B7:Q'+end).values=g.map(r=>[i===3?Number(r.scene):r.scene,r.method,null,null,null,null,null,null,null,...['path_length_m','sim_time_s','min_clearance_m','decision_mean_ms','p95_ms','wait_s','replan_attempts'].map(k=>r[k+'_avg']??null)]);
 sh.getRange('D7:J'+end).formulas=g.map((r,j)=>{
   let n=j+7,crit=[src('D'),'$C'+n];
   if(i===3)crit.push(src('C'),'"narrow"',src('Q'),'$B'+n);
   else if(i===2)crit.push(src('B'),'"moving"',src('C'),r.scene==='可通行'?'"<>door_closed"':'$B'+n);
   else {crit.push(src('B'),'"<>weight"',src('B'),'"<>moving"');if(i===1)crit.push(src('C'),'$B'+n)}
   let c=crit.join(',');
   return ['=COUNTIFS('+c+')','=SUMIFS('+src('G')+','+c+')','=IF(D'+n+'=0,"n.a.",E'+n+'/D'+n+')','=SUMIFS('+src('H')+','+c+')','=IF(D'+n+'=0,"n.a.",G'+n+'/D'+n+')','=COUNTIFS('+c+','+src('I')+',"timeout")+COUNTIFS('+c+','+src('I')+',"timeout_stalled")','=D'+n+'-E'+n+'-G'+n+'-I'+n];
 });
 sh.getRange('D7:Q'+end).format.horizontalAlignment='right';
 for(const c of ['F','H'])sh.getRange(c+'7:'+c+end).setNumberFormat('0.0%');
 sh.getRange('K7:Q'+end).setNumberFormat('0.000');
 sh.getRange('F7:F'+end).format.fill='#DDF1ED';
 sh.getRange('H7:H'+end).conditionalFormats.add('cellIs',{operator:'greaterThan',formula:0,format:{fill:'#FFE5D8',font:{color:'#9A3822'}}});
 if(i===1||i===2)sh.freezePanes.freezeRows(6);
}
wb.recalculate();
const x=await SpreadsheetFile.exportXlsx(wb);await x.save(out);
const w=await SpreadsheetFile.importXlsx(await FileBlob.load(out));
for(let i=0;i<5;i++){
 const name=sheets[i].name;
 const sh=w.worksheets.getItemAt(i);
 if(sh.name!==name)throw Error('tab order');
 if(i<4){
 const check=sh.getRange('D7:J'+(groups[i].length+6)).values;
 groups[i].forEach((r,j)=>[r.n,r.success,r.rate,r.collision,r.collision_rate,r.timeout,r.other].forEach((v,k)=>{if(typeof check[j][k]!=='number'||Math.abs(check[j][k]-v)>1e-8)throw Error(JSON.stringify([i,j,k,v,check[j]]))}));
 }else if(sh.getRange('A'+last).values[0][0]!==rows.at(-1).job)throw Error('row count');
 const preview=await w.render({sheetName:name,range:i===4?'A1:J6':'A1:N11',scale:.8,format:'png'});
 await fs.writeFile('tmp/course/tab'+i+'.png',new Uint8Array(await preview.arrayBuffer()));
}
console.log((await w.inspect({kind:'table',range:'静态总览!B6:J8',include:'values,formulas',tableMaxRows:3,tableMaxCols:9,maxChars:480})).ndjson);
console.log((await w.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME[?]|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:10}})).ndjson);
console.log('Validated',rows.length,summary.length);
