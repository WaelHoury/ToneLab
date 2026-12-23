/* Run with Node. Simulate asynchronous file and saved-profile selection without a browser. */
"use strict";
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path"),assert=require("node:assert/strict");
const code=fs.readFileSync(path.resolve(__dirname,"../ui/app.js"),"utf8");
const fields=new Map();
function make(k){
 if(!fields.has(k))fields.set(k,{isConnected:true,disabled:false,hidden:false,textContent:"",value:"",
   classList:{add(){},remove(){}},querySelector:make});
 return fields.get(k);
}
let selected=[];
const pending=[];
const ctx=vm.createContext({console,setTimeout,clearTimeout,window:{addEventListener(){}},
 document:{querySelector:make,querySelectorAll:s=>s.includes("#content input")?selected:[],addEventListener(){}},
 fetch:()=>new Promise(()=>{}),enqueue:resolve=>pending.push(resolve)});
const run=src=>vm.runInContext(src,ctx);
run(fs.readFileSync(path.resolve(__dirname,"../ui/studio.js"),"utf8"));
run(code);
run("api=()=>new Promise(enqueue)");
async function test(){
 const slow=run("setFiles('di',[{name:'first.wav'}])"),fast=run("setFiles('di',[{name:'last.wav'}])");
 pending[1]({key:"last"});await fast;
 pending[0]({key:"first"});await slow;
 assert.equal(run("files.di[0].key"),"last");
 run("bindDrops()");
 const saved=make("#saved");
 const select=id=>{saved.value=id;return saved.onchange({target:saved})};
 const obj=id=>({id,title:id,clips:[{role:"di",file:"Take.wav"}],profile:{pickup:"Neck"}});
 const first=select("a"),second=select("b");
 pending[3](obj("b"));await second;pending[2](obj("a"));await first;
 assert.equal(run("files.di[0].key"),"session/b/Take.wav");
 await select("");
 assert.equal(run("files.di"),undefined);
 const session=select("stale");
 run("viewId++;files={}");
 pending[4](obj("stale"));await session;
 assert.equal(run("files.di"),undefined);
 const consent={type:"checkbox",id:"allow_plugin",checked:true};
 run("task='compare';mode='audio';home={history:[],status:{}}");
 const ref=run("setFiles('reference',[{name:'ref.wav'}])");
 await run("run()");
 assert.equal(pending.length,6);
 assert.match(make("#toast").textContent,/finish loading/);
 pending[5]({key:"local"});await ref;
 assert.equal(run("loading.size"),0);
 const forms=run("Object.keys(tools).map(k=>benchControls(k,true,false))");
 assert.equal(forms.length,10);
 assert.ok(forms.every(s=>!s.includes('undefined')));
 assert.match(forms[0],/Tuning &amp; listening preferences/);
 assert.match(forms[0],/retouch/);
 assert.match(run("benchControls('scan',false,true)"),/sweep/);
 assert.doesNotMatch(run("benchResults({clips:[],song:{url:'<tag>'}})"),/<tag>/);
 const chain=run("benchControls('match',true,true)");
 for(const part of ['id="chain"','data-pedal="acoustic"','id="stereo_ir"','host_idle_minutes','reference_shift'])assert.ok(chain.includes(part),part);
 assert.doesNotMatch(run("benchControls('match',true,false)"),/id="chain"/);
 assert.match(run("benchControls('pitch',true,false)"),/semitones/);
 assert.match(run("benchControls('mono',false,false)"),/mono_safe/);
 // Results from untrusted names stay text. Missing values never print as undefined.
 const bad='<img src=x>',chainData={clips:[{name:bad,strings:{fit:{pairs:9,error:1,components:{}}},chain:{input_db:0,output_db:-1,effects:{delay:4,delay_mode:'LR'},paths:[{path:'A',amp:bad,controls:{gain:3,comp:false},pedals:[{kind:'acoustic',settings:{Mix:.5,ABC:bad}}]}]}}],
  artifacts:[],chain:{selected:'a',budget:9,renders_used:8,comparison:[{name:bad,file:'a',fit:1}],confidence:{level:'low',supports:[bad],limits:[]},unsupported:[{kind:'pedal',name:bad,reason:bad}],stages:[{stage:'amps',name:bad,change:bad,status:'failed',reason:bad}]},
  pitch:{passed:false,note:bad,takes:[{name:bad,semitones:1,pick_offset_ms:{}}]},mono:{safe:false,note:bad,takes:[{name:bad,verdict:bad,method:bad}]}};
 ctx.sample=chainData;
 const html=run("benchResults(sample)");
 assert.match(html,/delay_mode LR/);
 assert.doesNotMatch(html,/<img/);
 assert.doesNotMatch(html,/undefined|NaN|\[object/);
 for(const text of ['Complete chain','Not available here','Tuning check','Mono compatibility','Pick by pick'])assert.ok(html.includes(text),text);
 // A failed two-amp request shows its reason and never marks the single amp as the result.
 ctx.sample=Object.assign({},chainData,{chain:Object.assign({},chainData.chain,{requested:'dual',selected:null,confidence:undefined,
  second_amp:{used:false,reason:'No pair. '+bad},alternatives:[{file:'a',name:bad,layout:'single'}],
  comparison:[{name:'Start',file:'s',status:'starting rig',fit:2},{name:bad,file:'a',status:'alternative',layout:'single',fit:1}]})});
 const refused=run("benchResults(sample)");
 assert.match(refused,/No two-amp chain was selected\./);
 assert.match(refused,/No pair\. &lt;img/);
 assert.match(refused,/single-amp result is an alternative/);
 assert.ok(refused.includes('Alternative'));
 assert.doesNotMatch(refused,/>Selected</);
 assert.doesNotMatch(refused,/<img|undefined|NaN|\[object/);
 assert.doesNotMatch(html,/No two-amp chain/);
 // Form values become the exact request types the engine validates.
 const field=(id,value,dataset={})=>({id,value,dataset,type:'text',closest:()=>null});
 let sent;ctx.capture=v=>{sent=v};
 fields.set('#ampNames',{value:'auto, Second amp'});
 assert.match(code,/input\('gain','[^']+','','number'/);
 selected=[{...field('gain',''),type:'number'},field('chain','auto'),field('stereo_ir','no',{choice:''}),field('strings','',{choice:''}),field('ampNames','auto',{local:''})];
 run("task='match';mode='at5';choice.clear();api=async(k,v)=>{if(k==='submit'){capture(v);return {id:'sample'}}return {status:'failed',message:'Stop'}}");
 await run("run()");
 assert.deepEqual(JSON.parse(JSON.stringify(sent)),{task:'match',mode:'at5',chain:'auto',stereo_ir:false,amps:['auto','Second amp'],models:[]});
 clearTimeout(run("timer"));
 assert.match(chain,/Read controls/);
 assert.match(chain,/edit_fixed_pedals/);
 assert.match(chain,/blind_review/);
 assert.match(chain,/harmonic_ir/);
 fields.set('#edit_ir_bands',{value:'[{"hz":1500,"db":-2,"octaves":0.1}]'});
 assert.equal(run("(()=>{const r={};readEdits(r);return r.ir_bands[0].hz})()"),1500);
 fields.set('#edit_ir_bands',{value:'[invalid]'});
 assert.throws(()=>run('readEdits({})'),/Check JSON/);
 fields.delete('#edit_ir_bands');
 selected=[consent];
 run("task='reamp';mode='tonex';api=async k=>k==='submit'?{id:'sample'}:{status:'failed',message:'Bad preset'}");
 await run("run()");
 assert.equal(consent.checked,false);
 clearTimeout(run("timer"));
 assert.equal(run("new Set(Array.from({length:64},(_,i)=>takeLetter(i))).size"),64);
 console.log("Studio checks passed, including 2.2 panels, pending uploads and escaping");
}
test().catch(err=>{console.error(err);process.exitCode=1});
