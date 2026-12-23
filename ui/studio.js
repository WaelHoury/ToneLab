"use strict";
// Extend the shared workspaces. The browser never opens a plugin or follows a reference URL.
const drawer = (name, body, open=false) => '<details class="drawer" '+(open?'open':'')+'><summary>'+esc(name)+'</summary><div class="stack">'+body+'</div></details>';
function priorSessions(predicate=()=>true,label="None"){
 return Object.fromEntries([["",label],...home.history.filter(predicate).map(s=>[s.id,s.title+" · "+s.id.slice(9,15)])]);
}
const tri=(id,label,auto,yes,no)=>'<label>'+label+'<select id="'+id+'" data-choice><option value="">'+esc(auto)+'</option><option value="yes">'+esc(yes)+'</option><option value="no">'+esc(no)+'</option></select></label>';
const PEDALS={acoustic:'Acoustic simulator',compressor:'Compressor',eq:'Graphic EQ',drive:'Overdrive'};
function chainControls(){
 return drawer('Complete chain search',select('chain','Search',{'':'Amp and cabinet only',auto:'Automatic · one or two amps',single:'One amp with pedals',dual:'Two amps with pedals'})+
  '<div class="row">'+Object.entries(PEDALS).map(([k,t])=>'<label class="switch"><input type="checkbox" data-local data-pedal="'+k+'" checked>'+esc(t)+'</label>').join('')+'</div>'+
  '<label>AmpliTube amps · optional<input id="ampNames" data-local type="text" maxlength="400" placeholder="auto, or names separated by commas"></label>'+
  row('<button class="tiny" id="findDevices">Show my pedals and amps</button><span class="sub" id="deviceInfo" role="status"></span>')+
  '<p class="sub">Selects and adjusts amps, pedals, cabinets and effects together. Pedals and amps come from your own saved presets. Control trials set the number of plugin renders. Use 40 or more.</p>',true)+
  drawer('AmpliTube session',input('host_idle_minutes','Keep AmpliTube loaded · minutes',20,'number','min="0" max="120"')+
  '<p class="sub">The next job starts without the long plugin load. Use 0 to close it after this job. It also closes when you open an IK application.</p>');
}
function structured(id,label,example){
 return '<label>'+label+'<textarea id="'+id+'" rows="2" placeholder="'+esc(example)+'"></textarea></label>';
}
function readEdits(r){
 for(const k of ['ir_bands','fixed_pedals','amp_controls','review']){
  const value=$('#edit_'+k)?.value?.trim();
  if(!value)continue;
  try{r[k]=JSON.parse(value)}catch(e){throw Error('Check JSON in '+k.replaceAll('_',' '))}
 }
 if(r.base_preset){
  if(r.chain||r.ambience||r.amp_controls||r.fixed_pedals)throw Error('Use preset controls with chain search and automatic ambience off.');
  for(const key of ['gain','trim','custom_ir','pickup','tilt'])delete r[key];
  const editor=$('#presetEditor');
  if(editor?.dataset?.source && editor.dataset.source!==r.base_preset.key)throw Error('Read the controls on the new preset first.');
  for(const field of $$('[data-control]')){
   if(!field.value.trim())continue;
   const values=field.value.split(',').map(v=>{
    if(!v.trim())throw Error('Enter a value for '+field.dataset.control);
    return Number.isFinite(+v)?+v:v.trim()
   });
   const map=values.length===1?'controls':'vary';
   (r[map]??={})[field.dataset.control]=values.length===1?values[0]:values;
  }
 }
}
function chainRequest(r){
 readEdits(r);
 if(!r.chain)return;
 const boxes=$$('[data-pedal]');
 if(boxes.length)r.pedals=boxes.filter(b=>b.checked).map(b=>b.dataset.pedal);
 const names=($('#ampNames')?.value||'').split(',').map(s=>s.trim()).filter(Boolean);
 if(names.length)r.amps=names;
}
async function warmHost(stopIt=false){
 const box=$('#warm');if(!box)return;
 let d;
 try{d=await api('host',{action:stopIt?'stop':'status'})}catch(e){toast(e.message);return}
 if(!box.isConnected)return;
 box.innerHTML='<h3>AmpliTube session</h3><p>'+(d.running?esc(d.message||'Loaded')+' · '+fmt(d.renders)+' renders · closes after '+fmt(d.idle_minutes)+' idle minutes':'Not loaded')+'</p>'+(d.running?'<button class="tiny" id="release">Close AmpliTube session</button>':'');
 if($('#release')&&d.running)$('#release').onclick=()=>warmHost(true);
}
function benchControls(key,ref,link){
 const isMatch=key==='match', audition=key==='compare',audio=mode==='audio';
 let s='';
 if(ref){
  s+=drawer('Reference preparation',grid(select('preparation','Local cleanup',{off:'Unchanged',survey:'Survey only',focus:'Focus by stereo position',harmonic:'Reduce percussion',combined:'Focus + reduce percussion'})+input('pan','Pan · −1 left to +1 right',0,'number','min="-1" max="1"'))+
   '<p class="sub">Survey compares channels and suggests a position. Check the original by ear. A centered singer can follow the same notes as a guitar.</p>'+
   row(input('song_url','YouTube bookmark · optional','','text','placeholder="Paste link with timestamp" maxlength="512"')+'<button class="tiny" id="stamp">Use link time</button>')+
   '<p class="sub">Stored as a bookmark only. Choose a local recording above. Keep start at zero for a pre-trimmed excerpt.</p>');
 }
 if(isMatch&&link)s+=chainControls()+
 drawer('Refine an AmpliTube preset',drop('base_preset','Trusted .at5p file · optional')+
  '<p class="sub">Use the preset instead of a chain search. The existing input, amp and rack settings carry over. Enter one value to lock a change, or comma-separated values for trials. Leave other controls blank to preserve them.</p>'+
  '<button class="tiny" id="readPreset">Read controls</button><div id="presetEditor"></div>')+
 drawer('Cabinet and device overrides',drop('cabinet_ir','Cabinet A · optional short WAV, AIFF or FLAC')+
  '<p class="sub">Use a single chain or an imported preset for a cabinet file. Choose a chain and explicit amp names for these JSON overrides.</p>'+
  structured('edit_amp_controls','Fixed amp parameters','{"AmpName":{"Gain_AmpName":5}}')+
  structured('edit_fixed_pedals','Fixed pedals in order','[{"device":"drive-1","settings":{"Drive":2}}]')+
  '<p class="sub">For new rigs, enable ambience to use these rack controls.</p>'+
  grid(select('delay_mode','Delay routing',{'':'Template',LR:'Left / right',Mono:'Mono',Stereo:'Stereo',PingPong:'Ping pong'})+input('delay_filter','Delay filter · Hz')+input('reverb_color','Reverb color · Hz')+input('reverb_density','Reverb density · %')));
 if(isMatch||key==='ir')s+=drawer('Harmonics and fine EQ',check('harmonic_ir','Fit stable partials shared by both performances')+
  structured('edit_ir_bands','Fine EQ · JSON array','[{"hz":2500,"db":-1,"octaves":0.2}]')+
  '<p class="sub">Use a sustained single-note passage. For audio exports, leave joint rig search off. Band width is the standard deviation in octaves.</p>');
 if(isMatch||audition||key==='ir'||key==='profile'||key==='scan'||key==='reamp')s+=drawer('Recording diagnostics',
  select('cleanup','Repeated buffers',{'':'Off',inspect:'Inspect only',repair:'Soften abrupt joins on a copy'})+
  '<p class="sub">Checks the DI or imported takes. Keep the original performance for comparison.</p>');
 if(isMatch||audition||key==='ir')s+=drawer('Independent listening',check('blind_review','Create an anonymous local review folder')+
  (audition?'':structured('edit_review','Apply approved feedback · JSON','{"session":"…","choice":"Sample-01","direction":"less fizz"}'))+
  '<p class="sub">Give the reviewer only the Review folder. Applying feedback adjusts the next fit target. Use the same input or the chosen preset.</p>');
 if(key==='pitch')s+=drawer('Tuning',grid(input('semitones','Semitones · −12 to 12','','number','min="-12" max="12" placeholder="Detect from reference"'))+
  '<p class="sub">Leave blank and add a reference to detect the difference. The report checks the first, middle and last pick. Use it to preview a tuning, then retune the guitar for the recording.</p>',true);
 if(key==='mono')s+=drawer('Correction',check('mono_safe','Create a corrected version when needed',true)+
  '<p class="sub">Tries polarity, arrival time and phase in that order and keeps the smallest change that works. Good files are left unchanged.</p>',true);
 if(isMatch||key==='ir')s+=drawer('Left and right cabinet',grid(tri('stereo_ir','Cabinet response',link?'Automatic':'Same for both sides','Fit left and right separately','Same for both sides')+input('width','Stereo width · 0–1.5','','number','min="0" max="1.5" placeholder="1"'))+
  '<p class="sub">Width is added so that it disappears in mono instead of cancelling.</p>');
 if(isMatch||audition||key==='ir'){
  s+=drawer('Individual strings',grid(tri('strings','Compare every pick','Automatic','Always','Off')+input('reference_shift','Move reference · semitones','','number','min="-12" max="12" placeholder="0"'))+
   '<p class="sub">Matches attack, tone and ring pick by pick, also while other strings ring. Move the reference if your take uses another tuning.</p>');
  s+=drawer('Notes & validation',check('align','Pair individual notes and estimate playing drift',true)+
    '<p class="sub">Use a reference for note matching. The default split reserves the last 28%. Mark passages below to override it. Times are relative to the selected clips.</p>'+
    '<div id="segments"></div>'+row('<button id="addSpan" class="tiny">+ Add passages</button><button id="clearSpans" class="tiny">Use default split</button>'));
 }
 if(isMatch||key==='ir'){
  s+=drawer('Tuning & listening preferences',input('direction','Tonal changes','','text','placeholder="Less fizz, more vocal and a tighter pick attack" maxlength="300"')+
   check('use_preferences','Apply a small bias from saved listening picks')+
   (audio&&isMatch?check('retouch','Adjust the take directly instead of fitting to a modified reference'):'')+
   row('<button class="tiny" id="previewTune">Preview adjustments</button><span id="previewText" class="sub" role="status"></span>')+
   select('parent','Link to a previous version',priorSessions())+
   '<p class="sub">Try warmth, brightness, bass, mids, edge, compression, drive or sustain. Reserved audio is scored against the original target.</p>');
 }
 if(isMatch){
  s+=drawer('Rig search',check('search',link?'Search control combinations and enabled ambience':'Search drive, compression, pick attack, EQ and cabinet options')+
   (link?'<p>Uses your control trial budget. Enable ambience for effect trials. Explicit settings stay fixed.</p>':
    grid(input('budget','Trials per take · 1–120',24,'number','min="1" max="120"')+check('ambience','Include chorus, delay and room'))+
    '<p class="sub">Joint search replaces the filter-only fit. Use 24 or more trials for space and dynamics. No hardware controls change.</p>'+
    drop('impulses','Mic and cabinet IRs · optional',true)+
    '<p class="sub">For a cabless export, check amp-only above and supply short IRs in WAV, AIFF or FLAC. Use one trial per IR plus at least seven for blends and refinement.</p>'+
    (audio?input('resume','Resume audio search · previous session ID','','text','placeholder="Leave blank for a fresh run" maxlength="24"'):'')
   ));
 }
 if(key==='profile'){
  s+=drawer('Pickup calibration',select('calibrate','Compare with a saved DI',priorSessions(s=>s.profile,'Measure a new baseline'))+
   '<p>Record the same notes three times softly, normally and hard. Leave the interface gain fixed. Compare the response across pickups and guitar controls.</p>',true);
 }
 if(key==='scan'&&audio)s+=drawer('Measurement settings',input('setting','Setting label','','text','placeholder="Gain 4 · ribbon mic" maxlength="70"')+drop('di','Matching DI · optional')+
  select('saved','Reuse a profile',priorSessions(s=>s.profile,'No DI'))+grid(input('di_start','DI start · s',0)+select('di_channel','DI channel',{mix:'Auto',left:'Left only',right:'Right only'}))+'<p class="sub">Matching exports to the original dry performance reveals the change from soft to hard playing. Supply the same length and starting point.</p>');
 if(link&&key==='scan')s+=drawer('Gain sweep',check('sweep','Measure two extra gain settings per selected model')+'<p>Uses up to three times as many offline recalls. No gain setting is saved in your plugin.</p>');
 return s?'<div class="options">'+s+'</div>':'';
}
function spanRow(v){
 const line=document.createElement('div');line.className='spanline';
 line.innerHTML='<label>Phrase<input maxlength="60" value="'+esc(v.name)+'"></label>'+
   '<label>Use<select><option value="fit">Fit</option><option value="held">Reserve</option></select></label>'+
   ['Reference · s','Take · s','Length · s'].map((t,i)=>'<label>'+t+'<input type="number" step="any" min="0" value="'+esc([v.start,v.take_start,v.seconds][i])+'"></label>').join('')+
   '<button class="tiny" aria-label="Remove passage">×</button>';
 line.querySelector('select').value=v.role;
 line.querySelector('button').onclick=()=>line.remove();
 $('#segments').append(line);
}
function getSpans(){
 return $$('.spanline').map(line=>{
  const [name,role,start,take_start,seconds]=[...line.querySelectorAll('input,select')].map(e=>e.value);
  if(!start||!take_start||!seconds)throw Error('Fill in all passage times.');
  return {name,role,start:+start,take_start:+take_start,seconds:+seconds};
 });
}
const toneChanges=d=>d.changes.map(v=>v.target+' '+(v.amount>0?'+':'')+v.amount).join(' · ');
function bindBench(){
 if($('#chain'))$('#chain').onchange=()=>{const b=$('#budget');if(b&&$('#chain').value&&+b.value<24)b.value=48};
 if($('#readPreset'))$('#readPreset').onclick=async()=>{
  const item=files.base_preset?.[0], out=$('#presetEditor');
  if(!item)return toast('Choose a preset first.');
  try{
   const d=await api('controls',{key:item.key});
   if(!out.isConnected||files.base_preset?.[0]!==item)return;
   out.dataset.source=item.key;
   out.innerHTML='<label>Find a control<input type="search" data-local placeholder="Filter by device or parameter"></label>'+table(['Control','Saved','New value or trials'],Object.entries(d).map(([k,v])=>[esc(k),esc(v),'<input aria-label="'+esc(k)+'" data-control="'+esc(k)+'" data-local type="text">']));
   out.querySelector('input[type="search"]').oninput=e=>{
    const term=e.target.value.trim().toLowerCase();
    for(const field of out.querySelectorAll('[data-control]'))field.closest('tr').hidden=!field.dataset.control.toLowerCase().includes(term);
   };
  }catch(e){toast(e.message)}
 };
 if($('#findDevices'))$('#findDevices').onclick=async()=>{
  const out=$('#deviceInfo');out.textContent='Reading your presets…';
  try{
   const d=await api('devices');if(!out.isConnected)return;
   out.textContent=Object.keys(d.pedals).length+' pedals · '+Object.keys(d.amps).length+' amps';
   modal('<h2>Devices in your presets</h2>'+table(['Pedal','Available','Note'],Object.entries(PEDALS).map(([k,t])=>[esc(t),d.support[k].available?'Yes':'No',esc(d.support[k].reason||'')]))+
    table(['Pedal','Model ID','Ranges'],Object.entries(d.pedals).map(([k,v])=>[esc(k),esc(v.id),esc(JSON.stringify(v.ranges))]))+
    table(['Amp name','Character','Saved parameters'],Object.entries(d.amps).map(([k,v])=>[esc(k),esc(Object.keys(v.styles).join(', ')),esc(JSON.stringify(v.parameters||{}))])));
  }catch(e){if(out.isConnected)out.textContent=e.message}
 };
 if($('#addSpan'))$('#addSpan').onclick=()=>{
  const length=+$('#seconds').value,spans=getSpans();
  if(spans.length>=12)return toast('Up to twelve passages.');
  if(!spans.length){
   if(length<1)return toast('Choose at least a second for two passages.');
   const n=Math.max(.5,Math.min(length-.5,Math.round(length*.65*1000)/1000));
   spanRow({name:'Opening',role:'fit',start:0,take_start:0,seconds:n});
   spanRow({name:'Ending',role:'held',start:n,take_start:n,seconds:+(length-n).toFixed(4)});
  }else spanRow({name:'Phrase '+(spans.length+1),role:'fit',start:0,take_start:0,seconds:1});
 };
 if($('#clearSpans'))$('#clearSpans').onclick=()=>$('#segments').replaceChildren();
 if($('#stamp'))$('#stamp').onclick=async()=>{
  const source=$('#song_url'),time=$('#start'),url=source.value,old=time.value;
  const d=await api('song',{url});
  if(!source.isConnected||source.value!==url||time.value!==old)return;
  if(d.start_s==null)return toast('No timestamp found. Set the recording start manually.');
  time.value=d.start_s;toast('Reference start set to '+fmt(d.start_s,' s')+'.');
 };
 if($('#previewTune'))$('#previewTune').onclick=async()=>{
  const out=$('#previewText'),direction=$('#direction').value;
  const d=await api('tuning',{direction});
  if(out.isConnected&&direction===$('#direction').value)
   out.textContent=(toneChanges(d.direction)||'No tone commands')+(d.direction.unrecognized.length?' · Skipped '+d.direction.unrecognized.join(', '):'')+' · '+d.preferences.sessions+(d.preferences.sessions===1?' saved pick':' saved picks');
 };
 if($('#browseSounds'))$('#browseSounds').onclick=browseSounds;
 if($('#guide'))$('#guide').onclick=onboard;
}
function onboard(){
 modal('<h2>ToneLab 2.2</h2><p>Start with a short local recording. For a first comparison, choose your reference and two exports of the same lick.</p>'+
 '<ol><li>Use Reference to listen for a clear guitar channel.</li><li>Choose Listen for a blind comparison or Match for a fitted version.</li><li>Reserve a phrase. Compare your best take against the original before keeping it.</li></ol>'+
 '<p>The demo makes an eight-second phrase and two processed takes locally. It opens a blind session. Press Space to play, then 1–3 to switch. Reveal the takes to inspect each note.</p>'+
 '<button class="primary" id="demo">Try the local demo</button><p class="sub">No plugins required. The demo creates a session on this device.</p>'+
 table(['System','Detected'],Object.entries(home.status).map(([k,v])=>[esc(k),esc(v)])));
 $('#demo').onclick=async e=>{
  if(busy)return toast('Wait for the current batch.');
  const origin=viewId,button=e.currentTarget;button.disabled=true;
  try{const j=await api('demo');$('#dialog').close();await follow(j.id,origin)}finally{button.disabled=false}
 };
}
function browseSounds(){
 modal('<h2>Measured sound library</h2><div class="stack">'+
 grid(select('soundRef','Target',priorSessions(s=>s.reference,'Browse without a target'))+select('soundDI','Guitar',priorSessions(s=>s.profile,'Any DI')))+
 grid(input('findSound','Model or setting','','search')+select('soundTouch','Picking level',{all:'Full take',soft:'Soft',medium:'Medium',hard:'Hard'}))+
 row(check('sameDI','Exact DI only')+'<button id="lookup" class="primary">Rank sounds</button>')+
 '<div id="sounds" role="status"></div></div>');
 const out=$('#sounds');let ticket=0;
 const lookup=async()=>{
  const t=++ticket;
  out.textContent="Checking local measurements…";
  try{
   const d=await api('library',{reference:$('#soundRef').value,profile:$('#soundDI').value,exact:$('#sameDI').checked,query:$('#findSound').value,touch:$('#soundTouch').value});
   if(t!==ticket)return;
   out.innerHTML='<p>'+d.count+' settings · '+esc(d.note)+'</p>'+(d.items.length?
    table(['Model','Rig','DI','Error','Response'],d.items.map(r=>{
     let rig=r.rig;
     try{const p=JSON.parse(rig);rig='Gain '+fmt(p.gain)+' · Trim '+fmt(p.trim,' dB')}catch{}
     return [esc(r.name),esc(rig),r.same_di==null?'—':r.same_di?'Same':'Other',fmt(r.error),fmt(r.dynamics?.response_ratio)];
    })):'<p>Index exported takes or scan selected models first.</p>')+
   '<p class="sub">Showing up to 60 results. Response is the output dynamic span divided by the recorded DI span.</p>';
  }catch(e){if(t===ticket)out.textContent=e.message}
 };
 $('#lookup').onclick=lookup;lookup();
}

const STAGE={accepted:'good',rejected:'',failed:'bad',skipped:''};
function chainPath(p){
 return '<p><b>Amp '+esc(p.path)+' · '+esc(p.amp)+'</b> · '+esc([...p.pedals.map(v=>(PEDALS[v.kind]||v.kind)+' '+Object.entries(v.settings).map(([k,x])=>k+' '+(typeof x==='number'?fmt(x):x)).join(', ')),
  Object.entries(p.controls).filter(([,x])=>typeof x==='number').map(([k,x])=>k+' '+fmt(x)).join(', ')].join('  →  '))+'</p>';
}
function chainResults(d){
 const c=d.chain;if(!c)return '';
 let out='';
 if(c.comparison?.length)out+=panel('Complete chain',table(['Version','Search passage','Reserved','Picks reserved','Mono loss'],c.comparison.map(v=>['<b>'+esc(v.name)+'</b>'+(v.file===c.selected?' '+tag('Selected','good'):v.status==='alternative'?' '+tag('Alternative',''):''),fmt(v.fit),'<b class="good">'+fmt(v.held)+'</b>',fmt(v.picks_held),fmt(v.mono_loss_db,' dB')]))+
  (c.requested==='dual'&&!c.selected?'<p class="bad"><b>No two-amp chain was selected.</b> '+esc(c.second_amp?.reason||'')+(c.alternatives?.length?' The single-amp result is an alternative.':'')+'</p>':'')+
  (c.confidence?'<p>'+[...c.confidence.supports,...c.confidence.limits].map(esc).join('<br>')+'</p>':'')+'<p class="sub">'+c.renders_used+' of '+c.budget+' renders used. Lower is closer. Judge by the reserved column, then listen.</p>',c.confidence?tag(c.confidence.level+' confidence'):'');
 for(const v of d.clips.filter(v=>v.chain))out+=panel(v.name+' · Settings',v.chain.paths.map(chainPath).join('')+'<p>'+esc(['Input '+fmt(v.chain.input_db,' dB'),...Object.entries(v.chain.effects||{}).filter(([,x])=>x).map(([k,x])=>k+' '+(typeof x==='number'?fmt(x):String(x))),'Output '+fmt(v.chain.output_db,' dB')].join('  →  '))+'</p>',tag('Recall checked','good'));
 if(c.unsupported?.length)out+=panel('Not available here',table(['Type','Name','Reason'],c.unsupported.map(v=>[esc(v.kind),esc(v.name),esc(v.reason)])));
 if(c.stages?.length)out+=panel('Chain search log','<details><summary>Inspect '+c.stages.length+' decisions</summary>'+table(['Stage','Rig','Change','Error','Result','Reason'],c.stages.map(v=>[esc(v.stage),esc(v.name),esc(v.change),fmt(v.error),tag(v.status,STAGE[v.status]||''),esc(v.reason||'')]))+'</details>');
 return out;
}
function toolResults(d){
 let out='';
 if(d.pitch?.takes)out+=panel('Tuning check',table(['Take','Shift','First pick','Middle','Last pick','Drift','Tuning error','Attack change'],d.pitch.takes.map(v=>[esc(v.name),fmt(v.semitones,' st'),...['first','middle','last'].map(k=>fmt(v.pick_offset_ms[k],' ms')),fmt(v.tempo_drift_ms_per_s,' ms/s'),fmt(v.cents_error,' ct'),fmt(v.attack_change_db,' dB')]))+'<p class="sub">'+esc(d.pitch.note)+'</p>',tag(d.pitch.passed?'Tempo held':'Check timing',d.pitch.passed?'good':''));
 if(d.mono?.takes)out+=panel('Mono compatibility',table(['Take','Result','Correction','Before','After','Worst band'],d.mono.takes.map(v=>[esc(v.name),esc({mono:'Already mono',safe:'Safe',check:'Partial cancellation',cancels:'Cancels'}[v.verdict]||v.verdict),esc(v.method),fmt(v.before?.loss_db,' dB'),fmt(v.after?.loss_db,' dB'),fmt((v.after||v.before)?.worst_band_db,' dB')]))+'<p class="sub">'+esc(d.mono.note)+'</p>',tag(d.mono.safe?'Safe':'Listen in mono',d.mono.safe?'good':''));
 if(d.reference_shift)out+='<p class="sub">Reference moved by '+fmt(d.reference_shift.semitones)+' semitones · last pick '+fmt(d.reference_shift.pick_offset_ms.last,' ms')+' from its original time.</p>';
 const s=d.clips.filter(c=>c.strings);
 if(s.length)out+=panel('Pick by pick',table(['Take','Section','Picks','Error','Tone','Attack','Ring','Attack bias','Ring bias'],s.flatMap(c=>['fit','held'].filter(k=>c.strings[k]).map(k=>{const v=c.strings[k],p=v.components;return [esc(c.name),k==='held'?'Reserved':'Fit',fmt(v.pairs),fmt(v.error),fmt(p.tone_db),fmt(p.attack_db),fmt(p.ring_db),fmt(v.attack_bias_db,' dB'),fmt(v.ring_bias_db,' dB')]})))+
  '<p class="sub">Errors in dB, compared pick by pick. A positive bias means more attack or a longer ring than the reference.</p>',d.artifacts?.includes('Strings.csv')?linkFile('Strings.csv','Every pick · CSV'):'');
 const picks=(d.reference||d.di)?.strings;
 if(picks?.notes?.length)out+=drawer((d.reference?'Reference':'Guitar')+' picks · '+picks.notes.length,table(['Time','Note','String','Fret','Attack','Decay','Rings for'],picks.notes.slice(0,240).map(n=>[fmt(n.time,' s'),esc(n.note),fmt(n.string),fmt(n.fret),fmt(n.attack_db,' dB'),fmt(n.decay_db_s,' dB/s'),fmt(n.ring_s,' s')]))+'<p class="sub">'+esc(picks.note)+'</p>');
 return out;
}
function benchResults(d){
 let out=chainResults(d)+toolResults(d);
 if(d.recordings)out+=panel('Recording diagnostics',table(['File','Source rate','Repeated blocks','Clicks','Clipped frames','Silent runs','Action'],d.recordings.map(x=>[esc(x.name),fmt(x.sample_rate??48000,' Hz'),fmt(x.repeated_blocks),fmt(x.click_count),fmt(x.clipped_frames),fmt(x.silent_runs.length),x.edited?'Repaired copy':'Unchanged'])));
 const fits=d.clips.filter(c=>c.harmonics).map(c=>[c.name,c.harmonics]);
 if(d.refinement?.cabinet?.harmonics)fits.push(['Preset',d.refinement.cabinet.harmonics]);
 if(fits.length)out+=panel('Harmonic fit',table(['Take','Shared pitches','Partials','Result'],fits.map(([name,h])=>[esc(name),fmt(h.pitches),fmt(h.partials),esc(h.reason||(d.refinement?.cabinet?.accepted===false?'Kept original':'Applied'))])));
 if(d.refinement)out+=panel('Preset refinement','<p>Fixed and selected controls</p>'+table(['Control','Value'],Object.entries({...d.refinement.locked,...d.refinement.changes}).map(([k,v])=>[esc(k),esc(v)])));
 if(d.blind_review)out+=panel('Independent listening','<p>Open the Review folder for level-matched samples and Brief.json. Keep result.json private until the review is complete.</p><code>'+esc((home.status.data||'')+'/sessions/'+d.id+'/Review')+'</code>');
 if(d.review)out+=panel('Review feedback','<p>'+esc(d.review.choice+' · '+d.review.direction)+'</p>');
 const p=d.preparation,g=d.calibration;
 if(d.parent)out+=row('<button class="tiny" data-open="'+esc(d.parent.id)+'">Earlier version · '+esc(d.parent.title)+'</button>');
 if(d.song)out+='<p class="sub">Source bookmark · '+esc(d.song.url)+'</p>';
 if(d.direction||d.preferences)out+=panel('Search target','<p>'+esc(toneChanges(d.direction||{changes:[]})||'Reference')+
  (d.preferences?' · '+d.preferences.sessions+' listening '+(d.preferences.sessions===1?'pick':'picks'):'')+'</p><p class="sub">'+(d.retouch?'Applied directly to each take. Scores use the original reference.':'These adjustments affect fitting only. Reserved scores use the unchanged target.')+'</p>');
 if(p)out+=panel('Source check',cards([['Suggested pan',fmt(p.suggested_pan)],['Other sounds',p.original.contamination],['Layering',p.original.layering],['Cleanup',p.applied?p.method:'Unchanged']])+
  '<p>'+esc(p.original.technique.join(' · '))+'</p>'+table(['Channel','Pitch coverage','Harmonic energy','Level'],p.views.map(v=>[esc(v.channel),fmt(v.pitched_fraction*100,'%'),fmt(v.harmonic_fraction*100,'%'),fmt(v.level_db,' dB')]))+
  '<p class="sub">'+esc(p.note)+(p.sections?'</p><p>'+p.sections.map(a=>esc(a.section)+' · '+(a.applied?esc(a.method):'unchanged')).join(' / '):'')+'</p>',tag(p.confidence+' confidence'));
 if(g)out+=panel('Guitar calibration',cards([['Headroom',fmt(g.headroom_db,' dB')],['Picking range',fmt(g.span_db,' dB')],['Relative trim',fmt(g.match_trim_db,' dB')],['Warmth change',fmt(g.warmth_delta_db,' dB')]])+
  (g.changes?'<p>Change from '+esc(g.label)+'</p>'+table(['Level','Body','Attack','Edge'],g.changes.map(v=>[esc(v.name),...['body_db','attack_db','edge_db'].map(k=>fmt(v[k],' dB'))])):'')+
  '<p class="sub">'+esc(g.note)+'</p>',tag(g.usable?'Usable range':'Check levels'));
 const results=d.clips.filter(c=>c.passages);
 if(results.length)out+=panel('Passage scores',table(['Take','Phrase','Use','Reference','Take start','Time','Error'],results.flatMap(c=>c.passages.map(v=>[esc(c.name),esc(v.name),v.role==='held'?'Reserved':'Fit',fmt(v.start,' s'),fmt(v.take_start,' s'),fmt(v.seconds,' s'),fmt(v.measured?.error)])))+'<p class="sub">Measured against the original reference. Each phrase has equal weight within its group.</p>');
 const al=d.clips.filter(c=>c.alignment),ref=d.clips.findIndex(c=>c.role==='reference');
 if(al.length)out+=panel('Note alignment',
  table(['Take','Pairs','Coverage','Drift','Pitch','Attack','Sustain'],al.map(c=>{
    const a=c.alignment;return [esc(c.name),a.reliable?a.matched:'—',fmt(100*a.coverage,'%'),fmt(a.drift_ms_per_s,' ms/s'),fmt(a.pitch_mae_cents,' ct'),fmt(a.attack_mae_db,' dB'),fmt(a.sustain_mae_db,' dB')];
  }))+'<p class="sub">Select a time to loop a note. Values below are take minus reference. Timbre is an unsigned spectral distance. These checks do not stretch the audio.</p>'+
  al.map(c=>{
   const a=c.alignment;
   if(!a.reliable)return '<p>'+esc(c.name)+' · '+esc(a.reason||'Too few matching notes')+'</p>';
   const cue=(i,t)=>'<button class="tiny" data-note="'+i+'" data-sec="'+Number(t)+'">'+fmt(t,' s')+'</button>';
   return drawer(c.name+' · '+a.matched+' notes',table(['Note','Reference','Take','Pitch','Bend','Timbre','Attack','Sustain'],a.rows.slice(0,120).map(v=>[
    esc(v.note),cue(ref,v.reference_s),cue(d.clips.indexOf(c),v.take_s),fmt(v.pitch_delta_cents,' ct'),fmt(v.bend_delta_cents,' ct'),fmt(v.timbre_db,' dB'),fmt(v.attack_delta_db,' dB'),fmt(v.sustain_delta_db,' dB')
   ]))+(a.rows.length>120?'<p>First 120 pairs shown. The CSV includes all pairs.</p>':''));
  }).join(''),d.artifacts.includes('Notes.csv')?linkFile('Notes.csv','Note pairs · CSV'):'');
 const hints=d.clips.filter(c=>c.diagnosis?.length);
 if(hints.length)out+=panel('What to listen for',hints.map(c=>'<div class="cue"><b>'+esc(c.name)+'</b><span>'+c.diagnosis.map(esc).join('<br>')+'</span></div>').join(''));
 const touch=d.clips.filter(c=>c.dynamics);
 if(touch.length)out+=panel('Dynamic response',table(['Take','Grouped by','Soft','Normal','Hard','Ratio'],touch.map(c=>[esc(c.name),esc(c.dynamics.basis),...[0,1,2].map(i=>fmt(c.dynamics.groups[i]?.output_db,' dB')),fmt(c.dynamics.response_ratio)])));
 for(const c of d.clips.filter(c=>c.recipe)){
  const r=c.recipe,f=r.fx;
  const settings=['Drive '+fmt(r.drive_db,' dB'),'Compression '+fmt(100*r.comp,'%'),'Attack '+fmt(r.attack_db,' dB')];
  if(r.cab)settings.push(r.cab.labels.join(' + ')+(r.cab.b!=null?' · '+fmt(r.cab.mix*100,'% second mic'):''));
  if(f.chorus)settings.push('Chorus '+fmt(f.chorus)+' · '+fmt(f.rate,' Hz'));
  if(f.delay)settings.push('Delay '+fmt(f.ms,' ms')+' · '+fmt(f.delay,'%')+' · '+fmt(f.feedback,'% feedback'));
  if(f.room)settings.push('Room '+fmt(f.room,'%')+' · '+fmt(f.decay,' s'));
  settings.push('Trim '+fmt(r.gain_db,' dB'));
  out+=panel(c.name+' · Local chain','<p>'+esc(settings.join(' → '))+'</p>'+cards(r.eq_db.map((v,i)=>[['150 Hz','600 Hz','2.2 kHz','5 kHz'][i],fmt(v,' dB')])),linkFile(c.recipe_file,'Recipe · JSON'));
 }
 return out;
}
function bindNotes(){
 $$('[data-note]').forEach(b=>b.onclick=()=>{
  if(blind)return;
  stop();active=Number(b.dataset.note);const t=Number(b.dataset.sec);
  position=cueA=Math.max(0,t-.045);cueB=Math.min(data.clips[active].duration,t+.6);
  loop=true;$('#loop').classList.add('on');refreshPlayer();play();
 });
}
