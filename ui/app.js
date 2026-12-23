"use strict";
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const token=$('meta[name=token]').content, content=$('#content');
const esc=x=>String(x??"").replace(/[&<>"']/g,k=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[k]));
const tools={
 match:["Tone optimizer","Match a recording to your rig. Set aside the last phrase for a separate check.","M4 5h16M4 12h16M4 19h16M9 2v6m7 1v6m-8 1v6"],
 analyze:["Reference analyzer","Inspect the guitar part, pick attacks and pitch movement in a chosen passage.","M2 12h3l3-7 4 14 4-14 3 7h3"],
 profile:["Guitar profiles","Save the unprocessed signal at a fixed pickup, volume and tone setting.","M3 19l7-7m0 0-1-4 5-5 7 7-5 5-4-1M4 20a4 4 0 0 1 4-7l3 3a4 4 0 0 1-7 4"],
 scan:["Model library","Search local TONEX metadata, measure exported takes or test models with your DI.","M4 4h5v16H4zM12 4h3v16h-3zM18 5l3 14"],
 reamp:["Batch reamp","Run the same unaltered guitar take through selected local plugin presets.","M3 7h16l-4-4m6 14H5l4 4M19 7l-4 4M5 17l4-4"],
 ir:["IR designer","Design a 48 kHz, 2,048-sample cabinet response or a gentle post-EQ correction.","M4 20V4m0 16h17M8 16l3-11 3 12 3-6 3 4"],
 effects:["Effects analyzer","Look for echoes, decay, stereo width and periodic movement. Results are estimates.","M3 12h2m4-5v10m4-14v18m4-14v10m4-5h1"],
 pitch:["Tuning preview","Hear a take in another tuning at the same tempo. Every pick keeps its place.","M4 18V6m0 12h5m3-9l4-4 4 4m-4-4v14"],
 mono:["Mono check","Find guitar that cancels on one speaker and correct it.","M12 4v16M5 8a6 6 0 0 0 0 8m14-8a6 6 0 0 1 0 8"],
 compare:["Listening studio","Switch between loudness-matched takes, shuffle the names and save your pick.","M4 15v-4a8 8 0 0 1 16 0v4M4 12H2v6h5v-6H4m16 0h2v6h-5v-6h3"]
};
const icon=k=>'<svg class="icon" viewBox="0 0 24 24"><path d="'+(tools[k]?.[2]||k)+'"/></svg>';
const tag=(t,c='')=>'<span class="tag '+c+'">'+esc(t)+'</span>';
const fmt=(x,s='')=>x==null?'—':Number(x).toFixed(2).replace(/\.?0+$/,'')+s;
const panel=(title,body,extra='')=>'<section class="panel"><div class="row"><h2>'+esc(title)+'</h2>'+extra+'</div>'+body+'</section>';
const grid=x=>'<div class="grid">'+x+'</div>';
const row=x=>'<div class="row">'+x+'</div>';
const input=(id,label,v='',type='number',attrs='')=>'<label>'+label+'<input '+attrs+' id="'+id+'" type="'+type+'" '+(type=='number'?'step="any" ':'')+'value="'+esc(v)+'"></label>';
const select=(id,label,opts,v='')=>'<label>'+label+'<select id="'+id+'">'+Object.entries(opts).map(([k,t])=>'<option value="'+esc(k)+'" '+(k==v?'selected':'')+'>'+esc(t)+'</option>').join('')+'</select></label>';
const check=(id,label,yes=false)=>'<label class="switch"><input type="checkbox" id="'+id+'" '+(yes?'checked':'')+'>'+esc(label)+'</label>';
const table=(heads,rows)=>'<div class="scroll"><table><thead><tr>'+heads.map(t=>'<th>'+esc(t)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(t=>'<td>'+t+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const cards=items=>'<div class="stats">'+items.map(([t,v])=>'<div><small>'+esc(t)+'</small><strong>'+esc(v)+'</strong></div>').join('')+'</div>';
let home,task='match',busy=null,timer,choice=new Set(),files={},data,mode='audio',offset=0,request=0,viewId=0;
function toast(t){clearTimeout(timer);$('#toast').textContent=t;$('#toast').hidden=false;timer=setTimeout(()=>$('#toast').hidden=true,7500)}
function modal(body){$('#details').innerHTML=body;$('#dialog').showModal()}
async function api(path,body={},upload=false){
 const r=await fetch('/'+path,{method:'POST',headers:{'X-ToneLab':token},body:upload?body:JSON.stringify(body)});
 const obj=await r.json(); if(!r.ok)throw Error(obj.error||'Please reopen the local app.');return obj;
}

function insights(d){
 const x=d.reference||d.di,m=x?.metrics,G=d.profile,e=d.effects;
 let out='';
 if(d.warnings.length)out+='<div class="notice">'+d.warnings.map(esc).join('<br>')+'</div>';
 if(d.validation){
  const clips=d.clips.filter(c=>c.fit);
  out+=panel('Match report','<p>'+esc(d.validation.method)+' Lower is closer.</p>'+
    table(['Take','Selection','Playback fit','Reserved','Spectrum','Attack','Sustain','Harmonics'],clips.map(c=>{
      const v=c.held||c.fit;return [esc(c.name),fmt(c.selection_error),fmt(c.fit.error),'<b class="good">'+fmt(c.held?.error)+'</b>',...['spectrum','attack_db','tail_db','harmonics_db'].map(k=>fmt(v.components[k]))]
    }))+'<p class="sub">Component errors use the reserved passage where available. A dash means insufficient evidence. These figures do not measure playing feel or exact similarity.</p>',tag(d.trials.length?d.trials.length+' trials':clips.length+' takes','good'));
 }
 const measured=d.clips.filter(c=>c.band_delta_db);
 if(measured.length)out+=panel('Where the takes differ',table(['Take','Body','Mids','Presence','Top','Lag','Notes','Attack error'],measured.map(c=>[esc(c.name),...['body','mids','presence','top'].map(k=>fmt(c.band_delta_db[k],' dB')),fmt(c.paired?.lag_ms,' ms'),fmt(c.paired?.events),fmt(c.paired?.attack_mae_db,' dB')]))+'<p class="sub">Positive values mean more energy than the reference across the full passage. Lag and median absolute attack error appear only for similar performances. Alignment uses up to 45 seconds.</p>');
 out+=benchResults(d);
 if(G)out+=panel(G.guitar+' · '+G.pickup,table(['Picking group','Notes','Body','Attack','Pick edge'],G.groups.map(a=>[a.name,a.n,fmt(a.body_db,' dBFS'),fmt(a.attack_db,' dB'),fmt(a.edge_db,' dB')]))+'<p>Volume '+G.volume+' · Tone '+G.tone+' · Suggested trim '+fmt(G.suggested_trim_db,' dB')+'</p><p>'+esc(G.note)+'</p>');
 if(d.excluded.length)out+=panel('Excluded takes',table(['Take or model','Reason'],d.excluded.map(v=>[esc(v.name),esc(v.reason)])));
 if(d.clips.some(c=>c.metrics))out+=panel('Take measurements',table(['Source','Picks','Attack','Crest','Warmth','Bite'],d.clips.filter(c=>c.metrics).map(c=>[esc(c.name),c.metrics.picks,...['attack_db','crest_db','warmth_db','bite_db'].map(k=>fmt(c.metrics[k],' dB'))])));
 if(m){
  out+=cards([['Picked notes',m.picks],['Pick attack',fmt(m.attack_db,' dB')],['Tail / body',fmt(m.tail_db,' dB')],['Active range',fmt(m.spread_db,' dB')],['Peak',fmt(m.peak_db,' dBFS')]]);
  out+=panel(d.reference?'Reference spectrum':'Guitar spectrum','<canvas id="spectrum" class="chart"></canvas><p class="sub">Third-octave bands in Hz, relative to the midrange in dB. Attack is measured over the first 26 ms against the note body.</p>',tag(fmt(x.lufs,' LUFS')));
  if(x.pitch.length)out+=panel('Pitch movement','<canvas id="pitch"></canvas><p class="sub">Estimated pitch in Hz · '+Math.round(100*m.pitched_fraction)+'% of the passage tracked. Polyphonic notes can produce octave errors.</p>'+
   '<details class="sep"><summary>Note and bend estimates</summary>'+table(['Time','Note','Length','Movement','Vibrato'],x.notes.map(n=>[fmt(n.second,' s'),esc(n.note),fmt(n.length,' s'),fmt(n.movement_st,' st')+(n.bend_or_slide?' · bend / slide?':''),fmt(n.vibrato_hz,' Hz')]))+'</details>');
 }
 if(e)out+=panel('Space and repeats',cards([['Possible delay',fmt(e.delay?.ms,' ms')],['Feedback hint',fmt(e.delay?.feedback_hint_pct,'%')],['Decay estimate',fmt(e.decay60_s,' s')],['Modulation',fmt(e.modulation_hz,' Hz')],['Side / mid',fmt(e.side_mid_db,' dB')]])+'<p>'+esc(e.note)+' A dash indicates no reliable reading.</p>',e.delay?.confidence?tag(e.delay.confidence+' echo · '+e.delay.agreeing_windows+'/'+e.delay.windows+' windows'):'');
 if(d.trials.length)out+=panel('Trial log','<details><summary>Inspect '+d.trials.length+' configurations</summary>'+table(['Take','Stage','Gain','Fit','Settings'],d.trials.map(t=>[esc(t.name),esc(t.phase||'Filter'),fmt(t.params?.gain),fmt(t.fit?.error),esc(JSON.stringify(t.params||{strength:t.strength}))]))+'</details>');
 const verified=d.clips.filter(c=>c.verified&&c.params);
 for(const c of verified){
   const f=c.fx||{},p=c.params;
   const amp=[['Gain',p.gain],['Bass',p.bass],['Mid',p.mid],['Treble',p.treble],['Presence',p.presence]];
   const chain=['Input '+fmt(p.trim,' dB'),p.comp?'Compressor on':'Compressor off',c.ir?'Embedded IR · '+esc(c.ir):c.missing_ir?'Embedded IR · WAV unavailable':'TONEX cabinet'];
   if(f.chorus)chain.push('Chorus '+fmt(f.chorus)+' at '+fmt(f.rate,' Hz'));
   if(f.delay)chain.push('Delay '+fmt(f.ms,' ms')+' · '+fmt(f.feedback,'% feedback')+' · '+fmt(f.delay,'% mix'));
   if(f.room)chain.push('Reverb '+fmt(f.decay,' s')+' · '+fmt(f.room,'% mix'));
   chain.push('Output '+fmt(p.output,' dB'));
   out+=panel(c.name+' · Rig settings',cards(amp.map(([k,v])=>[k,fmt(v)]))+'<p>'+chain.join('  →  ')+'</p>',tag('Recall checked','good'));
 }
 const exports=d.clips.map(c=>'<div class="export"><b>'+esc(c.name)+'</b>'+linkFile(c.file,'Raw WAV')+linkFile(c.audition,'Matched WAV')+(c.ir?linkFile(c.ir,c.ir_b?'IR A · WAV':'IR · WAV'):'')+(c.ir_b?linkFile(c.ir_b,'IR B · WAV'):'')+(c.preset?linkFile(c.preset,'Preset')+(c.digest&&!home.status.audio_only?'<button class="tiny" data-install="'+esc(c.file)+'">Install copy</button>':''):'')+'</div>').join('');
 out+=panel('Files on this device',exports+'<p class="sep">'+esc(d.ir_usage||'')+'</p><p class="sub">Use the level-matched WAVs for listening. Raw files preserve the original levels and can exceed 0 dBFS.</p>',linkFile('result.json','Report · JSON · Analysis v'+(d.analysis_version||1)));
 return out+row('<span class="sub">'+esc(Object.entries(d.time).map(([k,v])=>k.replaceAll('_',' ').replace(/ s$/,'')+' '+v.toFixed(2)+' s').join('   /   '))+'</span><span class="sub">'+esc(d.id)+'</span>');
}
async function result(id){
 const v=++viewId;stop();
 const r=await api('result',{id});if(v!=viewId)return;
 data=r;task=r.task;document.body.classList.add('results');nav();
 heading(tools[task][0]+'   /   Session',r.title,new Date(r.created*1000).toLocaleString()+'   ·   '+(r.mode=='audio'?'Local audio':r.mode.toUpperCase())+'   ·   48 kHz',
 '<div class="controls"><button id="recent">Sessions</button><button class="primary" data-nav="'+task+'">New session</button></div>');
 content.innerHTML=(r.clips.length?player():'')+'<div id="insights">'+insights(r)+'</div>';
 $('#recent').onclick=allSessions;
 if(r.clips.length){bindPlayer();bindDeck();bindNotes()}else plots();
 $$('[data-install]').forEach(b=>b.onclick=async()=>{
  if(!confirm('Copy this verified preset under a new name into your AmpliTube 5 preset folder? Existing presets will never be replaced. Close IK standalones first.'))return;
  const j=await api('install',{id,file:b.dataset.install,confirm:true});toast('Saved '+j.installed);
 });
}
(async()=>{
 home=await api('home');
 if(home.history.length){
  try{await result(home.history[0].id)}
  catch(e){openTask('match');toast('Could not restore the last session. Choose another from All sessions.')}
 }else openTask('match');
 if(home.active)await follow(home.active);
})();

let ctx,gain,source,playing=false,position=0,began=0,raf,loop=true,active=0,blind=false,order=[],buffers=new Map(),sequence=0;
function fileUrl(name){return '/file/'+token+'/'+data.id+'/'+encodeURIComponent(name)}
const linkFile=(file,label)=>'<a download="'+esc(file)+'" href="'+fileUrl(file)+'">'+esc(label)+'</a>';
function stop(reset=true){
 sequence++;cancelAnimationFrame(raf);
 if(playing&&ctx&&!reset)position=pos();
 if(reset)position=0;
 playing=false;
 if(source){source.onended=null;try{source.stop()}catch{}source.disconnect();source=null}
 if($('#play')){$('#play').classList.remove('on');$('#play').setAttribute('aria-label','Play')}
}
function pos(){
 const dur=data.clips[active].duration,t=playing?ctx.currentTime-began:position;
 const [lo,hi]=cueBounds();return loop&&t>=hi?lo+(t-lo)%(hi-lo):Math.min(dur,t);
}
function surface(canvas){
 const d=window.devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;
 if(canvas.width!==Math.floor(w*d)||canvas.height!==Math.floor(h*d)){canvas.width=w*d;canvas.height=h*d}
 const c=canvas.getContext('2d');c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h);return {c,w,h};
}
function wave(){
 if($('#wave')&&data?.clips.length)drawDeck();
}
async function play(){
 const nonce=++sequence,ix=active;
 if(!ctx){ctx=new AudioContext();gain=ctx.createGain();wireMonitor(ctx,gain)}
 await ctx.resume();if(nonce!==sequence)return;gain.gain.value=+$('#volumePlay').value;
 if(!buffers.has(ix)){
  const url=fileUrl(data.clips[ix].audition);
  const buffer=await ctx.decodeAudioData(await (await fetch(url)).arrayBuffer());
  if(nonce!=sequence)return;
  if(buffers.size>=6)buffers.delete(buffers.keys().next().value);
  buffers.set(ix,buffer);
 }
 if(nonce!=sequence)return;
 const buf=buffers.get(ix);
 if(position>=buf.duration)position=0;
 source=ctx.createBufferSource();source.buffer=buf;source.loop=loop;
 const [lo,hi]=cueBounds();source.loopStart=lo;source.loopEnd=hi;if(loop&&(position<lo||position>=hi))position=lo;
 source.connect(gain);source.onended=()=>{stop();wave()};
 began=ctx.currentTime-position;source.start(0,position);playing=true;
 $('#play').classList.add('on');$('#play').setAttribute('aria-label','Pause');wave();
}
function switchClip(i){
 const resume=playing;stop(false);active=i;
 if(position>data.clips[i].duration)position=0;
 refreshPlayer();if(resume)play();
}
function shuffle(){
 order=data.clips.map((c,i)=>['take','baseline'].includes(c.role)?i:-1).filter(i=>i>=0);
 for(let n=order.length;n>1;n--){let j=Math.floor(Math.random()*n);[order[j],order[n-1]]=[order[n-1],order[j]]}
}
function takeLetter(index){
 let label='';
 for(let i=index+1;i>0;i=Math.floor((i-1)/26))label=String.fromCharCode(65+(i-1)%26)+label;
 return label;
}
function refreshPlayer(){
 let visible=blind?[...data.clips.map((c,i)=>c.role=='reference'?i:-1).filter(i=>i>=0),...order]:data.clips.map((_,i)=>i);
 if(!visible.includes(active))active=visible[0];
 $('#tabs').innerHTML=visible.map(i=>'<button class="'+(active==i?'active':'')+'" data-clip="'+i+'">'+esc(blind&&order.includes(i)?'Take '+takeLetter(order.indexOf(i)):data.clips[i].name)+'</button>').join('');
 $$('[data-clip]').forEach(b=>{b.title=b.textContent;b.setAttribute('aria-pressed',String(+b.dataset.clip===active));b.onclick=()=>switchClip(+b.dataset.clip)});
 $('#blind').textContent=blind?'Reveal takes':'Blind test';
 $('#blind').hidden=order.length<2;$('#choose').hidden=!order.includes(active);
 $('#choose').textContent=!blind&&data.favorite?.file==data.clips[active].file?'★ Your pick':'☆ Pick this take';
 $('#insights').hidden=blind;
 $('#audition').textContent=fmt(data.clips[active].audition_lufs,' LUFS')+'  •  MATCHED';
 updateDeck();wave();if(!blind)plots();
}
function player(){return deckHTML()}
function bindPlayer(){
 buffers.clear();shuffle();blind=task=='compare'&&order.length>=2;active=blind?order[0]:0;loop=true;
 $('#play').onclick=()=>{if(playing){stop(false);wave()}else play()};
 $('#loop').onclick=()=>{position=pos();if(playing)began=ctx.currentTime-position;loop=!loop;if(source)source.loop=loop;$('#loop').classList.toggle('on',loop)};

 $('#blind').onclick=()=>{stop();blind=!blind;if(blind){shuffle();active=order[0]}refreshPlayer()};
 $('#choose').onclick=async()=>{const session=data,clip=session.clips[active];session.favorite=await api('prefer',{id:session.id,file:clip.file});if(data!==session)return;blind=false;refreshPlayer();toast('Saved your pick · '+clip.name)};
 refreshPlayer();
}
document.addEventListener('keydown',e=>{
 if(!$('#play')||$('#dialog').open||e.altKey||e.ctrlKey||e.metaKey||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;
 if(e.code=='Space'){e.preventDefault();$('#play').click()}
 if(/^[1-9]$/.test(e.key))$$('[data-clip]')[+e.key-1]?.click();
});
function plot(id,points,labels,lo,hi,scatter=false){
 const el=$(id);if(!el||!el.clientWidth)return;const {c,w,h}=surface(el);
 c.font='11px Consolas, monospace';c.strokeStyle='#363c3f';c.lineWidth=1;
 const X=x=>36+(w-62)*x,Y=v=>10+(h-34)*(1-(Math.min(hi,Math.max(lo,v))-lo)/(hi-lo));
 for(let j=0;j<=4;j++){let v=lo+(hi-lo)*j/4;c.fillStyle='#a5adb0';c.fillText(v.toFixed(0),0,Y(v)+4);c.beginPath();c.moveTo(33,Y(v));c.lineTo(w-15,Y(v));c.stroke()}
 labels.forEach(([x,l])=>c.fillText(l,X(x)-7,h-3));
 c.strokeStyle=c.fillStyle='#ffcd79';c.lineWidth=2;c.beginPath();
 points.forEach(([x,y],j)=>{if(scatter)c.fillRect(X(x)-1,Y(y)-1,2.4,2.4);else if(!j)c.moveTo(X(x),Y(y));else c.lineTo(X(x),Y(y))});c.stroke();
}
function plots(){
 const d=data?.reference||data?.di;if(!d)return;
 plot('#spectrum',d.spectrum.map((v,i)=>[i/(d.spectrum.length-1),v]),[[0,'80'],[5/21,'250'],[11/21,'1k'],[17/21,'4k'],[1,'10k']],-40,20);
 const dur=d.metrics.seconds;
 if(d.pitch.length)plot('#pitch',d.pitch.map(p=>[p[0]/dur,p[1]]),[0,.25,.5,.75,1].map(t=>[t,(dur*t).toFixed(1)+'s']),0,Math.ceil(Math.max(...d.pitch.map(p=>p[1]))/200)*200,true);
}
window.addEventListener('resize',()=>{if(data){wave();plots()}});

function openTask(key,keep=false){
 if(key==='reamp'&&home.status.audio_only)return toast("Reamp is disabled in this audio-only instance. Use processed files in Match.");
 const spans=keep?getSpans():[];
 const settings=keep?Array.from($$('#content input[id],#content select'))
  .filter(el=>el.id&&el.type!=='file'&&el.id!=='allow_plugin'&&el.id!=='mode')
  .map(el=>[el.id,el.type==='checkbox'?'checked':'value',el.type==='checkbox'?el.checked:el.value]):[];
 stop();viewId++;task=key;data=null;document.body.classList.remove('results');
 if(!keep){files={};if(task=='scan')choice.clear();mode=task=='reamp'?(home.status.templates?'at5':'tonex'):'audio';offset=0}
 nav();
 const [title,sub]=tools[key];
 heading('Workbench  /  '+String(Object.keys(tools).indexOf(task)+1).padStart(2,'0'),title,sub,'<div class="controls"><button id="guide">Quick start</button>'+(key==='scan'||key==='match'?'<button id="browseSounds">Measured sounds</button>':'')+'<button id="recent">All sessions</button></div>');
 const withRig=!home.status.audio_only&&['match','scan','reamp'].includes(key);
 const ref=['match','analyze','effects','ir','compare','pitch'].includes(key);
 const wantDI=mode!='audio'||key=='profile';
 const take=mode=='audio'&&['match','compare','ir','scan','pitch','mono'].includes(key);
 const link=mode=='at5', st=mode=='tonex'||mode=='amplitube';
 const modes={...(key!='reamp'?{audio:'Audio files · no plugin access'}:{}),tonex:'TONEX · VST3 presets',amplitube:'AmpliTube · VST3 presets',at5:'AmpliTube + TONEX · experimental'};
 let head=input('title','Session title','','text','placeholder="'+title+'" maxlength="70"')+(withRig?select('mode','Processing',modes,mode):'');
 let sources=(ref?drop('reference',['compare','pitch'].includes(key)?'Reference · optional':'Reference recording'):'')+(wantDI?drop('di','Dry guitar · DI'):'')+(take?drop('wet',{compare:'Two or more recordings',pitch:'Recordings to shift',mono:'Stereo recordings'}[task]||'Processed guitar takes',true):'')+(st?drop('presets','Trusted VST3 presets',true):'');
 const picks=select('pickup','Pickup',{Neck:'Neck',Bridge:'Bridge',Middle:'Middle'});
 const channels={mix:'Original',left:'Left only',right:'Right only'};
 const saves=Object.fromEntries([['','Choose recorded DI…'],...home.history.filter(d=>d.profile).map(d=>[d.id,d.title+' · '+d.profile.pickup])]);
 let sourceOptions=(ref?select('channel','Reference channel',{...channels,center:'Mid · L + R',side:'Side · L − R',...(home.status.demucs?{guitar:'Separate guitar · Demucs'}:{})}):'')+
  (wantDI?select('di_channel','DI channel',{...channels,mix:'Auto · preserve single input'}):'')+
  (wantDI&&task!='profile'?select('saved','Reuse a profile',saves):'');
 let timing=(ref?input('start','Reference start · s',0):'')+(wantDI?input('di_start','DI start · s',0):'')+(take?input('wet_start','Take start · s',0):'')+input('seconds','Length · s',20)+input('low','Pitch floor · Hz',69);
 let extra='';
 if(task=='profile')extra=grid(input('guitar','Guitar name','','text','placeholder="Your guitar"')+picks+input('volume','Volume · 0–10',10)+input('tone','Tone · 0–10',10))+'<p>Play the same few notes softly, normally and hard, then hold a bend. Record a separate clean DI for each pickup or guitar setting.</p>';
 if(task=='match')extra+=grid(select('focus','Optimize for',{balanced:'Balanced',punch:'Pick attack',sustain:'Sustain'})+input('attack_bias','Extra attack target · dB',0));
 if(mode!='audio')extra+=grid(input('trim','Input trim · dB',0)+(link?input('gain','Starting gain · 0–10','','number','placeholder="Saved amp gain or TONEX default"')+picks:''));
 if(['ir','match'].includes(task))extra+=grid(input('strength','Filter strength · 0–1.25',.85)+input('tilt','Tilt · dB/octave',0)+(link?input('budget','Control trials · 0–120',12):''))+
  (link?check('custom_ir','Test a replacement cabinet with the TONEX cab off',true):check('amp_only','Amp-only input with no cabinet. Design a cabinet IR instead of a post-EQ filter.'));
 if(link&&task=='match')extra+='<details><summary>Chorus, delay and room</summary><div class="stack">'+check('ambience','Apply ambience to final presets')+'<p>Leave controls blank to use measured clues and conservative defaults.</p>'+grid(input('ms','Delay · ms')+input('delay','Delay mix · %')+input('feedback','Feedback · %')+input('room','Reverb mix · %')+input('decay','Decay · s')+input('chorus','Chorus level'))+'</div></details>';
 let plugin=mode!='audio'?'<div class="notice">'+(link?'Windows AmpliTube 5.10.8 and your own compatible templates are required. ':'Use trusted .vstpreset files exported by your DAW. ')+'Close standalone IK apps first. The plugin may update its own library on load. A cold start can take several minutes.</div>'+check('allow_plugin','Enable offline plugin loading for this job only'):'';
 content.innerHTML=panel('Source material','<div class="stack">'+grid(head)+'<div class="files">'+sources+'</div>'+grid(sourceOptions)+grid(timing)+'</div>',tag('48 kHz'))+
  (!home.status.audio_only&&(link||task=='scan')?library():'')+(extra?panel('Controls','<div class="stack">'+extra+'</div>'):'')+
  benchControls(key,ref,link)+'<div class="stack">'+plugin+'<div class="actions"><span class="sub">Files and renders stay on this computer.</span><button class="primary" id="run">'+({match:'Find a match',analyze:'Analyze passage',profile:'Save profile',scan:link?'Scan selected models':'Index takes',reamp:'Render batch',ir:'Design IR',effects:'Estimate effects',pitch:'Shift tuning',mono:'Check mono',compare:'Start blind session'}[key])+' →</button></div></div>';
 if($('#mode'))$('#mode').onchange=e=>{
  const before=mode;
  if([...loading.values()].some(p=>p.current())){e.target.value=before;return toast("Wait for files to finish loading before switching mode.")}
  try{getSpans();mode=e.target.value;openTask(task,true)}catch(err){mode=before;e.target.value=before;toast(err.message)}
 };
 $('#run').onclick=run;$('#recent').onclick=allSessions;
 for(const [id,key,value] of settings){const el=$('#'+id);if(el)el[key]=value}
 bindDrops();bindLib();fitControls();bindBench();if($('#segments'))spans.forEach(spanRow);
}
async function run(){
 if(busy)return toast("A batch is already running.");
 if([...loading.values()].some(p=>p.current()))return toast('Wait for the selected files to finish loading.');
 let r={task,mode},consent=null;
 for(const el of $$('#content input[id],#content select')){
  if(el.id==='allow_plugin')consent=el;
  if(!el.id||el.dataset?.local!==undefined||['cat','q','saved','mode'].includes(el.id))continue;
  if(el.type=='file'){
   const f=files[el.id];
   if(!f?.length&&el.id==='di'&&$('#saved')?.value)return toast("Select the saved DI again.");
   if(!f?.length&&((['compare','pitch'].includes(task)&&el.id=='reference')||(task==='scan'&&mode==='audio'&&el.id==='di')||['impulses','base_preset','cabinet_ir'].includes(el.id)))continue;
   if(!f?.length)return toast('Choose '+el.closest('label').querySelector('b').textContent.toLowerCase()+'.');
   r[el.id]=el.multiple?f:f[0];
  }else if(el.dataset?.choice!==undefined){if(el.value)r[el.id]=el.value==='yes'}
  else if(el.type=='checkbox')r[el.id]=el.checked;
  else if(el.value!=='')r[el.id]=el.type=='number'?Number(el.value):el.value;
 }
 try{if(typeof chainRequest==='function')chainRequest(r)}catch(e){return toast(e.message)}
 if(typeof getSpans==='function'){const parts=getSpans();if(parts.length)r.passages=parts}
 if((mode=='at5'&&!r.base_preset)||(task=='scan'&&mode=='audio'))r.models=[...choice];
 if(task=='scan'&&mode=='audio'&&choice.size){
  if(choice.size!==r.wet.length)return toast('Select one model per recording in the same order, or clear the selection to index by audio.');
  const pairs=r.wet.map((f,i)=>f.name+' → '+(modelNames.get(r.models[i])||r.models[i]));
  if(!confirm('Save these associations in the local sound index?\n\n'+pairs.join('\n')))return;
 }
 if(mode=='at5'&&!choice.size&&!r.amps&&!r.base_preset)return toast('Select at least one amp model.');
 const btn=$('#run'),origin=viewId;btn.disabled=true;
 if(consent)consent.checked=false;
 try{const j=await api('submit',r);await follow(j.id,origin)}finally{btn.disabled=false}
}
async function follow(id,origin=viewId){
 busy=id;$('#busy').hidden=false;$('#cancel').disabled=false;
 try{
 for(;;){
  const d=await api('state',{id});$('#message').textContent=d.message;$('#progress').value=d.progress;
  if(d.status=='done'){home=await api('home');if(viewId===origin)await result(id);else toast('Render complete. Open Sessions to review it.');break}
  if(d.status=='failed'){toast(d.message+' · '+id);if(viewId===origin&&$('#resume')&&$('#search')?.checked&&d.resumable)$('#resume').value=id;break}
  await new Promise(resolve=>setTimeout(resolve,700));
 }
 }finally{$('#busy').hidden=true;busy=null}
}
$('#cancel').onclick=async()=>{if(busy){await api('cancel',{id:busy});$('#cancel').disabled=true;toast('Stopping at the next safe step. A running plugin call will finish first.')}};
$('#sys').onclick=()=>{modal('<h2>Engine status</h2>'+table(['Component','Local state'],Object.entries(home.status).map(([k,v])=>[esc(k),esc(v)]))+'<div id="warm"></div><p>Sessions, uploaded audio and fingerprints are stored in the local data folder. Clear unused sessions and audio manually with ToneLab closed.</p>');if(typeof warmHost==='function')warmHost()};
$('#quit').onclick=async()=>{await api('shutdown');stop();document.body.innerHTML='<main><h1>ToneLab closed</h1><p>You can close this tab.</p></main>'};
document.addEventListener('click',e=>{
 let item=e.target.closest('button');
 if(item?.dataset.nav)openTask(item.dataset.nav);
 if(item?.dataset.open){$('#dialog').close();result(item.dataset.open)}
});
window.addEventListener('unhandledrejection',e=>{toast(e.reason.message||String(e.reason));console.error(e.reason)});
function heading(k,t,sub,btn=''){$('#kicker').textContent=k;$('#page').textContent=t;$('#subtitle').textContent=sub;$('#actions').innerHTML=btn}
function nav(){
 $('#tools').innerHTML=['analyze','profile','scan','reamp','match','ir','effects','pitch','mono','compare'].map(k=>'<button data-nav="'+k+'" aria-label="'+esc(tools[k][0])+'" title="'+esc(tools[k][0])+'" class="'+(task==k?'active':'')+'"><i></i><span>'+({analyze:'Reference',profile:'Guitar',scan:'Models',reamp:'Reamp',match:'Match',ir:'Cabinet IR',effects:'Effects',pitch:'Tuning',mono:'Mono',compare:'Listen'}[k])+'</span></button>').join('');
 $('#history').innerHTML=home.history.slice(0,6).map(d=>'<button data-open="'+d.id+'" title="'+esc(d.title)+'">'+esc(d.title)+'</button>').join('')||'<p class="sub">Your sessions stay on this device.</p>';
}
function allSessions(){
 modal('<h2>Session history</h2>'+table(['Title','Tool','Version','Saved'],home.history.map(d=>['<button data-open="'+d.id+'">'+esc(d.title)+'</button>',esc(tools[d.task]?.[0]),esc(d.version),new Date(d.created*1000).toLocaleDateString()])));
}
function drop(key,label,multi=false){
 return '<div><label class="drop" tabindex="0" data-drop="'+key+'">'+icon('M4 14v5h16v-5M12 16V4M7 9l5-5 5 5')+'<b>'+label+'</b><span>Drop or choose '+(key==='base_preset'?'.at5p preset':key==='presets'?'.vstpreset files':key==='impulses'?'impulse responses':multi?'one or more takes':'a local audio file')+'</span><input type="file" id="'+key+'" hidden '+(multi?'multiple':'')+' accept="'+(key==='base_preset'?'.at5p':key=='presets'?'.vstpreset':'audio/*,.wav,.flac,.mp3,.ogg,.m4a,.mp4,.webm')+'"></label></div>';
}
const generations=new Map();
const loading=new Map();
function startSelection(k){
 const gen=(generations.get(k)||0)+1,view=viewId,batch=files;
 generations.set(k,gen);delete files[k];
 const current=()=>generations.get(k)===gen&&viewId===view&&files===batch;
 loading.set(k,{current});return current;
}
async function setFiles(k,list){
 const el=$('[data-drop="'+k+'"]');if(!el||!list.length)return;
 const items=[],current=startSelection(k);el.classList.remove('full');el.querySelector('span').textContent='Reading locally…';
 if(k==='di'&&$('#saved'))$('#saved').value='';
 try{
 if(list.length>32)throw Error("Choose up to 32 files per batch.");
 for(const f of list){
  const ext=f.name.slice(f.name.lastIndexOf('.'));
  const d=await api('upload?ext='+encodeURIComponent(ext),f,true);
  if(!current())return;
  items.push({key:d.key,name:f.name.slice(0,-ext.length)});
 }
 if(!current()||!el.isConnected)return;
 files[k]=items;updateDrop(k);
 if(k=='di'&&$('#saved'))$('#saved').value='';
 }catch(e){if(!current())return;el.querySelector('span').textContent='Try a different file';throw e}
 finally{if(loading.get(k)?.current===current)loading.delete(k)}
}
function updateDrop(k){
 const el=$('[data-drop="'+k+'"]');if(!el||!files[k]?.length)return;
 el.classList.add('full');el.querySelector('span').textContent=files[k].map(a=>a.name).join(' · ');
}
function bindDrops(){
 $$('[data-drop]').forEach(el=>{
  const k=el.dataset.drop,field=$('#'+k);updateDrop(k);
  if(['impulses','base_preset','cabinet_ir'].includes(k)||(k==='reference'&&task==='compare')||(k==='di'&&mode==='audio'&&task==='scan')){
   const clear=document.createElement('button');clear.className='tiny clearfile';clear.textContent='Clear selection';el.after(clear);
   clear.onclick=()=>{startSelection(k);loading.delete(k);el.classList.remove('full');el.querySelector('span').textContent='Drop or choose a local file';if(k==='di'&&$('#saved'))$('#saved').value=''};
  }
  field.onchange=()=>{const list=[...field.files];field.value='';return setFiles(k,list)};
  el.onkeydown=e=>{if(e.key=='Enter')field.click()};
  el.ondragover=e=>{e.preventDefault();el.classList.add('overfile')};
  el.ondragleave=()=>el.classList.remove('overfile');
  el.ondrop=e=>{e.preventDefault();el.classList.remove('overfile');setFiles(k,[...e.dataTransfer.files].slice(0,field.multiple?undefined:1))};
 });
 if($('#saved'))$('#saved').onchange=async e=>{
  const field=e.target,id=field.value,current=startSelection('di'),box=$('[data-drop="di"]');
  box.classList.remove('full');box.querySelector('span').textContent=id?'Loading recorded DI…':'Drop or choose a local audio file';
  if(!id){loading.delete('di');return}
  let d;
  try{d=await api('result',{id})}catch(err){
   if(!current())return;
   field.value='';box.querySelector('span').textContent='Choose a different DI';throw err
  }finally{if(loading.get('di')?.current===current)loading.delete('di')}
  if(!current()||field.value!==id||!field.isConnected)return;
  const clip=d.clips.find(c=>c.role=='di');
  if(!clip||!d.profile)throw Error('No dry guitar in this session.');
  files.di=[{key:'session/'+d.id+'/'+clip.file,name:d.title}];updateDrop('di');
  if($('#pickup'))$('#pickup').value=d.profile.pickup;
  if($('#di_start'))$('#di_start').value=0;
  if($('#di_channel'))$('#di_channel').value='mix';
  toast('Original DI selected. Suggested input trim '+fmt(d.profile.suggested_trim_db,' dB')+'. Trim remains manual.');
 };
}
const modelNames=new Map();
function library(){
 return panel("TONEX catalog",'<div class="stack">'+grid(input('q','Filter models or use amp:Marshall','','search','placeholder="Amp, cabinet or model"')+select('cat','Character',{'':'All characters',CLEAN:'Clean',DRIVE:'Drive','HI-GAIN':'High gain',FUZZY:'Fuzzy'}))+
    '<div id="rows" class="muted">Reading catalog…</div>'+row('<div id="count"></div><div class="controls"><button id="prev" class="tiny">Previous</button><button id="next" class="tiny">Next</button><button id="clear" class="tiny">Clear selection</button></div>')+'</div>','<button id="index" class="tiny">Sound index</button>');
}
async function updateLib(){
 const id=++request;if(!$('#q'))return;
 let d;
 try{d=await api('catalog',{q:$('#q').value,category:$('#cat').value,offset})}catch(e){if($('#rows'))$('#rows').textContent=e.message;return}
 if(id!=request||!$('#rows'))return;
 for(const m of d.items)modelNames.set(m.id,m.name);
 $('#rows').innerHTML=table(['','Tone Model','Amplifier','Cab','Test'],d.items.map(m=>[
 '<input aria-label="Select '+esc(m.name)+'" type="checkbox" data-model="'+esc(m.id)+'" '+(choice.has(m.id)?'checked':'')+'>',
 '<b>'+esc(m.name)+'</b>',esc(m.amp),esc(m.cab||'Amp only'),tag(m.print?.status||'untested',m.print?.status=='rendered'?'good':'')]));
 const info=()=>$('#count').textContent=d.count+' amps · '+choice.size+' selected';
 info();$$('[data-model]').forEach(box=>box.onchange=()=>{box.checked?choice.add(box.dataset.model):choice.delete(box.dataset.model);info()});
 $('#prev').disabled=offset==0;$('#next').disabled=offset+80>=d.count;
}
function bindLib(){
 if(!$('#q'))return;
 let t;$('#q').oninput=$('#cat').onchange=()=>{offset=0;clearTimeout(t);t=setTimeout(updateLib,220)};
 $('#prev').onclick=()=>{offset=Math.max(0,offset-80);updateLib()};
 $('#next').onclick=()=>{offset+=80;updateLib()};
 $('#clear').onclick=()=>{choice.clear();updateLib()};
 $('#index').onclick=async()=>{const d=await api('index');modal('<h2>Sound index</h2><p>Latest result for each recorded model or export. Compare readings made with the same DI and gain.</p>'+table(['Model','State','Attack','Warmth','Bite'],Object.values(d).map(m=>{const x=m.features.metrics||{};return [esc(m.features.name),esc(m.status),fmt(x.attack_db),fmt(x.warmth_db),fmt(x.bite_db)]})))};
 updateLib();
}
