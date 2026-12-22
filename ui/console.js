"use strict";
// Device controls. The monitor never touches an OS mixer or a recorded file.
let meterNodes=[],meterValues=[0,0],meterSurfaces=[],meterAnimation=0;
function knob(holder,field,start,end,step,base,monitor=false){
 const cap=document.createElement('div');cap.className='rotary';
 cap.innerHTML='<i class="rim"></i><div class="dial"><i></i></div>';
 holder.appendChild(cap);
 const set=(val,fire=true)=>{
  const v=Math.max(start,Math.min(end,Number(val)));
  if(fire)field.value=(Math.round(v/step)*step).toFixed(step>=1?0:step>=.1?1:2);
  const a=-139+(Number(field.value)-start)/(end-start)*278;
  cap.querySelector('.dial').style.transform='rotate('+a+'deg)';
  cap.title=monitor?'Monitor · '+Math.round(field.value*100)+'%':field.value;
  if(fire)field.dispatchEvent(new Event('input',{bubbles:true}));
 };
 let y,x,v;
 cap.onpointerdown=e=>{cap.setPointerCapture(e.pointerId);x=e.clientX;y=e.clientY;v=+field.value;e.preventDefault();field.focus({preventScroll:true})};
 cap.onpointermove=e=>{if(cap.hasPointerCapture(e.pointerId))set(v+((y-e.clientY)+(e.clientX-x)*.55)*(end-start)/(e.shiftKey?900:140))};
 cap.ondblclick=()=>set(base);
 cap.onwheel=e=>{if(document.activeElement!==field)return;e.preventDefault();set(+field.value-Math.sign(e.deltaY)*step)};
 field.addEventListener('input',()=>{set(+field.value,false);if(monitor&&gain)gain.gain.setTargetAtTime(+field.value,ctx.currentTime,.018)});
 field.addEventListener('focus',()=>cap.classList.add('focus'));field.addEventListener('blur',()=>cap.classList.remove('focus'));
 set(field.value,false);
}

function cueBounds(){
 const duration=data.clips[active].duration;
 const hi=cueB>cueA?Math.min(cueB,duration):duration;
 return cueA+.05<hi?[cueA,hi]:[0,duration];
}
function clockTime(t){
 const z=n=>String(n).padStart(2,'0');return z(Math.floor(t/60))+':'+z(Math.floor(t%60))+'.'+z(Math.floor((t%1)*100));
}
function updateDeck(){
 if(!$('#scale'))return;
 const dur=data.clips[active].duration;
 const disabled=blind||!data.clips[active].spectrum;
 if(disabled){scopeMode='wave';$('#scopeWave').classList.add('on');$('#scopeEQ').classList.remove('on')}
 $('#scale').innerHTML=(scopeMode==='wave'?Array.from({length:9},(_,i)=>(dur*i/8).toFixed(1)+'s'):['80','160','315','630','1.25k','2.5k','5k','10k']).map(t=>'<span>'+t+'</span>').join('');
 $('#scopeLabel').textContent=scopeMode=='wave'?(cueB?'Loop  '+clockTime(cueA)+' – '+clockTime(cueB):blind?'BLIND   /   SHARED GUIDE':'WAVEFORM   /   DRAG TO LOOP'):'FREQUENCY RESPONSE   /   Hz';
 $('#scopeEQ').disabled=disabled;
}
function drawDeck(){
 const el=$('#wave'),clip=data.clips[active],{c,w,h}=surface(el),t=pos();
 if(!w||!h)return;
 const dur=clip.duration,ratio=t/dur;
 c.strokeStyle='#cbe5b922';c.lineWidth=.8;
 for(let i=0;i<33;i++){c.beginPath();c.moveTo(i*w/32,0);c.lineTo(i*w/32,h);c.stroke()}
 for(let i=0;i<7;i++){c.beginPath();c.moveTo(0,h*i/6);c.lineTo(w,h*i/6);c.stroke()}
 if(scopeMode=='wave'){
  if(cueB){c.fillStyle='#ffcb6e22';c.fillRect(cueA/dur*w,0,(cueB-cueA)/dur*w,h);c.fillStyle='#ffba61';for(let v of [cueA,cueB])c.fillRect(v/dur*w,0,1.5,h)}
  // Keep a common timing guide across anonymous takes so the waveform cannot reveal the rig.
  const guide=blind?data.clips.find(x=>x.role==='reference')||data.clips[order[0]]:clip;
  const peaks=guide.wave;
  c.lineWidth=1;c.fillStyle='#ffdda5';c.fillRect(0,h/2,w,.7);
  const buffer=blind?null:buffers.get(active);
  let pks=blind?null:clip.detail;
  if(!pks&&buffer){
   const b=buffer.getChannelData(0),r=buffer.getChannelData(buffer.numberOfChannels-1),n=1700,step=Math.floor(b.length/n);
   let pk=0;const top=new Float32Array(n),bot=new Float32Array(n);
   for(let j=0;j<n;j++){for(let i=j*step;i<(j+1)*step;i++){top[j]=Math.max(top[j],b[i],r[i]);bot[j]=Math.min(bot[j],b[i],r[i])}pk=Math.max(pk,top[j],-bot[j])}
   pks=clip.detail={top,bot,pk:Math.max(pk,.001),n};
  }
  const N=pks?pks.n:peaks.length;
  const g=c.createLinearGradient(0,0,0,h);
  [[0,'#e7973f'],[.47,'#ffe2a1'],[.5,'#fff2c2'],[.75,'#edb75d'],[1,'#b06926']].forEach(([i,k])=>g.addColorStop(i,k));
  c.fillStyle=g;
  for(let i=0;i<N;i++){
   const up=(pks?pks.top[i]/pks.pk:peaks[i])*h*.475;
   const down=(pks?-pks.bot[i]/pks.pk:peaks[i])*h*.475;
   const X=i*w/N;
   if(pks||N>w/2)c.fillRect(X,h/2-up,w/N+.1,up+down);
   else{const slope=(peaks[Math.min(i+1,N-1)]-peaks[i])*h*.475;c.beginPath();c.moveTo(X,h/2-up);c.lineTo(X+w/N+.3,h/2-up-slope);c.lineTo(X+w/N+.3,h/2+down+slope);c.lineTo(X,h/2+down);c.fill()}
  }
  c.fillStyle='#12171147';c.fillRect(0,0,ratio*w,h);
  c.fillStyle='#fff9e0';c.fillRect(ratio*w,0,1.6,h);
  c.beginPath();c.moveTo(ratio*w-5,0);c.lineTo(ratio*w+5,0);c.lineTo(ratio*w,7);c.fill();
 }else{
  const draw=(s,col)=>{
   if(!s)return;
   c.beginPath();s.forEach((v,i)=>{const a=i/(s.length-1)*w,b=(16-v)/54*h;if(i)c.lineTo(a,b);else c.moveTo(a,b)});
   c.lineWidth=2;c.strokeStyle=col;c.stroke();c.lineTo(w,h);c.lineTo(0,h);c.fillStyle=col+'17';c.fill();
  };
  if(data.reference&&clip.role!='reference')draw(data.reference.spectrum,'#99dbce');
  draw(clip.spectrum,'#ffc471');
 }
 $('#position').textContent=clockTime(t)+' / '+clockTime(dur);
 if(playing){
   if(!meterAnimation)animateVU();
   cancelAnimationFrame(raf);raf=requestAnimationFrame(wave)
 }
}
function bindDeck(){
 scopeMode='wave';cueA=cueB=0;
 const set=m=>{scopeMode=m;$('#scopeWave').classList.toggle('on',m=='wave');$('#scopeEQ').classList.toggle('on',m=='eq');updateDeck();wave()};
 $('#scopeWave').onclick=()=>set('wave');$('#scopeEQ').onclick=()=>set('eq');
 function seek(p){const resume=playing;stop();position=p;updateDeck();wave();if(resume)play()}
 $('#restart').onclick=()=>seek(cueBounds()[0]);
 $('#scopeIn').onclick=()=>{const t=pos();cueA=cueB=0;seek(t)};
 const el=$('#wave');let at=null;
 const sec=e=>Math.max(0,Math.min(1,e.offsetX/el.clientWidth))*data.clips[active].duration;
 el.onpointerdown=e=>{if(scopeMode!='wave')return;at=sec(e);el.setPointerCapture(e.pointerId)};
 el.onpointermove=e=>{if(at===null)return;const t=sec(e);if(Math.abs(t-at)>.16){cueA=Math.min(t,at);cueB=Math.max(t,at);wave()}};
 el.onpointerup=e=>{
  if(at===null)return;
  const t=sec(e);
  if(Math.abs(t-at)>.16){cueA=Math.min(t,at);cueB=Math.max(t,at);loop=true;$('#loop').classList.add('on');seek(cueA)}
  else{if(!cueB||t<cueA||t>=cueB)cueA=cueB=0;seek(t)}
  at=null;
 };
 el.onpointercancel=()=>{at=null};
 set('wave');
}
function fitControls(){
 const ranges={strength:[0,1.25,.05],tilt:[-2,2,.1],gain:[0,10,.1],trim:[-18,12,.5],volume:[0,10,.5],tone:[0,10,.5],attack_bias:[-4,4,.1]};
 for(const [id,p] of Object.entries(ranges)){
  const el=document.querySelector('#'+id);if(!el)continue;
  const box=el.parentElement;box.classList.add('dialfield');
  el.min=p[0];el.max=p[1];el.step=p[2];
  knob(box,el,...p,+el.value);
 }
}
function staticMeter(index){
 const c=document.createElement('canvas');c.width=720;c.height=310;
 const g=c.getContext('2d');g.scale(2,2);
 const bg=g.createRadialGradient(180,105,4,180,110,210);
 bg.addColorStop(0,'#ffecb3');bg.addColorStop(.42,'#ffe29f');bg.addColorStop(.85,'#e7aa56');bg.addColorStop(1,'#a8652e');
 g.fillStyle=bg;g.fillRect(0,0,360,155);
 const point=(p,r)=>[180+Math.sin((p-.5)*1.49)*r,211-Math.cos((p-.5)*1.49)*r];
 function arc(a,b,r,color,w){
  g.beginPath();g.strokeStyle=color;g.lineWidth=w;g.arc(180,211,r,(a-.5)*1.49-Math.PI/2,(b-.5)*1.49-Math.PI/2);g.stroke();
 }
 const ink='#342519',red='#bc3619';
 arc(0,.78,166,ink,1.9);arc(.78,1,166,red,4.7);arc(0,1,152,ink,1);
 g.textAlign='center';g.textBaseline='middle';
 const marks=[[-20,0],[-10,.144],[-7,.235],[-5,.32],[-3,.456],[-2,.55],[-1,.66],[0,.78],[1,.85],[2,.925],[3,1]];
 for(let i=0;i<marks.length;i++){
  const [v,t]=marks[i];g.lineWidth=1.6;g.strokeStyle=g.fillStyle=v>0?red:ink;g.font='600 13px Arial';
  g.beginPath();g.moveTo(...point(t,159));g.lineTo(...point(t,174));g.stroke();
  g.fillText(v===-20?'−20':Math.abs(v),...point(t,185));
  if(i)for(let j=1;j<4;j++){const f=t-(t-marks[i-1][1])*j/4;g.beginPath();g.lineWidth=.85;g.moveTo(...point(f,164));g.lineTo(...point(f,169));g.stroke()}
 }
 g.fillStyle=ink;g.font='bold 16px Arial';g.fillText('−',...point(.36,142));g.fillStyle=red;g.fillText('+',...point(.82,141));
 g.fillStyle=ink;g.font='700 25px Arial';g.fillText('VU',180,99);g.font='bold 11px Arial';g.fillText(index?'R   I   G   H   T':'L   E   F   T',180,120);
 g.font='11px Arial';g.fillText('0',63,127);g.fillText('50',139,78);g.fillText('100',240,91);g.fillText('%',289,125);
 let shade=g.createLinearGradient(0,0,0,155);shade.addColorStop(0,'#3316029c');shade.addColorStop(.14,'#61320512');shade.addColorStop(.68,'#ffde7400');shade.addColorStop(1,'#9b48043b');g.fillStyle=shade;g.fillRect(0,0,360,155);
 return c;
}
function drawMeter(index,value){
 const el=document.querySelector(index?'#rightVu':'#leftVu'),c=el.getContext('2d');
 c.drawImage(meterSurfaces[index],0,0);c.save();c.scale(2,2);
 const ang=(Math.min(1,Math.max(0,value))-.5)*1.49;
 c.beginPath();c.moveTo(180,211);c.lineTo(180+Math.sin(ang)*178,211-Math.cos(ang)*178);
 c.lineWidth=1.8;c.strokeStyle='#261b16';c.shadowColor='#49210377';c.shadowBlur=4;c.shadowOffsetX=4;c.shadowOffsetY=3;c.stroke();c.restore();
}
function wireMonitor(context,node){
 node.connect(context.destination);
 const splitter=context.createChannelSplitter(2);node.connect(splitter);
 meterNodes=[0,1].map(i=>{const analyser=context.createAnalyser();analyser.fftSize=2048;splitter.connect(analyser,i);return {analyser,block:new Float32Array(2048)}});
}
function animateVU(){
 for(let i=0;i<2;i++){
  const m=meterNodes[i];let val=0;
  if(m&&playing){
   m.analyser.getFloatTimeDomainData(m.block);let sum=0;for(let j=0;j<m.block.length;j++)sum+=m.block[j]**2;
   val=Math.min(1,Math.sqrt(sum/m.block.length)*7.8);
  }
  meterValues[i]+=(val-meterValues[i])*(val>meterValues[i]?.24:.081);
  drawMeter(i,meterValues[i]);
 }
 if(playing||meterValues.some(v=>v>.001))meterAnimation=requestAnimationFrame(animateVU);else meterAnimation=0;
}
window.addEventListener('DOMContentLoaded',()=>{
 const monitor=document.querySelector('#monitorKnob');
 monitor.innerHTML='<input aria-label="Listening volume" type="range" min="0" max="1" value=".48" step=".01" id="volumePlay">';
 knob(monitor,document.querySelector('#volumePlay'),0,1,.01,.48,true);
 for(let i=0;i<2;i++){let c=document.querySelector(i?'#rightVu':'#leftVu');c.width=720;c.height=310;meterSurfaces[i]=staticMeter(i);drawMeter(i,0)}
});
let scopeMode='wave',cueA=0,cueB=0;
function deckHTML(){
 return '<section class="deck"><div class="glass"><div class="readouts"><b id="scopeLabel">WAVEFORM</b><div id="audition"></div><span class="spacer"></span><b id="position"></b></div><canvas id="wave" aria-label="Seek or drag to set a loop"></canvas><div class="ticks" id="scale"></div></div>'+
 '<div class="deckKeys"><div class="controls"><div class="keygroup"><button id="restart" title="Return to cue" aria-label="Return to cue">◀◀</button><button id="play" aria-label="Play" title="Play or pause"></button><button id="loop" class="on">Loop</button></div><div class="keygroup"><button id="scopeWave" class="on">Wave</button><button id="scopeEQ">EQ</button><button id="scopeIn" title="Clear loop selection">Full</button></div></div><div id="tabs" class="tabs"></div><div class="controls"><button id="blind"></button><button id="choose"></button></div></div></section>';
}
