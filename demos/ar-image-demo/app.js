const $=id=>document.getElementById(id);
const controls=new GestureControls();
const rotationControls=new RotationControls();
function pauseInteractions(){controls.pause();rotationControls.pause();}
let lastFresh=0, previewAt=0;
let stage='landing', scale=1, rotation=0, panX=0, panY=0, mediaReady=false, activeMedia=null, selectionId=0, urls=[], armed=true, neutralSince=null, lastFrame=null, mode='simulation', toastTimer;
function notify(message){$('toast').textContent=message;$('toast').classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').classList.remove('show'),2200)}
function showStage(next){
  stage=next; document.body.dataset.stage=next; window.scrollTo(0,0); pauseInteractions(); $('hand-cursor').hidden=stage!=='workspace';
  for(const id of ['landing','guidelines','workspace'])$(id).hidden=id!==stage;
  const copy={
    landing:['01 / Welcome','Ready when you are.','Hold a thumbs up to open the gesture guide.'],
    guidelines:['02 / Gesture guide','Take a moment.','Relax your hand, then show thumbs up to continue.'],
    workspace:['03 / Media selection','Your media workspace.','Right: 1 moves, 2 zooms in, 3 zooms out. Left: thumbs up rotates clockwise; down rotates counterclockwise. Release to stop.']
  }[stage];
  $('flow-step').textContent=copy[0];$('gesture-title').textContent=copy[1];$('gesture-copy').textContent=copy[2];
}
function renderImageTransform(){
  if(activeMedia)activeMedia.style.transform=`translate(${panX}px,${panY}px) scale(${scale}) rotate(${rotation}deg)`;
  $('zoom').textContent=`${Math.round(scale*100)}%`;
  $('rotation').textContent=`${Math.round(((rotation%360)+360)%360)%360} deg`;
}
function cursorPoint(){return {x:12+controls.x*Math.max(0,innerWidth-24),y:12+controls.y*Math.max(0,innerHeight-24)};}
function setScale(value){
  if(!mediaReady){notify('Select an image or video first');return;}
  const next=Math.max(.5,Math.min(3,value)), box=$('viewer').getBoundingClientRect(), cursor=cursorPoint();
  // Keep the content point under the cursor fixed, even when already rotated.
  // Outside the viewer, zoom about the visible viewer centre.
  const inside=cursor.x>=box.left&&cursor.x<=box.right&&cursor.y>=box.top&&cursor.y<=box.bottom;
  const ax=inside?cursor.x-(box.left+box.width/2):0, ay=inside?cursor.y-(box.top+box.height/2):0;
  const ratio=next/scale;
  panX=ax-ratio*(ax-panX);panY=ay-ratio*(ay-panY);
  scale=next;renderImageTransform();
}
function resetView(){scale=1;rotation=0;panX=panY=0;pauseInteractions();renderImageTransform();}
function act(label){
  if(label==='thumbs_up'&&stage==='landing'){showStage('guidelines');notify('Gesture guide opened');return}
  if(label==='thumbs_up'&&stage==='guidelines'){showStage('workspace');notify('Choose an image or video from your device');return}
  notify(stage==='workspace'?'Gesture recognized - image action not assigned yet':'Show thumbs up to continue');
}
$('plus').onclick=()=>setScale(scale+.2);$('minus').onclick=()=>setScale(scale-.2);$('reset').onclick=resetView;
function choose(item,button){
  const token=++selectionId;
  mediaReady=false;pauseInteractions();$('file-error').textContent='';
  if(activeMedia){if(activeMedia.tagName==='VIDEO'){activeMedia.pause();activeMedia.onerror=null;activeMedia.onloadedmetadata=null;activeMedia.removeAttribute('src');activeMedia.load();}activeMedia.remove();}
  const video=item.kind==='video';
  activeMedia=document.createElement(video?'video':'img');
  const media=activeMedia;media.className='workspace-media';media.hidden=true;
  $('viewer').append(media);$('empty').hidden=false;$('playback').hidden=true;
  const failed=()=>{if(token!==selectionId)return;mediaReady=false;media.hidden=true;$('empty').hidden=false;$('playback').hidden=true;
    $('file-error').textContent=video?'This video cannot be played by this browser. Try an MP4 with H.264 video or a WebM file.':'This image could not be decoded.';};
  const ready=()=>{if(token!==selectionId)return;mediaReady=true;media.hidden=false;$('empty').hidden=true;resetView();
    $('playback').hidden=!video;if(video)updatePlayback();};
  media.onerror=failed;
  if(video){media.playsInline=true;media.preload='metadata';media.muted=true;
    media.onloadedmetadata=ready;media.ontimeupdate=updatePlayback;media.onplay=updatePlayback;media.onpause=updatePlayback;media.onended=updatePlayback;
  }else{media.alt=item.name;media.onload=ready;}
  media.src=item.url;
  document.querySelectorAll('#gallery button').forEach(b=>b.classList.toggle('selected',b===button));
}
function updatePlayback(){
  const video=activeMedia;if(!video||video.tagName!=='VIDEO')return;
  $('play').textContent=video.paused?'Play':'Pause';
  const duration=Number.isFinite(video.duration)?video.duration:0;
  $('seek').disabled=!duration;$('seek').max=duration||1;$('seek').value=video.currentTime||0;
  $('video-time').textContent=`${Math.floor(video.currentTime||0)} / ${Math.floor(duration)} s`;
  $('mute').textContent=video.muted?'Unmute':'Mute';
}
$('play').onclick=async()=>{if(!mediaReady||activeMedia.tagName!=='VIDEO')return;const video=activeMedia;
  if(!video.paused){video.pause();return;}try{await video.play();}catch(error){notify('Unable to start video playback');}};
$('seek').oninput=e=>{if(mediaReady&&activeMedia.tagName==='VIDEO')activeMedia.currentTime=Number(e.target.value);};
$('mute').onclick=()=>{if(activeMedia?.tagName==='VIDEO'){activeMedia.muted=!activeMedia.muted;updatePlayback();}};
$('files').onchange=event=>{
  let first=null;const errors=[];
  for(const file of event.target.files){
    const image=['image/jpeg','image/png','image/webp'].includes(file.type);
    const video=['video/mp4','video/webm','video/ogg','video/quicktime'].includes(file.type)||(!file.type&&/\.(mp4|webm|ogv|mov)$/i.test(file.name));
    const limit=(video?250:20)*1024*1024;
    if((!image&&!video)||file.size>limit){errors.push(`${file.name}: use images up to 20 MB or videos up to 250 MB.`);continue;}
    if(urls.length>=12){errors.push('Up to 12 files per session.');break;}
    const item={url:URL.createObjectURL(file),kind:video?'video':'image',name:file.name};urls.push(item.url);
    const button=document.createElement('button');button.title=file.name;button.setAttribute('aria-label',`View ${file.name}`);
    if(video){button.textContent=`Video: ${file.name}`;button.className='video-thumbnail';}
    else{const thumb=document.createElement('img');thumb.src=item.url;thumb.alt=file.name;button.append(thumb);}
    button.onclick=()=>choose(item,button);$('gallery').append(button);first??={item,button};
  }
  if(first)choose(first.item,first.button);$('file-error').textContent=errors.join(' ');event.target.value='';
};
window.addEventListener('beforeunload',()=>urls.forEach(url=>URL.revokeObjectURL(url)));
function consume(state){
if(stage==='workspace'){
  if(!document.hidden){
    if(state.frame!==lastFrame&&!state.stale)lastFresh=performance.now();
    const now=performance.now();
    const result=controls.update(state,now);
    const turn=rotationControls.update(state,now);
    if(state.frame!==lastFrame || state.stale){
      $('gesture').textContent=result.status;
      if(result.zoom&&mediaReady)setScale(scale+result.zoom);
      else if(result.zoom)$('gesture').textContent='Select an image or video to zoom';
      if(turn){
        if(mediaReady){
          rotation+=turn;renderImageTransform();
          const message=turn>0?'Rotating clockwise':'Rotating counterclockwise';
          $('gesture').textContent=(result.moving||result.zoom)?`${result.status} / ${message}`:message;
        }else $('gesture').textContent='Select an image or video to rotate';
      }
      drawCursor(result.moving);
    }
  }else pauseInteractions();
  lastFrame=state.frame;return;
}
if(state.stale){neutralSince=null;$('gesture').textContent='Waiting for fresh tracking';return}if(state.frame===lastFrame)return;lastFrame=state.frame;const labels=[...new Set(state.gestures.map(g=>g.gesture).filter(g=>g==='thumbs_up'||g==='thumbs_down'))];if(labels.length===1){neutralSince=null;$('gesture').textContent=labels[0]==='thumbs_up'?'Thumbs up detected':'Thumbs down detected';if(armed){armed=false;act(labels[0])}}else if(labels.length>1){neutralSince=null;$('gesture').textContent='Conflicting gestures — use one hand'}else{if(!state.tracked?.length){neutralSince=null;$('gesture').textContent='No valid hand — show your hand';return}neutralSince??=performance.now();if(performance.now()-neutralSince>=700)armed=true;$('gesture').textContent=armed?'Ready for the next gesture':'Release gesture to rearm'}}
$('sim-up').onclick=()=>{notify('Simulated thumbs up');act('thumbs_up')};$('sim-down').onclick=()=>{notify('Simulated thumbs down');act('thumbs_down')};
async function poll(){try{const response=await fetch('/api/state',{cache:'no-store'});if(!response.ok)throw Error('Local server unavailable');const state=await response.json();mode=state.mode;$('mode').textContent=mode==='live'?'LIVE T265':'SIMULATION';$('sim-controls').hidden=mode!=='simulation';$('camera-status').textContent=state.stale&&state.status==='Tracking active'?'Waiting for fresh tracking':state.status;$('frame').textContent=state.frame===null?'—':`Frame ${state.frame}`;$('error').textContent=state.error||'';$('camera-title').textContent=mode==='simulation'?'Design preview · no live camera':state.status;if(mode==='live'){consume(state);if(state.frame!==null&&!state.stale&&performance.now()-previewAt>=200){previewAt=performance.now();$('preview').src=`/api/preview.jpg?t=${state.frame}`} }else if(stage!=='workspace'){$('gesture').textContent='Use simulated gestures below'}}catch(error){$('camera-status').textContent='Disconnected';$('error').textContent='Start the local demo server, then refresh this page.';neutralSince=null;pauseInteractions();drawCursor(false);$('preview').hidden=true;$('placeholder').hidden=false}finally{setTimeout(poll,50)}}
$('preview').onload=()=>{$('preview').hidden=false;$('placeholder').hidden=true};$('preview').onerror=()=>{$('preview').hidden=true;$('placeholder').hidden=false};poll();

function drawCursor(moving=false){
  const cursor=$('hand-cursor');cursor.hidden=stage!=='workspace';
  cursor.style.left=`${12+controls.x*Math.max(0,innerWidth-24)}px`;
  cursor.style.top=`${12+controls.y*Math.max(0,innerHeight-24)}px`;
  cursor.classList.toggle('moving',!!moving);
}
$('sensitivity').oninput=e=>{controls.gain=Number(e.target.value);$('sensitivity-value').textContent=controls.gain.toFixed(1)+'x';};
window.addEventListener('resize',()=>{panX=panY=0;renderImageTransform();pauseInteractions();drawCursor(false)});
document.addEventListener('visibilitychange',()=>{pauseInteractions();neutralSince=null;drawCursor(false)});
setInterval(()=>{if(mode==='live'&&stage==='workspace'&&performance.now()-lastFresh>350){pauseInteractions();drawCursor(false);$('gesture').textContent='Paused - waiting for fresh tracking';}},100);
// Simulation uses the same controller. These tools never appear in live mode.
let simFrame=0,simEpoch=0,simPoint={x:.5,y:.5};
$('sim-pose').onchange=()=>simEpoch++;
$('sim-left-pose').onchange=()=>rotationControls.pause();
$('sim-pad').onpointermove=e=>{const r=e.currentTarget.getBoundingClientRect();simPoint={x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height};};
$('sim-pad').onpointerleave=()=>{simPoint=null;simEpoch++;};
setInterval(()=>{if(mode==='simulation'&&stage==='workspace'){
 const label=$('sim-pose').value;
 consume({frame:++simFrame,stale:false,control_epoch:simEpoch,pointer:simPoint,tracked:[0,1],gestures:[...(label?[{hand_id:1,gesture:label}]:[]),...($('sim-left-pose').value?[{hand_id:0,gesture:$('sim-left-pose').value}]:[])]});
}},50);
