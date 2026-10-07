const $=id=>document.getElementById(id);
const controls=new GestureControls();
const rotationControls=new RotationControls();
function pauseInteractions(){controls.pause();rotationControls.pause();}
let lastFresh=0, previewAt=0;
let stage='landing', scale=1, rotation=0, panX=0, panY=0, mediaReady=false, activeMedia=null, selectionId=0, urls=[], armed=true, neutralSince=null, lastFrame=null, mode='simulation', toastTimer;
function notify(message){$('toast').textContent=message;$('toast').classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').classList.remove('show'),2200)}
function showStage(next){
  document.querySelectorAll('nav [data-go]').forEach(button=>{if(button.dataset.go===next)button.setAttribute('aria-current','step');else button.removeAttribute('aria-current');});
  stage=next; document.body.dataset.stage=next; window.scrollTo(0,0); pauseInteractions(); $('hand-cursor').hidden=stage!=='workspace';
  for(const id of ['landing','guidelines','workspace'])$(id).hidden=id!==stage;
  const copy={
    landing:['01 / Welcome','Ready when you are.','Hold a thumbs up to open the gesture guide.'],
    guidelines:['02 / Gesture guide','Take a moment.','Relax your hand, then show thumbs up to continue.'],
    workspace:['03 / Media selection','Your media workspace.','Right: 1 moves, 2 zooms in, 3 zooms out. Pinch thumb + index to click. Swipe left / right for next / previous media. Left: thumbs up rotates clockwise; down rotates counterclockwise. Release to stop.']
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
async function poll(){try{const response=await fetch('/api/state',{cache:'no-store'});if(!response.ok)throw Error('Local server unavailable');const state=await response.json();mode=state.mode;$('mode').textContent=mode==='live'?'LIVE T265':'SIMULATION';$('sim-controls').hidden=mode!=='simulation';$('camera-status').textContent=state.stale&&state.status==='Tracking active'?'Waiting for fresh tracking':state.status;$('frame').textContent=state.frame===null?'—':`Frame ${state.frame}`;$('error').textContent=state.error||'';$('camera-title').textContent=mode==='simulation'?'Design preview · no live camera':state.status;if(mode==='live'){consume(state);consumeClicks(state);consumeSwipes(state);updatePoseHint(state);if(state.frame!==null&&!state.stale&&performance.now()-previewAt>=200){previewAt=performance.now();$('preview').src=`/api/preview.jpg?t=${state.frame}`} }else if(stage!=='workspace'){$('gesture').textContent='Use simulated gestures below'}}catch(error){$('camera-status').textContent='Disconnected';$('error').textContent='Start the local demo server, then refresh this page.';neutralSince=null;pauseInteractions();drawCursor(false);$('preview').hidden=true;$('placeholder').hidden=false}finally{setTimeout(poll,50)}}
$('preview').onload=()=>{$('preview').hidden=false;$('placeholder').hidden=true};$('preview').onerror=()=>{$('preview').hidden=true;$('placeholder').hidden=false};poll();

// The cursor target updates per camera frame (~14 fps); a 60 fps animation glides between targets.
let cursorTargetX=null, cursorTargetY=null, cursorShownX=null, cursorShownY=null, cursorAnimatedAt=0;
function drawCursor(moving=false){
  const cursor=$('hand-cursor');cursor.hidden=stage!=='workspace';
  cursorTargetX=12+controls.x*Math.max(0,innerWidth-24);
  cursorTargetY=12+controls.y*Math.max(0,innerHeight-24);
  cursor.classList.toggle('moving',!!moving);
  updateHandHover();
  // If animation frames are throttled, place the cursor directly instead of freezing it.
  if(performance.now()-cursorAnimatedAt>200){cursorShownX=cursorTargetX;cursorShownY=cursorTargetY;cursor.style.left=`${cursorShownX}px`;cursor.style.top=`${cursorShownY}px`;}
}
(function animateCursor(){
  cursorAnimatedAt=performance.now();
  if(cursorTargetX!==null){
    if(cursorShownX===null){cursorShownX=cursorTargetX;cursorShownY=cursorTargetY;}
    cursorShownX+=(cursorTargetX-cursorShownX)*.35;cursorShownY+=(cursorTargetY-cursorShownY)*.35;
    const cursor=$('hand-cursor');cursor.style.left=`${cursorShownX}px`;cursor.style.top=`${cursorShownY}px`;
  }
  requestAnimationFrame(animateCursor);
})();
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

// Presenter navigation is available alongside the gesture flow.
document.querySelectorAll('[data-go]').forEach(button=>button.addEventListener('click',()=>showStage(button.dataset.go)));

// Pinch click (Yusei's single_click: thumb + index tap) presses the control under the hand cursor.
let lastClickSeq=null;
// What each control does, shown while the hand cursor hovers it and confirmed when pinch-clicked.
const BUTTON_ACTIONS={minus:'Zoom out',plus:'Zoom in',reset:'Reset view',mute:'Mute / unmute video',
  'sim-up':'Simulate thumbs up','sim-down':'Simulate thumbs down'};
function describeControl(control){
  if(control===activeMedia||control.id==='play')return activeMedia?.paused===false?'Pause video':'Play video';
  if(BUTTON_ACTIONS[control.id])return BUTTON_ACTIONS[control.id];
  if(control.closest('#gallery'))return control.getAttribute('aria-label')||'Show this file';
  return control.getAttribute('aria-label')||control.textContent.trim()||'Press';
}
// The control (or video) under the hand cursor's target position, i.e. what a pinch would press.
// Page navigation ([data-go]) is excluded so a stray pinch near the top cannot leave the workspace.
function controlUnderHand(){
  if(stage!=='workspace'||cursorTargetX===null)return null;
  const target=document.elementFromPoint(cursorTargetX,cursorTargetY);
  const control=target?.closest('button,a');
  if(control&&!control.disabled&&control.id!=='sim-click'&&!control.closest('[data-go],nav'))return control;
  if(activeMedia?.tagName==='VIDEO'&&target===activeMedia)return activeMedia;
  return null;
}
const handLabel=document.createElement('span');
handLabel.id='hand-label';handLabel.hidden=true;$('hand-cursor').append(handLabel);
let hovered=null;
function updateHandHover(){
  const control=controlUnderHand();
  if(control!==hovered){hovered?.classList.remove('hand-hover');control?.classList.add('hand-hover');hovered=control;}
  handLabel.hidden=!control;
  if(control)handLabel.textContent=`Pinch to: ${describeControl(control)}`;
}
function pinchClick(){
  if(stage!=='workspace'){notify('Pinch click works in the workspace');return;}
  const cursor=$('hand-cursor');
  cursor.classList.remove('clicked');void cursor.offsetWidth;cursor.classList.add('clicked');
  const control=controlUnderHand();
  if(!control){notify('Click - move the cursor onto a button first');return;}
  // Notify first so a button's own message (e.g. "Select an image first") is the one left on screen.
  notify(`✓ ${describeControl(control)}`);
  control.classList.remove('hand-pressed');void control.offsetWidth;control.classList.add('hand-pressed');
  if(control===activeMedia)$('play').click();else control.click();
  updateHandHover();
}
function consumeClicks(state){
  const seq=state.click_seq||0;
  // First poll, or the server restarted: skip clicks that happened before this page was listening.
  if(lastClickSeq===null||seq<lastClickSeq){lastClickSeq=seq;return;}
  for(const click of state.clicks||[])if(click.seq>lastClickSeq)pinchClick();
  lastClickSeq=seq;
}
const simClick=document.createElement('button');
simClick.id='sim-click';simClick.textContent='Simulate pinch click';
simClick.onclick=()=>pinchClick();
$('sim-pad').before(simClick);

// Live pose hints: say why the camera is not reading a gesture yet, from the server's rule readouts.
// Shown only when the hand is close to a gesture, and only once the same hint has lasted 0.6 s.
const poseHint=document.createElement('p');
poseHint.id='pose-hint';poseHint.hidden=true;poseHint.setAttribute('aria-live','polite');
$('gesture').after(poseHint);
let hintText='',hintSince=0;
function numberHint(d){
  if(!d||d.gesture||!d.fingers)return '';
  const f=d.fingers, names=['index','middle','ring','pinky'];
  // Only coach a hand that looks like it is attempting 1, 2 or 3: index up, not an open hand.
  if(f.index!=='extended'||names.every(n=>f[n]==='extended'))return '';
  const halfBent=names.filter(n=>f[n]==='ambiguous');
  if(halfBent.length)return `Right hand: ${halfBent.join(' & ')} finger half-bent - straighten it fully or curl it down`;
  if(d.thumb_out)return 'Right hand: tuck your thumb in against your fingers';
  if(d.reason==='no_template')return 'Right hand: show 1, 2 or 3 fingers from the index, curl the rest';
  return '';
}
function thumbHint(d){
  if(!d||d.label!=='other'||!d.reason||Math.abs(d.direction_cosine)<.5)return '';
  const loose=['index','middle','ring','pinky'].filter(n=>d.reason.includes(n+'_curled'));
  if(!loose.length||loose.length>2)return '';  // three or four open fingers: not attempting a thumb gesture
  return `Left hand: squeeze your fist tighter (${loose.join(' & ')})`;
}
function updatePoseHint(state){
  const next=state.stale?'':(numberHint(state.number_debug)||thumbHint(state.thumb_debug));
  const now=performance.now();
  if(next!==hintText){hintText=next;hintSince=now;}
  const show=!!hintText&&now-hintSince>600;
  poseHint.hidden=!show;
  if(show)poseHint.textContent=`Tip: ${hintText}`;
}

// Swipe (Shiyi's swipe_left / swipe_right) steps through the gallery: left = next, right = previous.
let lastSwipeSeq=null;
function swipeMedia(gesture){
  if(stage!=='workspace'){notify('Swipe works in the workspace');return;}
  const items=[...document.querySelectorAll('#gallery button')];
  if(items.length<2){notify(items.length?'Add more media to swipe between files':'Select media first, then swipe to browse');return;}
  const current=items.findIndex(button=>button.classList.contains('selected'));
  const next=current+(gesture==='swipe_left'?1:-1);
  if(next<0||next>=items.length){notify(next<0?'Already at the first file':'Already at the last file');return;}
  items[next].click();items[next].scrollIntoView({block:'nearest',inline:'nearest'});
  notify(`${gesture==='swipe_left'?'← Next':'→ Previous'} (${next+1} / ${items.length})`);
}
function consumeSwipes(state){
  const seq=state.swipe_seq||0;
  // First poll, or the server restarted: skip swipes that happened before this page was listening.
  if(lastSwipeSeq===null||seq<lastSwipeSeq){lastSwipeSeq=seq;return;}
  for(const swipe of state.swipes||[])if(swipe.seq>lastSwipeSeq)swipeMedia(swipe.gesture);
  lastSwipeSeq=seq;
}
for(const [id,gesture,text] of [['sim-swipe-left','swipe_left','Simulate swipe left (next)'],['sim-swipe-right','swipe_right','Simulate swipe right (previous)']]){
  const button=document.createElement('button');button.id=id;button.className='sim-swipe';button.textContent=text;
  button.onclick=()=>swipeMedia(gesture);$('sim-pad').before(button);
}
