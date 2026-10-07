// Pure interaction state: camera-normalized motion, no classifier changes.
// Brief classifier or tracking dropouts (< GRACE_MS) freeze the cursor instead of
// resetting it, so a flickering "1" continues smoothly as soon as it returns.
const GRACE_MS=500, ACQUIRE_MS=150, JUMP=.15, DEAD_ZONE=.001;
// During a dropout, keep following a fingertip that was already moving faster than this
// (camera widths per second). A still hand (e.g. about to pinch-click) stays frozen.
const KEEP_FOLLOWING_SPEED=.12;

// One Euro filter: heavy smoothing when the fingertip is still, light when it moves fast.
class OneEuro {
  constructor(minCutoff=1.2, beta=8, dCutoff=1) { this.minCutoff=minCutoff; this.beta=beta; this.dCutoff=dCutoff; this.reset(); }
  reset() { this.value=null; this.speed=0; }
  static alpha(cutoff, dt) { const tau=1/(2*Math.PI*cutoff); return 1/(1+tau/dt); }
  filter(value, dt) {
    if(this.value===null || dt<=0) { this.value=value; this.speed=0; return value; }
    this.speed+=OneEuro.alpha(this.dCutoff,dt)*((value-this.value)/dt-this.speed);
    this.value+=OneEuro.alpha(this.minCutoff+this.beta*Math.abs(this.speed),dt)*(value-this.value);
    return this.value;
  }
}

class GestureControls {
  constructor() { this.x=.5; this.y=.5; this.gain=2.5; this.lastFrame=null; this.fx=new OneEuro(); this.fy=new OneEuro(); this.pause(); }
  pause() { this.label=null; this.anchor=null; this.lastTime=null; this.since=null; this.lostAt=null; this.fx.reset(); this.fy.reset(); }
  // Forget the fingertip position but keep the pose: the next valid frame rebases without a jump.
  rebase() { this.anchor=null; this.fx.reset(); this.fy.reset(); }
  update(state, now) {
    const idle={dx:0,dy:0,zoom:0,status:'Paused - show right-hand 1, 2 or 3'};
    if(state.stale) { this.pause(); return {...idle,status:'Hand lost or tracking delayed'}; }
    if(state.frame===this.lastFrame) {
      if(this.lastTime!==null && now-this.lastTime>350) this.pause();
      return idle;
    }
    this.lastFrame=state.frame;
    const labels=(state.gestures||[]).filter(g=>g.hand_id===1).map(g=>g.gesture);
    const label=labels.length===1?labels[0]:null, p=state.pointer;
    const pointerOk=p && Number.isFinite(p.x) && Number.isFinite(p.y) && p.x>=0 && p.x<=1 && p.y>=0 && p.y<=1;
    const valid=['number_1','number_2','number_3'].includes(label) && pointerOk;
    let coasting=false;
    if(!valid) {
      if(this.label!==null) {
        this.lostAt??=now;
        if(now-this.lostAt<GRACE_MS) {
          coasting=this.label==='number_1' && pointerOk && this.anchor!==null &&
            Math.hypot(this.fx.speed,this.fy.speed)>KEEP_FOLLOWING_SPEED;
          if(!coasting) { this.rebase(); return {...idle,status:'Hold steady',moving:this.label==='number_1'}; }
        }
      }
      if(!coasting) { this.pause(); return idle; }
    } else this.lostAt=null;
    const current=coasting?this.label:label;
    if(this.label!==current || this.lastTime===null) {
      this.pause(); this.label=current; this.since=now; this.lastTime=now;
      return {...idle,status:'Acquiring steady right hand'};
    }
    const dt=Math.max(.001,Math.min((now-this.lastTime)/1000,.1)); this.lastTime=now;
    if(now-this.since<ACQUIRE_MS) return {...idle,status:'Acquiring steady right hand'};
    if(current!=='number_1') return {...idle,zoom:(current==='number_2'?1:-1)*.45*dt,status:current==='number_2'?'Zooming in':'Zooming out'};
    if(this.anchor===null) {
      this.anchor={x:this.fx.filter(p.x,0),y:this.fy.filter(p.y,0)};
      return {...idle,status:'Moving cursor',moving:true};
    }
    if(Math.hypot(p.x-this.fx.value,p.y-this.fy.value)>JUMP) {
      this.rebase(); return {...idle,status:'Tracking jump ignored',moving:true};
    }
    const fx=this.fx.filter(p.x,dt), fy=this.fy.filter(p.y,dt);
    let dx=fx-this.anchor.x, dy=fy-this.anchor.y;
    if(Math.hypot(dx,dy)<DEAD_ZONE) dx=dy=0;
    else this.anchor={x:fx,y:fy};
    this.x=Math.max(0,Math.min(1,this.x+dx*this.gain));
    this.y=Math.max(0,Math.min(1,this.y+dy*this.gain));
    const edge=Math.min(p.x,p.y,1-p.x,1-p.y)<.08;
    return {dx,dy,zoom:0,status:edge?'Near camera edge - relax and reposition':'Moving cursor',moving:true};
  }
}
globalThis.GestureControls=GestureControls;

// Left-hand image rotation is independent of the right-hand cursor/zoom clutch.
class RotationControls {
  constructor() { this.lastFrame=null; this.pause(); }
  pause() { this.label=null; this.lastTime=null; this.since=null; }
  update(state, now) {
    if(state.stale) { this.pause(); return 0; }
    if(state.frame===this.lastFrame) {
      if(this.lastTime!==null && now-this.lastTime>350) this.pause();
      return 0;
    }
    this.lastFrame=state.frame;
    const labels=(state.gestures||[]).filter(g=>g.hand_id===0).map(g=>g.gesture);
    const label=labels.length===1?labels[0]:null;
    if(!(state.tracked||[]).includes(0) || !['thumbs_up','thumbs_down'].includes(label)) {
      this.pause(); return 0;
    }
    if(label!==this.label || this.lastTime===null || now-this.lastTime>350) {
      this.label=label; this.lastTime=now; this.since=now; return 0;
    }
    const dt=Math.max(0,Math.min((now-this.lastTime)/1000,.1)); this.lastTime=now;
    if(now-this.since<180) return 0;
    return (label==='thumbs_up'?1:-1)*30*dt;
  }
}
globalThis.RotationControls=RotationControls;
