// Pure interaction state: camera-normalized motion, no classifier changes.
class GestureControls {
  constructor() { this.x=.5; this.y=.5; this.gain=2.5; this.lastFrame=null; this.pause(); }
  pause() { this.label=null; this.anchor=null; this.filtered=null; this.lastTime=null; this.since=null; }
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
    if(!['number_1','number_2','number_3'].includes(label) || !p ||
       !Number.isFinite(p.x)||!Number.isFinite(p.y)||p.x<0||p.x>1||p.y<0||p.y>1) {
      this.pause(); return idle;
    }
    if(this.label!==label || this.epoch!==state.control_epoch || this.lastTime===null || now-this.lastTime>350) {
      this.pause(); this.label=label; this.epoch=state.control_epoch;
      this.since=now; this.lastTime=now; this.anchor={...p}; this.filtered={...p};
      return {...idle,status:'Acquiring steady right hand'};
    }
    const dt=Math.min((now-this.lastTime)/1000,.1); this.lastTime=now;
    if(now-this.since<180) { this.anchor={...p}; this.filtered={...p}; return {...idle,status:'Acquiring steady right hand'}; }
    if(label!=='number_1') return {...idle,zoom:(label==='number_2'?1:-1)*.45*dt,status:label==='number_2'?'Zooming in':'Zooming out'};
    if(Math.hypot(p.x-this.filtered.x,p.y-this.filtered.y)>.15) {
      this.pause(); return {...idle,status:'Movement jump - reacquiring'};
    }
    const alpha=1-Math.exp(-dt/.08);
    this.filtered.x+=alpha*(p.x-this.filtered.x); this.filtered.y+=alpha*(p.y-this.filtered.y);
    let dx=this.filtered.x-this.anchor.x, dy=this.filtered.y-this.anchor.y;
    if(Math.hypot(dx,dy)<.0015) dx=dy=0;
    else this.anchor={...this.filtered};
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
