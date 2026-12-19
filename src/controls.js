// Optional DOM controls. The rendering entry point never imports this module.
export function mountControls(container, viewer) {
  const doc = container.ownerDocument, win = doc.defaultView;
  const events = new win.AbortController(), options = {signal: events.signal};
  const root = doc.createElement('form');
  root.className = 'eqv-controls';
  root.setAttribute('aria-label', 'Equilibrium view');
  root.addEventListener('submit', event => event.preventDefault(), options);
  const inputs = [];
  const fieldset = title => {
    const group = doc.createElement('fieldset'), legend = doc.createElement('legend');
    legend.textContent = title; group.append(legend); root.append(group); return group;
  };
  const surface = fieldset('Surfaces and fields'), camera = fieldset('Camera'), section = fieldset('Cross-section');
  function field(group, label, path, spec) {
    const row = doc.createElement('label'), caption = doc.createElement('span');
    caption.textContent = label;
    const input = doc.createElement(Array.isArray(spec) ? 'select' : 'input');
    if (Array.isArray(spec)) for (const [value, text] of spec) {
      const option = doc.createElement('option'); option.value = value; option.textContent = text; input.append(option);
    } else Object.assign(input, spec);
    input.setAttribute('aria-label', label);
    input.dataset.viewSetting = path;
    const output = doc.createElement('output');
    row.append(caption, input, output); group.append(row);
    const [parent, key] = path.split('.');
    input.addEventListener('input', () => {
      let value = input.type === 'checkbox' ? input.checked : input.tagName === 'SELECT' ? input.value : Number(input.value);
      if (path === 'section.phi') value *= Math.PI / 180;
      viewer.setView(key ? {[parent]: {[key]: value}} : {[parent]: value});
    }, options);
    inputs.push({input, output, path, parent, key});
  }
  const range = (min, max, step) => ({type: 'range', min, max, step});
  field(surface, 'Style', 'surfaceView.style', [['surfaces','Surfaces'],['wireframe','Wireframe'],['field','Field'],['volume','Fog'],['contour','Isosurface']]);
  field(surface, 'Quantity', 'surfaceView.quantity', [['bmag','|B| (T)'],['gradb','|∇|B|| (T/m)'],['gradlnb','|∇ln|B|| (1/m)']]);
  for (const [key, label, min, max, step] of [
    ['count','Surface count',1,32,1], ['surface','Radial position s',0,1,.01],
    ['innerStart','Inner start (°)',0,359,1], ['innerStep','Shell step (°)',0,180,1],
    ['outerFade','Outer fade (°)',0,6300,1], ['outerEnd','Outer end (°)',0,6300,1],
    ['fieldAccuracy','Field detail',1,3,1], ['density','Fog density',0,8,.1],
    ['contrast','Fog contrast',.25,4,.05], ['contourLevel','Isosurface fraction',0,1,.01],
    ['contourAccuracy','Isosurface detail',1,3,1]]) field(surface,label,'surfaceView.'+key,range(min,max,step));
  field(surface,'Fog color','surfaceView.volumeColor',[['field','Field colors'],['none','Neutral']]);
  for (const [key,label] of [['showMesh','Show surface mesh'],
    ['fieldReverse','Reverse field colors'],['fieldContours','Field contour lines'],
    ['volumeReverse','Reverse fog colors'],['contourReverse','Reverse isosurface colors']])
    field(surface,label,'surfaceView.'+key,{type:'checkbox'});
  field(camera,'Camera mode','camera.mode',[['orbit','Orbit'],['axis','Magnetic axis']]);
  field(camera,'Axis position (°)','camera.angle',range(0,360,.1));
  field(camera,'Section offset (°)','camera.sectionOffset',range(1,179,.1));
  field(camera,'Show coils','showCoils',{type:'checkbox'});
  field(section,'Show in 3D','section.enabled',{type:'checkbox'});
  field(section,'Toroidal angle (°)','section.phi',range(0,360,.1));
  field(section,'Fill 2D section','section.colored',{type:'checkbox'});
  field(section,'Section lines','section.lines',[['flux','Flux surfaces'],['contours','Field contours'],['none','None']]);
  const play = doc.createElement('button'), reset = doc.createElement('button');
  play.type = reset.type = 'button'; play.textContent = 'Play'; reset.textContent = 'Reset camera';
  camera.append(play, reset);
  let frame = 0, previous = 0, disposed = false, drag;
  const pause = () => { win.cancelAnimationFrame(frame); frame = 0; previous = 0; play.textContent = 'Play'; play.setAttribute('aria-pressed','false'); };
  function tick(time) {
    if (disposed || doc.hidden) { pause(); return; }
    const elapsed = previous ? Math.min(.1, (time-previous)/1000) : 0;
    previous = time;
    const state = viewer.getView();
    try {
      if (state.section.enabled) viewer.setView({section:{phi:(state.section.phi+elapsed*Math.PI/12)%(2*Math.PI)}});
      else if (state.camera.mode === 'axis') viewer.setView({camera:{angle:(state.camera.angle+15*elapsed)%360}});
      else viewer.setView({yaw:state.yaw+elapsed*.25});
      frame = win.requestAnimationFrame(tick);
    } catch { pause(); }
  }
  play.addEventListener('click',()=>{
    if (frame) pause();
    else { play.textContent = 'Pause'; play.setAttribute('aria-pressed','true'); frame = win.requestAnimationFrame(tick); }
  },options);
  reset.addEventListener('click',()=>{ pause(); viewer.setView({yaw:-.55,pitch:.42,zoom:1,camera:{yaw:0,pitch:0,zoom:1}}); },options);
  doc.addEventListener('visibilitychange',()=>{if(doc.hidden)pause();},options);
  win.addEventListener('pagehide',pause,options);
  const canvas = viewer.canvas;
  canvas.addEventListener('pointerdown',event=>{
    if(event.button!==0)return;
    canvas.setPointerCapture(event.pointerId);
    drag={x:event.clientX,y:event.clientY,state:viewer.getView()};
  },options);
  canvas.addEventListener('pointermove',event=>{
    if(!drag)return;
    const axis=drag.state.camera.mode==='axis',base=axis?drag.state.camera:drag.state;
    const value={yaw:base.yaw+(event.clientX-drag.x)*.008,pitch:Math.max(-1.35,Math.min(1.35,base.pitch+(event.clientY-drag.y)*.008))};
    viewer.setView(axis?{camera:value}:value);
  },options);
  for(const name of ['pointerup','pointercancel'])canvas.addEventListener(name,()=>{drag=null;},options);
  canvas.addEventListener('wheel',event=>{
    event.preventDefault();const state=viewer.getView(),axis=state.camera.mode==='axis',base=axis?state.camera:state;
    const value={zoom:Math.max(.45,Math.min(3,base.zoom*Math.exp(-event.deltaY*.001)))};
    viewer.setView(axis?{camera:value}:value);
  },{...options,passive:false});
  function update(state) {
    for(const {input,output,path,parent,key} of inputs) {
      let value=key?state[parent][key]:state[parent];
      if(path==='section.phi')value=((value*180/Math.PI)%360+360)%360;
      if(input.type==='checkbox')input.checked=value;else input.value=value;
      output.textContent=input.type==='range'?Number(value.toFixed(3)).toString():'';
    }
  }
  const unsubscribe=viewer.subscribe(update);
  const observer=new win.ResizeObserver(()=>{if(!disposed)viewer.render();});
  observer.observe(canvas);
  update(viewer.getView());container.append(root);
  return {element:root,destroy(){if(disposed)return;disposed=true;pause();observer.disconnect();unsubscribe();events.abort();root.remove();}};
}
