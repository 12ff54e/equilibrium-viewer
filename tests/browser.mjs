import {createViewer, fieldData} from '../src/index.js';
import {mountControls} from '../src/controls.js';
import {equilibrium} from '../examples/equilibrium.js';
const assert=(value,message)=>{if(!value)throw Error(message);};
const canvas=id=>document.getElementById(id);
const pixels=source=>{
  const copy=document.createElement('canvas');copy.width=source.width;copy.height=source.height;
  const context=copy.getContext('2d');context.drawImage(source,0,0);
  const bytes=context.getImageData(0,0,copy.width,copy.height).data;
  return {visible:bytes.filter((v,i)=>i%4===3&&v>0).length,hash:bytes.reduce((s,v)=>(s*31+v)>>>0,0)};
};
window.testResult=(async()=>{
  const errors=[],adapter=await navigator.gpu.requestAdapter(),device=await adapter.requestDevice();
  let first,second,controls,worker;const buffers=[];
  try {
    const onError=error=>errors.push(error.message);
    first=await createViewer({canvas:canvas('one'),sectionCanvas:canvas('section'),device,equilibrium:equilibrium(),onError});
    second=await createViewer({canvas:canvas('two'),device,equilibrium:equilibrium({asymmetric:false,periods:1}),onError});
    first.resize({width:0,height:0});assert(first.render()===false,'A zero viewport skips drawing');first.resize();
    controls=mountControls(canvas('panel'),first);
    const hashes={};
    for(const style of ['surfaces','wireframe','field','volume','contour']) {
      first.setView({surfaceView:{style}});
      const result=pixels(canvas('one'));await device.queue.onSubmittedWorkDone();
      assert(!errors.length,errors.join('\n'));assert(result.visible>20,'Empty '+style+' view');hashes[style]=result.hash;
    }
    assert(new Set(Object.values(hashes)).size===5,'View styles must change the image');
    first.setView({surfaceView:{style:'surfaces'}});
    const mesh=canvas('panel').querySelector('[data-view-setting="surfaceView.showMesh"]');
    mesh.click();
    assert(first.getView().surfaceView.showMesh && pixels(canvas('one')).hash!==hashes.surfaces,
      'The mesh toggle must change the shaded view');
    mesh.click();
    assert(pixels(canvas('one')).hash===hashes.surfaces,'Disabling the mesh restores the original shading');
    first.setView({surfaceView:{style:'field'},section:{enabled:true,phi:.7},camera:{mode:'axis'}});
    await device.queue.onSubmittedWorkDone();first.render();assert(pixels(canvas('section')).visible>20,'Empty section');
    const quantity=canvas('panel').querySelector('[data-view-setting="surfaceView.quantity"]');
    quantity.value='gradb';quantity.dispatchEvent(new Event('input',{bubbles:true}));
    assert(first.getView().surfaceView.quantity==='gradb','Controls must update viewer');
    second.setView({surfaceView:{style:'wireframe'}});const secondView=JSON.stringify(second.getView());
    const f=equilibrium(),stride=49,points=32*16;
    const coefficients=new Float32Array(f.ns*stride),values=new Float32Array(f.ns*points*2);
    f.surfaces.forEach((s,i)=>{coefficients.set(s.coefficients,i*stride);coefficients[i*stride+48]=i/(f.ns-1);
      s.bmag.forEach((b,p)=>{values[2*(i*points+p)]=b;values[2*(i*points+p)+1]=s.gradb[p];});});
    const upload=data=>{const buffer=device.createBuffer({size:data.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});device.queue.writeBuffer(buffer,0,data);buffers.push(buffer);return buffer;};
    f.gpu={device,coefficients:upload(coefficients),values:upload(values)};f.resident={ranges:fieldData(f).ranges};
    first.setEquilibrium(f);first.setView({camera:{mode:'orbit'}});await device.queue.onSubmittedWorkDone();
    first.render();assert(pixels(canvas('one')).visible>20,'Empty borrowed-buffer view');
    // Release one viewer, then prove the shared device and its inputs still work.
    controls.destroy();controls=null;await Promise.all([first.destroy(),first.destroy()]);first=null;
    device.pushErrorScope('validation');
    const encoder=device.createCommandEncoder();const copy=device.createBuffer({size:coefficients.byteLength,usage:GPUBufferUsage.COPY_DST});
    encoder.copyBufferToBuffer(f.gpu.coefficients,0,copy,0,coefficients.byteLength);device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();copy.destroy();assert(!await device.popErrorScope(),'Borrowed inputs were destroyed');
    assert(JSON.stringify(second.getView())===secondView,'Viewer state leaked between instances');
    second.render();await device.queue.onSubmittedWorkDone();second.render();assert(pixels(canvas('two')).visible>20,'Shared device was destroyed');
    await second.clear();assert(pixels(canvas('two')).visible===0,'Clear must erase previous output');
    second.setEquilibrium(equilibrium());await device.queue.onSubmittedWorkDone();
    second.render();assert(pixels(canvas('two')).visible>20,'Viewer must reload after clear');
    worker=new Worker('../examples/worker.mjs',{type:'module'});
    const offscreen=canvas('worker').transferControlToOffscreen();
    const result=await new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(Error('Worker timed out')),30000);
      worker.onmessage=event=>{clearTimeout(timer);resolve(event.data);};worker.onerror=event=>{clearTimeout(timer);reject(Error(event.message));};
      worker.postMessage({canvas:offscreen},[offscreen]);});
    assert(result.ok,'Worker failed: '+JSON.stringify(result));
    assert(pixels(result.bitmap).visible>20,'Empty OffscreenCanvas output');result.bitmap.close();
    const aborted=new AbortController();aborted.abort();
    try {await createViewer({canvas:canvas('one'),device,signal:aborted.signal});throw Error('Abort ignored');}
    catch(error){assert(error.name==='AbortError','Initialization abort must reject');}
    const during=new AbortController();
    const pending=createViewer({canvas:canvas('one'),device,signal:during.signal});during.abort();
    try {await pending;throw Error('Pending abort ignored');}
    catch(error){assert(error.name==='AbortError','Pending initialization must clean up and reject');}
    await second.destroy();second=null;assert(!errors.length,errors.join('\n'));
    // Device loss is reported and prevents new draws; destroy still completes.
    const lost=await createViewer({canvas:canvas('one'),device,onError});device.destroy();
    await device.lost;await new Promise(resolve=>setTimeout(resolve,0));
    assert(errors.some(message=>message.includes('device lost')),'Device loss was not reported');
    try {lost.render();throw Error('Draw after device loss');}catch(error){assert(error.message.includes('device lost'),'Invalid lost-device state');}
    await lost.destroy();
    return {ok:true,adapter:adapter.info.description,hashes,worker:true,borrowedBuffers:true,deviceLoss:true};
  } finally {controls?.destroy();worker?.terminate();await first?.destroy();await second?.destroy();buffers.forEach(b=>b.destroy());device.destroy();}
})().catch(error=>({ok:false,error:error.stack}));
