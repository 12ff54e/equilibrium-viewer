import assert from 'node:assert/strict';
import * as viewer from '../src/index.js';
const context = {
    ORBIT_FIELD_COLORS: viewer.FIELD_COLORS,
    ORBIT_FIELD_QUANTITIES: viewer.FIELD_QUANTITIES,
    orbitFieldQuantity: viewer.fieldQuantity,
    orbitFieldInfo: viewer.fieldInfo,
    ORBIT_SURFACE_DEFAULTS: viewer.SURFACE_DEFAULTS,
    ORBIT_ACCURACY_LABELS: viewer.ACCURACY_LABELS,
    orbitAccuracy: viewer.accuracy,
    orbitAccuracyScale: viewer.accuracyScale,
    orbitSectionSegments: viewer.sectionSegments,
    orbitSurfaceGrid: viewer.surfaceGrid,
    orbitCameraSettings: viewer.cameraSettings,
    orbitAxisData: viewer.axisData,
    orbitAxisFrame: viewer.axisFrame,
    orbitCameraFrame: viewer.cameraFrame,
    orbitSurfaceSettings: viewer.surfaceSettings,
    orbitSurfaceColor: viewer.surfaceColor,
    orbitSurfaceLayout: viewer.surfaceLayout,
    orbitFieldData: viewer.fieldData,
    orbitFieldSectionLayout: viewer.fieldSectionLayout,
    sectionLineMode: viewer.sectionLineMode,
    sectionSurfaceSources: viewer.sectionSurfaceSources,
    orbitVolumeGrid: viewer.volumeGrid,
    CumesSectionGeometry: viewer.SectionGeometry,
    CumesCutRenderer: viewer.SectionRenderer,
    CumesOrbitRenderer: viewer.EquilibriumRenderer,
    CumesVolumeRenderer: viewer.VolumeRenderer,
};
const layout = (fourier, settings) => JSON.parse(JSON.stringify(context.orbitSurfaceLayout(fourier, settings)));
const fourier = {ns: 13, surfaces: [0, 1, 4, 8, 12].map(index => ({index, coefficients: [index]}))};
const original = structuredClone(fourier);
const example = layout(fourier);
assert.deepEqual(example.surfaces.map(s => [s.index, s.start, s.end]),
  [[1, 0, 90], [4, 45, 135], [8, 90, 180], [12, 135, 360]]);
assert.equal(example.surfaces.at(-1).fade, 270);
assert.equal(new Set(example.surfaces.map(s => JSON.stringify(s.color))).size, 4);
assert.deepEqual(fourier, original, 'Changing the view must preserve equilibrium data');
const wrapped = layout(fourier, {innerStart: 330, innerStep: 45, outerFade: 500, outerEnd: 555});
assert.deepEqual(wrapped.surfaces.map(s => [s.start, s.end]), [[330,420],[375,465],[420,510],[465,555]]);
assert.equal(wrapped.surfaces.at(-1).fade, 500);
assert.deepEqual(layout(fourier, {innerEnd: 180}), example, 'Retired inner end angles must not override the span');
const shortened = layout(fourier, {outerEnd: 210});
assert.deepEqual(shortened.surfaces.slice(0, -1), example.surfaces.slice(0, -1), 'Outer end edits must preserve the inner patches');
assert.deepEqual([shortened.surfaces.at(-1).end,shortened.surfaces.at(-1).fade], [210,210]);
assert.equal(layout(fourier, {outerEnd: 900}).surfaces.at(-1).end, 495, 'The outer shell can cover at most one turn');
assert.equal(layout(fourier, {count: 1, innerStart: 135, innerStep: 0, outerEnd: 495}).surfaces[0].end, 495,
  'Outer coverage remains independent of a zero increment');
const boundary = layout({ns: 2, surfaces: [{index: 1}]}, {count: 32, outerEnd: 495, outerFade: 405});
assert.deepEqual([boundary.surfaces[0].start,boundary.surfaces[0].end,boundary.surfaces[0].fade], [0,360,360],
  'The actual surface count determines the outer interval and fade');

// Shuffled and sparse radial samples still select nested, distinct surfaces,
// including the LCFS. The magnetic axis is never treated as a surface mesh.
const caps = layout(fourier, {count: 3, showMesh: true, outerEnd: 450, outerFade: 360});
assert.equal(caps.settings.showMesh, true);
assert.deepEqual(caps.surfaces.map(s => [s.source, s.innerSource, s.startFace]),
  [[1, -1, true], [3, 1, true], [4, 3, true]]);
assert.equal(layout(fourier, {count: 3, outerEnd: 450, outerFade: 450}).surfaces.at(-1).startFace, false);
const collapsed = layout(fourier, {innerStep: 0});
assert.deepEqual(collapsed.surfaces.map(s => s.startFace), [false, false, false, true]);
assert.equal(collapsed.surfaces.at(-1).innerSource, -1);
const focus = layout(fourier, {count: 3, focus: 3});
assert.deepEqual(focus.surfaces[1].color, caps.surfaces[1].color);
assert.notDeepEqual(focus.surfaces[2].color, caps.surfaces[2].color);
assert.deepEqual(layout(fourier, {count: 3, focus: 2}).surfaces, layout(fourier, {count: 3}).surfaces);

const shuffled = {ns: 65, surfaces: [64, 0, 32, 1, 16, 48].map(index => ({index}))};
const fullGrid = {ns: 65, surfaces: Array.from({length: 65}, (_, index) => ({index}))};
for (const fixture of [shuffled, fullGrid]) for (const count of [1, 2, 3, 4, 5, 9, 32]) {
  for (const settings of [{}, {innerStart: 30, innerStep: 20, outerFade: 300},
    {innerStart: 330, innerStep: 45.5, outerFade: 405}, {outerFade: 9999},
    {innerStart: 170, innerStep: 180, outerFade: 2}, {innerStep: 0},
    {innerStart: 359, innerStep: 200}, {innerStep: -1}, {outerEnd: 0}, {outerEnd: 9999}]) {
    const view = layout(fixture, {...settings, count}), surfaces = view.surfaces;
    assert.equal(surfaces.length, Math.min(count, fixture.surfaces.length - 1));
    assert.equal(view.settings.innerStep, Math.max(0, Math.min(180, settings.innerStep ?? 45)),
      'The start increment must not shrink as the surface count increases');
    assert.equal(surfaces.at(-1).index, 64);
    assert.equal(new Set(surfaces.map(s => s.source)).size, surfaces.length);
    surfaces.forEach((surface, rank) => {
      assert.equal(fixture.surfaces[surface.source].index, surface.index);
      assert.ok(surface.index > 0);
      assert.ok(surface.start >= 0 && surface.start <= surface.end);
      assert.ok(surface.end <= surface.start + 360);
      assert.ok(surface.color.every(v => v >= 0 && v <= 1));
      if (rank) {
        assert.ok(surface.index > surfaces[rank - 1].index);
        assert.ok(Math.abs(surface.start - surfaces[rank - 1].start - view.settings.innerStep) < 1e-12);
      }
      if (surface.outer) {
        assert.equal(surface.end, Math.max(surface.start, Math.min(surface.start + 360, settings.outerEnd ?? 360)));
        assert.ok(surface.fade >= surface.start && surface.fade <= surface.end);
      } else {
        assert.equal(surface.end - surface.start, 2 * view.settings.innerStep);
        assert.equal(surface.fade, surface.end, 'Interior surfaces stay opaque');
      }
    });
  }
}
assert.equal(layout({ns: 2, surfaces: [{index: 1}]}).surfaces.length, 1);
assert.equal(layout({ns: 2, surfaces: [{index: 0}]}).surfaces.length, 0);
assert.equal(layout(null).surfaces.length, 0);
assert.deepEqual(layout(fourier, {innerStart: NaN, innerStep: Infinity, outerFade: 'bad', outerEnd: NaN}), example);
assert.equal(layout(fourier, {style: 'wireframe'}).settings.style, 'wireframe');
assert.equal(layout(fourier, {style: 'volume'}).settings.style, 'volume');
assert.equal(layout(fourier, {style: 'contour'}).settings.style, 'contour');
assert.equal(layout(fourier, {contourLevel:-.2}).settings.contourLevel,0);
assert.equal(layout(fourier, {contourLevel:2}).settings.contourLevel,1);
assert.equal(layout(fourier, {contourLevel:NaN}).settings.contourLevel,.5);
assert.equal(layout(fourier, {contourReverse:true,volumeReverse:false}).settings.contourReverse,true);
for(const key of ['fieldAccuracy','contourAccuracy']) {
  assert.equal(layout(fourier).settings[key],2);
  assert.equal(layout(fourier,{[key]:NaN}).settings[key],2);
  assert.equal(layout(fourier,{[key]:0}).settings[key],1);
  assert.equal(layout(fourier,{[key]:100}).settings[key],3);
}
assert.equal(layout(fourier, {density:-1}).settings.density,0);
assert.equal(layout(fourier, {density:20,contrast:0}).settings.contrast,.25);
assert.equal(layout(fourier, {density:20}).settings.density,8);
assert.equal(layout(fourier, {style: 'unknown'}).settings.style, 'surfaces');

const fieldFourier = {...fourier, fieldGrid: {ntheta: 4, nzeta: 1},
  surfaces: fourier.surfaces.map(surface => ({...surface,
    bmag: [1,2,3,4].map(v => v + surface.index), gradb: [.1,.2,.3,.4]}))};
const fieldOriginal = structuredClone(fieldFourier);
const fieldView = layout(fieldFourier, {style:'field',surface:.63,quantity:'gradb',count:4,innerStep:0,outerEnd:0});
assert.equal(fieldView.surfaces.length, 1);
assert.equal(fieldView.surfaces[0].index, 8);
assert.deepEqual([fieldView.surfaces[0].start,fieldView.surfaces[0].end,fieldView.surfaces[0].fade], [0,360,360]);
assert.equal(fieldView.settings.count, 4, 'Single-surface mode must preserve the cutaway surface count');
assert.equal(fieldView.settings.surface, 8/12);
assert.deepEqual(fieldView.field, {quantity:'gradb',range:[.1,.4]});
assert.deepEqual(layout(fieldFourier,{style:'field',surface:0}).field.range,[2,5]);
assert.equal(layout(fieldFourier,{style:'field',surface:0}).surfaces[0].index,1,'Exclude the magnetic axis');
assert.equal(layout(fieldFourier,{style:'field',surface:1}).surfaces[0].index,12);
assert.equal(layout(fourier,{style:'field'}).field,null,'Geometry-only inputs must not invent field data');
for (const invalidate of [
  f => f.surfaces[1].bmag.pop(), f => f.surfaces[1].gradb[0] = NaN,
  f => f.surfaces[1].bmag[0] = -1, f => f.fieldGrid.nzeta = 0,
  f => f.surfaces[1].gradb[0] = 1e100
]) {
  const invalid = structuredClone(fieldFourier); invalidate(invalid);
  assert.equal(layout(invalid,{style:'field'}).field,null);
}
const constant = structuredClone(fieldFourier);constant.surfaces.at(-1).bmag.fill(2);
assert.deepEqual(layout(constant,{style:'field'}).field.range,[2,2],'Constant fields keep a finite, degenerate range');
assert.deepEqual(fieldFourier,fieldOriginal,'Field views must preserve equilibrium data');
const section = (fourier, quantity) => JSON.parse(JSON.stringify(context.orbitFieldSectionLayout(fourier, quantity)));
const sectionFourier = {...fieldFourier, surfaces: [4,0,2,1,3].map(source => fieldFourier.surfaces[source])};
const cut = section(sectionFourier);
assert.deepEqual(cut.surfaces.map(s => s.index), [1,4,8,12]);
assert.deepEqual(cut.strips, [3,2,2,4,4,0], 'Sparse shuffled rings must use the original scalar-buffer indices');
assert.deepEqual(cut.range, [2,16], 'Section scale must include every radial ring and angular sample');
assert.equal(cut.inner, 1/12);
assert.deepEqual(section(sectionFourier,'gradb').range,[.1,.4]);
assert.equal(section(fourier).range,null);
assert.equal(section({...fieldFourier,surfaces:[fieldFourier.surfaces.at(-1)]}).range,null,'One ring cannot bound a sampled area');
assert.deepEqual(section({...fieldFourier,surfaces:[fieldFourier.surfaces[0]]}).strips,[],'Never draw the zero axis row');
assert.equal(section({...fieldFourier,surfaces:[fieldFourier.surfaces[1],fieldFourier.surfaces[1]]}).range,null);
const constantSection=structuredClone(fieldFourier);constantSection.surfaces.forEach(s=>s.bmag.fill(2));
assert.deepEqual(section(constantSection).range,[2,2]);
assert.deepEqual(fieldFourier,fieldOriginal,'Section layout must preserve equilibrium data');

// The log gradient is derived from the two uploaded f32 scalars. A singular
// sample disables only this quantity, without joining strips across that row.
const logField=structuredClone(fieldFourier);
logField.surfaces.forEach(s=>{s.bmag=[2,4,8,16];s.gradb=[4,4,4,4];});
assert.deepEqual(layout(logField,{style:'field',quantity:'gradlnb'}).field,
  {quantity:'gradlnb',range:[.25,2]});
assert.deepEqual(section(logField,'gradlnb').range,[.25,2]);
assert.equal(context.orbitFieldInfo('gradlnb').unit,'m⁻¹');
const constantLog=structuredClone(logField);
constantLog.surfaces.forEach(s=>{s.bmag.fill(2);s.gradb.fill(.5);});
assert.deepEqual(section(constantLog,'gradlnb').range,[.25,.25]);
for(const [b,g] of [[0,4],[1e-50,1e-50],[1e-30,1e30]]) {
  const singular=structuredClone(logField);
  singular.surfaces[2].bmag[0]=b;singular.surfaces[2].gradb[0]=g;
  assert.equal(layout(singular,{style:'field',quantity:'gradlnb',surface:4/12}).field,null);
  assert.deepEqual(layout(singular,{style:'field',quantity:'gradlnb',surface:1}).field.range,[.25,2]);
  const logSection=section(singular,'gradlnb');
  assert.equal(logSection.range,null);assert.deepEqual(logSection.strips,[]);
  assert(section(singular,'bmag').range&&section(singular,'gradb').range,
    'A singular log gradient must leave the original quantities available');
}

const dense={ns:99,surfaces:Array.from({length:99},(_,index)=>({index})).reverse()};
const lines=context.sectionSurfaceSources(dense);
assert.equal(lines.length,12);
assert.equal(new Set(lines).size,12);
assert.equal(dense.surfaces[lines.at(-1)].index,98,'The reduced overlay retains the LCFS');
assert(lines.every(source=>dense.surfaces[source].index>0),'The magnetic axis is not a closed contour');
assert.deepEqual(Array.from(context.sectionSurfaceSources({surfaces:[{index:4}]})),[0]);
assert.deepEqual(Array.from(context.sectionSurfaceSources({surfaces:[]})),[]);

const resident = {...fieldFourier,resident:{axisEstimate:true,ranges:fieldFourier.surfaces.map(s=>({bmag:[0,5+s.index],gradb:[0,.4]}))}};
assert.deepEqual(section(resident).surfaces.map(s=>s.index),[0,1,4,8,12]);
assert.equal(section(resident).inner,0,'A valid live axis estimate fills the core');
resident.resident.axisEstimate=false;
assert.equal(section(resident).inner,1/12,'Invalid axis estimates leave the core uncolored');

// Axis motion uses the physical m=0 families, with a separate orbit/look pose.
const frame=(f,camera)=>JSON.parse(JSON.stringify(context.orbitAxisFrame(f,camera)));
const circle={mpol:3,ntor:0,nfp:1,ns:3,lasym:true,surfaces:[{index:0,coefficients:Array(36).fill(0)}]};
circle.surfaces[0].coefficients[0]=3;circle.surfaces[0].coefficients[7*3]=.2;
circle.surfaces[0].coefficients[1]=100; // Higher m must not displace the axis.
const origin=frame(circle,{angle:0});
for(const [key,expected] of Object.entries({eye:[3,0,.2],forward:[0,1,0],right:[1,0,0],up:[0,0,1]}))
  assert(origin[key].every((v,i)=>Math.abs(v-expected[i])<1e-10),key);
assert.deepEqual(frame(circle,{angle:360}),origin,'The full camera pose must close after a full turn');
assert(frame(circle,{angle:90}).eye.every((v,i)=>Math.abs(v-[0,3,.2][i])<1e-10));
const axis={...circle,ntor:2,nfp:3,surfaces:[{index:2,coefficients:Array(108).fill(0)},{index:0,coefficients:Array(108).fill(0)}]};
const c=axis.surfaces[1].coefficients;
c[0]=3;c[1]=.12;c[9*9+2]=.07;c[4*9+1]=.2;c[7*9]=-.1;c[7*9+2]=.03;
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
for(const angle of [0,21,90,120,251,360]) {
  const phi=angle*Math.PI/180,r=3+.12*Math.cos(3*phi)+.07*Math.sin(6*phi),z=-.1+.2*Math.sin(3*phi)+.03*Math.cos(6*phi);
  const dr=-.36*Math.sin(3*phi)+.42*Math.cos(6*phi),dz=.6*Math.cos(3*phi)-.18*Math.sin(6*phi);
  const tangent=[dr*Math.cos(phi)-r*Math.sin(phi),dr*Math.sin(phi)+r*Math.cos(phi),dz],length=Math.hypot(...tangent),actual=frame(axis,{angle});
  assert(actual.eye.every((v,i)=>Math.abs(v-[r*Math.cos(phi),r*Math.sin(phi),z][i])<1e-10));
  assert(actual.forward.every((v,i)=>Math.abs(v-tangent[i]/length)<1e-8),'Axis tangent must follow the independent physical harmonics');
  for(const pose of [actual,frame(axis,{angle,yaw:.7,pitch:-.8})]) {
    for(const key of ['right','up','forward'])assert(Math.abs(dot(pose[key],pose[key])-1)<1e-10);
    assert(Math.abs(dot(pose.right,pose.up))<1e-10&&Math.abs(dot(pose.forward,pose.up))<1e-10&&Math.abs(dot(pose.right,pose.forward))<1e-10);
  }
}
assert.notDeepEqual(frame(axis,{angle:120}).eye,frame(axis,{angle:0}).eye,'One field period still moves around the physical torus');
assert.equal(frame({...circle,surfaces:[{...circle.surfaces[0],index:1}]},{}),null,'Never infer an axis from the boundary');
assert.equal(frame({...circle,surfaces:[{index:0,coefficients:Array(36).fill(0)}]},{}),null,'Reject a degenerate zero-radius axis');

// Section cameras follow physical toroidal angles, including across a field
// period and the full-turn seam, and aim at the axis crossing of the plane.
const sectionFrame=(fourier,angle,offset=30)=>JSON.parse(JSON.stringify(context.orbitCameraFrame({fourier,
  camera:{mode:'axis',angle:77,sectionOffset:offset},fieldSection:{phi:angle*Math.PI/180}})));
const axisPoint=angle=>{const p=angle*Math.PI/180,r=3+.12*Math.cos(3*p)+.07*Math.sin(6*p);
  return [r*Math.cos(p),r*Math.sin(p),-.1+.2*Math.sin(3*p)+.03*Math.cos(6*p)];};
for(const angle of [0,21,120,359,360])for(const offset of [1,30,72.25,179]) {
  const pose=sectionFrame(axis,angle,offset),eye=axisPoint(angle-offset),target=axisPoint(angle);
  const direction=target.map((v,i)=>v-eye[i]),length=Math.hypot(...direction);
  assert(pose.eye.every((v,i)=>Math.abs(v-eye[i])<1e-12),'Section offset must use the physical axis position');
  assert(pose.forward.every((v,i)=>Math.abs(v-direction[i]/length)<1e-12),'Section target must lie at the center of the camera');
  for(const key of ['right','up','forward'])assert(Math.abs(dot(pose[key],pose[key])-1)<1e-12);
  assert(Math.abs(dot(pose.right,pose.up))<1e-12&&Math.abs(dot(pose.forward,pose.up))<1e-12);
}
assert.equal(context.orbitCameraSettings().sectionOffset,30);
assert.equal(context.orbitCameraSettings({sectionOffset:0}).sectionOffset,1);
assert.equal(context.orbitCameraSettings({sectionOffset:180}).sectionOffset,179);
assert.equal(context.orbitCameraFrame({fourier:axis,camera:{mode:'axis'},fieldSection:{phi:0},inset:true}),null);
const invalidTarget=structuredClone(axis);invalidTarget.surfaces[1].coefficients[0]=.05;
assert.equal(sectionFrame(invalidTarget,60),null,'An invalid target must fall back even when the eye is valid');

// Volume validation covers every published row even though its context mesh
// contains only the LCFS. Reject malformed interior geometry before allocation.
const Volume=context.CumesVolumeRenderer,volumeDevice={limits:{maxComputeWorkgroupsPerDimension:65535,
  maxTextureArrayLayers:256,maxTextureDimension2D:8192,maxStorageBufferBindingSize:134217728},createBuffer(){throw Error('unexpected allocation');}};
const volumeFourier={...fieldFourier,mpol:2,ntor:0,nfp:1,
  surfaces:fieldFourier.surfaces.map(s=>({...s,coefficients:[3,1,0,1,0,0,0,0,0,0,0,0]}))};
for(const value of [NaN,Infinity,1e100]) {
  const invalid=structuredClone(volumeFourier);invalid.surfaces[1].coefficients[0]=value;
  assert.throws(()=>new Volume({device:volumeDevice}).setSource(invalid,{}),/Invalid volume surface coefficients/);
}
const shortRow=structuredClone(volumeFourier);shortRow.surfaces[1].coefficients.pop();
assert.throws(()=>new Volume({device:volumeDevice}).setSource(shortRow,{}),/Invalid volume surface coefficients/);
assert.throws(()=>new Volume({device:{...volumeDevice,limits:{...volumeDevice.limits,maxStorageBufferBindingSize:16}}}).setSource(volumeFourier,{}),/exceeds GPU limits/);

// Refinement must fit vertex storage, dispatches and the atlas memory budget,
// including dense portable radial grids and deliberately small adapter limits.
for(const contour of [false,true])for(const rows of [5,99,257])for(const accuracy of [1,2,3])for(const bytes of [2**20,2**27]) {
  const f={...volumeFourier,mpol:16,ntor:12,nfp:5,fieldGrid:{ntheta:64,nzeta:64},surfaces:Array(rows).fill({})};
  const limits={...volumeDevice.limits,maxBufferSize:bytes,maxStorageBufferBindingSize:bytes};
  const mesh=context.orbitSurfaceGrid(f,accuracy,limits),vertices=(mesh.thetaSegments+1)*(mesh.phiSegments+1);
  assert(vertices*rows*16<=bytes);assert(mesh.thetaSegments*mesh.phiSegments*24<=bytes);
  assert(Math.ceil(vertices/64)<=limits.maxComputeWorkgroupsPerDimension);
  const atlas=context.orbitVolumeGrid(f,accuracy,limits,contour);
  assert(atlas.theta>=8&&atlas.phi>=1);assert(rows*(atlas.theta+1)*atlas.phi*8<=bytes);
  assert(atlas.size*atlas.size*atlas.phi*(contour?16:8)<=256*1024*1024);assert(atlas.phi<=limits.maxTextureArrayLayers);
}
for(const contour of [false,true])for(const rows of [99,257,1025])for(const bytes of [2**20,2**27])for(const layers of [32,256])for(const size of [128,8192]) {
  const f={...volumeFourier,mpol:16,ntor:12,fieldGrid:{ntheta:64,nzeta:64},surfaces:Array(rows).fill({})};
  const limits={...volumeDevice.limits,maxTextureArrayLayers:layers,maxTextureDimension2D:size,maxStorageBufferBindingSize:bytes};
  const grids=[1,2,3].map(accuracy=>context.orbitVolumeGrid(f,accuracy,limits,contour));
  grids.forEach((grid,i)=>{
    assert((grid.theta+1)*grid.phi*rows*8<=bytes);
    assert(grid.size*grid.size*grid.phi*(contour?16:8)<=256*1024*1024);
    assert(grid.size<=size&&grid.phi<=layers);
    if(i)for(const key of ['size','theta','phi'])assert(grid[key]>=grids[i-1][key],`Refinement must not reduce ${key} to fit the buffer`);
  });
}

// The worker supplies a palette and a complete theme/mode key with its
// OffscreenCanvas. Exercise the actual draw path: it must submit a frame without
// consulting a document, including when the cached palette is reused.
const Orbit = context.CumesOrbitRenderer;
function themeRenderer(canvas) {
  const frames = [];
  let submissions = 0;
  const pass = {setBindGroup(){},setPipeline(){},end(){}};
  const device = {limits:{maxTextureDimension2D:4096},
    createCommandEncoder(){return {beginRenderPass(){return pass;},finish(){return {};}};},
    queue:{writeBuffer(_buffer,_offset,data){frames.push(Array.from(data));},submit(){++submissions;}}};
  const renderer = new Orbit(canvas,device,false);
  // Geometry setup and texture allocation are independent of palette selection.
  renderer.fourier = fourier;renderer.meshAccuracy = 2;
  renderer.surfaceLayout = {settings:{style:'wireframe'},surfaces:[]};
  renderer.setSurfaceView = () => {};
  renderer.resize = (width,height) => {canvas.width=width;canvas.height=height;};
  renderer.context = {getCurrentTexture(){return {createView(){return {};}};}};
  const draw = state => {
    assert.equal(renderer.draw({fourier,surfaceView:{style:'wireframe'},
      viewport:{width:640,height:480,dpr:1},yaw:0,pitch:0,zoom:1,...state}),true);
    assert.equal(submissions,frames.length,'The real draw path must upload and submit each camera frame');
    return [8,12,16,20].flatMap(offset=>frames.at(-1).slice(offset,offset+3));
  };
  return {renderer,draw};
}
const lightPalette = ['#123456','#abcdef','#765432','#fedcba'];
const darkPalette = ['#a1b2c3','#456789','#c3b2a1','#987654'];
const alternatePalette = ['#102030','#405060','#708090','#a0b0c0'];
const cameraColors = palette => palette.flatMap(hex => [1,3,5].map(start =>
  Math.fround(parseInt(hex.slice(start,start+2),16)/255)));
const offscreenCanvas = {width:0,height:0};
assert.equal('ownerDocument' in offscreenCanvas,false);
const offscreen = themeRenderer(offscreenCanvas);
assert.deepEqual(offscreen.draw({theme:'default/light',palette:lightPalette}),cameraColors(lightPalette));
assert.deepEqual(offscreen.draw({theme:'default/light',palette:lightPalette}),cameraColors(lightPalette),
  'An unchanged worker key must reuse colors without DOM style access');
assert.deepEqual(offscreen.draw({theme:'default/dark',palette:darkPalette}),cameraColors(darkPalette),
  'Changing the worker mode key must refresh camera colors');

const dataset = {theme:'default',mode:'light'};
const mainThread = themeRenderer({width:0,height:0,ownerDocument:{documentElement:{dataset}}});
assert.deepEqual(mainThread.draw({palette:lightPalette}),cameraColors(lightPalette));
assert.equal(mainThread.renderer.theme,lightPalette.join(':'));
assert.deepEqual(mainThread.draw({palette:lightPalette}),cameraColors(lightPalette));
dataset.mode = 'dark';
assert.deepEqual(mainThread.draw({palette:darkPalette}),cameraColors(darkPalette),
  'Explicit palette changes must update camera colors');
assert.equal(mainThread.renderer.theme,darkPalette.join(':'));
dataset.theme = 'alternate';
assert.deepEqual(mainThread.draw({palette:alternatePalette}),cameraColors(alternatePalette),
  'The adapter supplies alternate theme colors');
assert.equal(mainThread.renderer.theme,alternatePalette.join(':'));
