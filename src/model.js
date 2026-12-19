import {fourierPoint} from './geometry.js';

const ORBIT_FIELD_COLORS = [
  [.267004,.004874,.329415], [.278826,.175490,.483397], [.229739,.322361,.545706],
  [.172719,.448791,.557885], [.127568,.566949,.550556], [.157851,.683765,.501686],
  [.369214,.788888,.382914], [.678489,.863742,.189503], [.993248,.906157,.143936]
];
const ORBIT_FIELD_QUANTITIES = Object.freeze({
  bmag:{index:0,label:'|B|',unit:'T',description:'Field strength'},
  gradb:{index:1,label:'|∇|B||',unit:'T/m',description:'Gradient magnitude'},
  gradlnb:{index:2,label:'|∇ln|B||',unit:'m⁻¹',description:'Logarithmic gradient magnitude'}
});
function orbitFieldQuantity(value) { return Object.hasOwn(ORBIT_FIELD_QUANTITIES,value)?value:'bmag'; }
function orbitFieldInfo(value) { return ORBIT_FIELD_QUANTITIES[orbitFieldQuantity(value)]; }

const ORBIT_SURFACE_DEFAULTS = Object.freeze({style: 'surfaces', showMesh: false, focus: -1, count: 4, quantity: 'bmag', surface: 1, density: 2, contrast: 1.5, volumeColor: 'field',
  volumeReverse: true, contourLevel: .5, contourReverse: false, contourAccuracy: 2, fieldReverse: false, fieldContours: false, fieldAccuracy: 2,
  innerStart: 0, innerStep: 45, outerFade: 270, outerEnd: 360});

const ORBIT_ACCURACY_LABELS = ['Fast', 'Standard', 'Fine'];
function orbitAccuracy(value) { return Number.isFinite(value)?Math.max(1,Math.min(3,Math.round(value))):2; }
function orbitAccuracyScale(value) { return 2**(orbitAccuracy(value)-2); }
function orbitSectionSegments(accuracy) { return 160*orbitAccuracyScale(accuracy); }
function orbitSurfaceGrid(f,accuracy=2,limits={}) {
  const scale=orbitAccuracyScale(accuracy);
  let thetaSegments=Math.round(scale*Math.min(192,Math.max(64,12*f.mpol)));
  let phiSegments=Math.round(scale*(f.ntor?Math.min(512,Math.max(128,f.nfp*f.ntor*24)):128));
  // Bound both vertex storage and triangle indices before allocating or dispatching.
  const bytes=Math.min(limits.maxStorageBufferBindingSize??Infinity,limits.maxBufferSize??Infinity);
  const budget=Math.min(bytes/(16*f.surfaces.length),bytes/24,(limits.maxComputeWorkgroupsPerDimension??Infinity)*64);
  const ratio=Math.min(1,Math.sqrt(budget/((thetaSegments+1)*(phiSegments+1))));
  if(ratio<1){thetaSegments=Math.floor((thetaSegments+1)*ratio)-1;phiSegments=Math.floor((phiSegments+1)*ratio)-1;}
  if(thetaSegments<8||phiSegments<8)throw Error('3D geometry exceeds the GPU buffer limit');
  return {thetaSegments,phiSegments};
}

function orbitCameraSettings(value = {}) {
  const settings={mode:value?.mode==='axis'?'axis':'orbit',angle:0,sectionOffset:30,yaw:0,pitch:0,zoom:1};
  for(const key of ['angle','sectionOffset','yaw','pitch','zoom'])if(Number.isFinite(value?.[key]))settings[key]=value[key];
  settings.angle=Math.max(0,Math.min(360,settings.angle));
  settings.sectionOffset=Math.max(1,Math.min(179,settings.sectionOffset));
  settings.pitch=Math.max(-1.35,Math.min(1.35,settings.pitch));
  settings.zoom=Math.max(.45,Math.min(3,settings.zoom));
  return settings;
}

const orbitAxisCache=new WeakMap();
function orbitAxisData(fourier) {
  if(!fourier)return null;
  if(orbitAxisCache.has(fourier))return orbitAxisCache.get(fourier);
  const {mpol,ntor,nfp}=fourier,axis=fourier.surfaces?.find(s=>s.index===0),components=fourier.lasym?12:6;
  let result=null;
  if([mpol,ntor,nfp].every(Number.isInteger)&&mpol>0&&ntor>=0&&nfp>0&&mpol*(ntor+1)<=4096&&
     axis?.coefficients?.length===components*mpol*(ntor+1)) {
    const coefficients=new Float64Array(components*(ntor+1));
    // The axis is the poloidal mean. Keep the original family stride when
    // extracting m=0; higher-m rows can contain solver derivative aids.
    for(let family=0;family<components;family++) {
      const base=family*mpol*(ntor+1);
      coefficients.set(axis.coefficients.slice(base,base+ntor+1),family*(ntor+1));
    }
    if(coefficients.every(Number.isFinite))result={fourier:{mpol:1,ntor,nfp,lasym:!!fourier.lasym},coefficients};
  }
  orbitAxisCache.set(fourier,result);return result;
}

function orbitAxisFrame(fourier,value,sectionPhi=null) {
  const axis=orbitAxisData(fourier);if(!axis)return null;
  const settings=orbitCameraSettings(value),following=sectionPhi!==null;
  if(following&&!Number.isFinite(sectionPhi))return null;
  const angle=following?((sectionPhi*180/Math.PI-settings.sectionOffset)%360+360)%360:settings.angle%360,phi=angle*Math.PI/180;
  const point=angle=>{const [r,z]=fourierPoint(axis.fourier,axis.coefficients,0,angle);
    return Number.isFinite(r)&&r>0&&Number.isFinite(z)?[r*Math.cos(angle),r*Math.sin(angle),z]:null;};
  const eye=point(phi);if(!eye)return null;
  let direction;
  if(following) {
    const target=point(sectionPhi%(2*Math.PI));if(!target)return null;
    direction=target.map((v,i)=>v-eye[i]);
  } else {
    const step=1e-4/Math.max(1,fourier.ntor*fourier.nfp),before=point(phi-step),after=point(phi+step);
    if(!before||!after)return null;
    direction=after.map((v,i)=>v-before[i]);
  }
  const unit=v=>{const length=Math.hypot(...v);return Number.isFinite(length)&&length>1e-12?v.map(x=>x/length):null;};
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const forward=unit(direction);if(!forward)return null;
  const horizontal=unit(cross(forward,[0,0,1]));if(!horizontal)return null;
  const vertical=cross(horizontal,forward),cy=Math.cos(settings.yaw),sy=Math.sin(settings.yaw),cp=Math.cos(settings.pitch),sp=Math.sin(settings.pitch);
  const heading=forward.map((v,i)=>cy*v+sy*horizontal[i]);
  return {eye,right:horizontal.map((v,i)=>cy*v-sy*forward[i]),up:vertical.map((v,i)=>cp*v+sp*heading[i]),
    forward:heading.map((v,i)=>cp*v-sp*vertical[i]),zoom:settings.zoom};
}

function orbitCameraFrame(state) {
  return state?.camera?.mode==='axis'&&!state.inset?
    orbitAxisFrame(state.fourier,state.camera,state.fieldSection?state.fieldSection.phi:null):null;
}

function orbitSurfaceSettings(value = {}) {
  const settings = {...ORBIT_SURFACE_DEFAULTS};
  for (const key of Object.keys(settings)) if (Number.isFinite(value?.[key])) settings[key] = value[key];
  settings.style = ['wireframe', 'field', 'volume', 'contour'].includes(value?.style) ? value.style : 'surfaces';
  settings.showMesh = value?.showMesh === true;
  settings.focus = Number.isInteger(value?.focus) && value.focus >= 0 ? value.focus : -1;
  settings.quantity = orbitFieldQuantity(value?.quantity);
  settings.volumeColor = value?.volumeColor === 'none' ? 'none' : 'field';
  settings.volumeReverse = typeof value?.volumeReverse === 'boolean' ? value.volumeReverse : true;
  settings.contourReverse = value?.contourReverse === true;
  settings.contourLevel = Math.max(0,Math.min(1,settings.contourLevel));
  settings.contourAccuracy = orbitAccuracy(settings.contourAccuracy);
  settings.fieldAccuracy = orbitAccuracy(settings.fieldAccuracy);
  settings.fieldReverse = value?.fieldReverse === true;
  settings.fieldContours = value?.fieldContours === true;
  settings.surface = Math.max(0, Math.min(1, settings.surface));
  settings.density = Math.max(0, Math.min(8, settings.density));
  settings.contrast = Math.max(.25, Math.min(4, settings.contrast));
  settings.count = Math.max(1, Math.min(32, Math.round(settings.count)));
  settings.innerStart = Math.max(0, Math.min(359, settings.innerStart));
  settings.innerStep = Math.max(0, Math.min(180, settings.innerStep));
  settings.outerFade = Math.max(settings.innerStart, settings.outerFade);
  settings.outerEnd = Math.max(0, settings.outerEnd);
  return settings;
}

function orbitSurfaceColor(rank, count) {
  // Gold through rose and violet to cyan, ordered from the core to the LCFS.
  const hue = (35 - 205 * (count > 1 ? rank / (count - 1) : 1) + 360) % 360 / 60;
  const c = .72, x = c * (1 - Math.abs(hue % 2 - 1)), m = .16;
  const rgb = [[c,x,0],[x,c,0],[0,c,x],[0,x,c],[x,0,c],[c,0,x]][Math.floor(hue)];
  return rgb.map(v => v + m);
}

function orbitSurfaceLayout(fourier, value) {
  const settings = orbitSurfaceSettings(value);
  const available = (fourier?.surfaces || []).map((surface, source) => ({...surface, source}))
    .filter(surface => surface.index > 0).sort((a, b) => a.index - b.index);
  if (settings.style === 'field') {
    const selected = available.reduce((best, surface) =>
      !best || Math.abs(surface.index / (fourier.ns - 1) - settings.surface) <
               Math.abs(best.index / (fourier.ns - 1) - settings.surface) ? surface : best, null);
    const field = orbitFieldData(fourier);
    const range=selected&&field?.ranges[selected.source][settings.quantity];
    if (selected) settings.surface = selected.index / (fourier.ns - 1);
    return {settings, available: available.length, field: range ? {
      quantity: settings.quantity, range
    } : null, surfaces: selected ? [{source: selected.source, index: selected.index, outer: false,
      color: [.55,.59,.62], start: 0, end: 360, fade: 360}] : []};
  }
  const count = Math.min(settings.count, available.length);
  const span = 2 * settings.innerStep;
  const outerStart = settings.innerStart + Math.max(0, count - 1) * settings.innerStep;
  settings.outerEnd = Math.max(outerStart, Math.min(outerStart + 360, settings.outerEnd));
  settings.outerFade = Math.max(outerStart, Math.min(settings.outerEnd, settings.outerFade));
  let innerSource = -1;
  const surfaces = Array.from({length: count}, (_, rank) => {
    const surface = available[count === 1 ? available.length - 1 : Math.round(rank * (available.length - 1) / (count - 1))];
    const outer = rank === count - 1;
    const start = settings.innerStart + rank * settings.innerStep, end = outer ? settings.outerEnd : start + span;
    const fade = outer ? settings.outerFade : end;
    // A full turn with a fading tail still has an exposed starting face.
    // A zero-length strip supplies neither a face nor the next face's inner edge.
    const startFace = end > start && (end < start + 360 || fade < end);
    const layer = {source: surface.source, index: surface.index, outer, color: orbitSurfaceColor(rank, count),
      start, end, fade, startFace, innerSource};
    if (end > start) innerSource = surface.source;
    return layer;
  });
  if (settings.style === 'surfaces' && surfaces.some(s => s.source === settings.focus)) {
    for (const layer of surfaces) if (layer.source !== settings.focus)
      layer.color = layer.color.map((v, i) => .23 * v + [.15, .18, .17][i]);
  }
  return {settings, surfaces, available: available.length};
}

const orbitFieldCache = new WeakMap();
function orbitFieldData(fourier) {
  if (!fourier?.fieldGrid) return null;
  if (fourier.resident) return {...fourier.fieldGrid, points: fourier.fieldGrid.ntheta * fourier.fieldGrid.nzeta, ranges: fourier.resident.ranges};
  if (orbitFieldCache.has(fourier)) return orbitFieldCache.get(fourier);
  const {ntheta, nzeta} = fourier.fieldGrid;
  let result = null;
  if ([ntheta, nzeta].every(v => Number.isInteger(v) && v > 0) && ntheta * nzeta <= 1048576) {
    const points = ntheta * nzeta, ranges = [];
    let valid = true;
    for (const surface of fourier.surfaces || []) {
      const range = {}; ranges.push(range);
      if (surface.index === 0) continue;
      for (const key of ['bmag', 'gradb']) {
        const values = surface[key];
        if (!values || values.length !== points) { valid = false; break; }
        let min = Infinity, max = -Infinity;
        for (const value of values) {
          if (!Number.isFinite(value) || value < 0 || !Number.isFinite(Math.fround(value))) { valid = false; break; }
          min = Math.min(min, value); max = Math.max(max, value);
        }
        range[key] = [min, max];
      }
      if(valid) {
        let min=Infinity,max=-Infinity;
        for(let p=0;p<points;p++) {
          const b=Math.fround(surface.bmag[p]),ratio=Math.fround(Math.fround(surface.gradb[p])/b);
          if(!(b>0)||!Number.isFinite(ratio)){min=Infinity;break;}
          min=Math.min(min,ratio);max=Math.max(max,ratio);
        }
        range.gradlnb=Number.isFinite(min)?[min,max]:null;
      }
    }
    if (valid && ranges.length) result = {ntheta, nzeta, points, ranges};
  }
  // Equilibrium payloads are immutable; inspect samples once per new result.
  orbitFieldCache.set(fourier, result);
  return result;
}

function orbitFieldSectionLayout(fourier, quantity = 'bmag', reverse = false, contours = false, accuracy = 2) {
  quantity = orbitFieldQuantity(quantity);
  const surfaces = (fourier?.surfaces || []).map(({index}, source) => ({index, source}))
    .filter(surface => surface.index > 0 || fourier?.resident?.axisEstimate && surface.index === 0).sort((a, b) => a.index - b.index);
  const field = orbitFieldData(fourier);
  // There must be two distinct rings to bound a sampled area. Include the
  // axis only when the live display has supplied a valid estimate there.
  const valid = field && surfaces.length >= 2 && Number.isInteger(fourier.ns) && fourier.ns >= 2 &&
    surfaces.every((s, i) => Number.isInteger(s.index) && s.index < fourier.ns && (!i || s.index > surfaces[i - 1].index) &&
      field.ranges[s.source]?.[quantity]);
  const range = valid ? [Math.min(...surfaces.map(s => field.ranges[s.source][quantity][0])),
    Math.max(...surfaces.map(s => field.ranges[s.source][quantity][1]))] : null;
  return {quantity, reverse: reverse === true, contours: contours === true, accuracy:orbitAccuracy(accuracy), surfaces, range, inner: valid ? surfaces[0].index / (fourier.ns - 1) : null,
    strips: valid ? surfaces.slice(1).flatMap((s, i) => [surfaces[i].source, s.source]) : []};
}

function sectionLineMode(value, contours) {
  if(value==null&&typeof contours==='boolean')return contours?'contours':'none';
  return ['contours','none'].includes(value)?value:'flux';
}

// Thin the line overlay only. The color fill still uses every radial sample.
function sectionSurfaceSources(fourier, count = 12) {
  const surfaces=(fourier?.surfaces || []).map(({index},source)=>({index,source}))
    .filter(s=>s.index>0).sort((a,b)=>a.index-b.index)
    .filter((s,i,all)=>!i || s.index!==all[i-1].index);
  const n=Math.min(count,surfaces.length);
  return Array.from({length:n},(_,i)=>surfaces[n===1?surfaces.length-1:Math.round(i*(surfaces.length-1)/(n-1))].source);
}


export {ORBIT_FIELD_COLORS, ORBIT_FIELD_QUANTITIES, orbitFieldQuantity, orbitFieldInfo, ORBIT_SURFACE_DEFAULTS, ORBIT_ACCURACY_LABELS, orbitAccuracy, orbitAccuracyScale, orbitSectionSegments, orbitSurfaceGrid, orbitCameraSettings, orbitAxisData, orbitAxisFrame, orbitCameraFrame, orbitSurfaceSettings, orbitSurfaceColor, orbitSurfaceLayout, orbitFieldData, orbitFieldSectionLayout, sectionLineMode, sectionSurfaceSources};
