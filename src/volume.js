import {orbitFieldInfo, orbitAccuracy, orbitAccuracyScale, orbitFieldSectionLayout} from './model.js';
import {ORBIT_CAMERA_SHADER, ORBIT_FOURIER_SHADER, ORBIT_MESH_PARAMETERS, ORBIT_FIELD_COLOR_SHADER, ORBIT_FIELD_SHADER, ORBIT_FULLSCREEN_SHADER} from './shaders.js';

// Resample the published radial strips into an R-Z atlas for one field period.
// All scalar quantities, coverage, bounds, and ray integration stay on the GPU.
const VOLUME_PARAMETERS = `
struct Volume { ranges:vec4f, grid:vec4u, style:vec4f,
                logarithmic:vec2f, has_logarithmic:f32, reverse_color:f32, contour:vec4f }
`;

const VOLUME_GEOMETRY_SHADER = ORBIT_MESH_PARAMETERS + ORBIT_FOURIER_SHADER + `
@group(0) @binding(0) var<uniform> mesh:Mesh;
@group(0) @binding(1) var<storage,read> coefficients:array<f32>;
@group(0) @binding(2) var<storage,read_write> points:array<vec2f>;
@group(0) @binding(3) var<storage,read_write> bounds:vec4f;
@compute @workgroup_size(64)
fn geometry(@builtin(global_invocation_id) id:vec3u) {
  let row=mesh.theta_segments+1u;
  if (id.x>=mesh.ns*row) { return; }
  let phi=6.283185307179586*f32(id.y)/f32(mesh.phi_segments*mesh.nfp);
  let p=fourier_point(id.x/row,6.283185307179586*f32(id.x%row)/f32(mesh.theta_segments),phi);
  points[id.y*mesh.ns*row+id.x]=vec2f(p.r,p.z);
}
var<workgroup> minima:array<vec2f,64>;
var<workgroup> maxima:array<vec2f,64>;
@compute @workgroup_size(64)
fn fit_bounds(@builtin(local_invocation_index) lane:u32) {
  var lower=vec2f(3.402823e38);var upper=-lower;
  for (var i=lane;i<mesh.ns*(mesh.theta_segments+1u)*mesh.phi_segments;i+=64u) {
    lower=min(lower,points[i]);upper=max(upper,points[i]);
  }
  minima[lane]=lower;maxima[lane]=upper;workgroupBarrier();
  for (var stride=32u;stride>0u;stride>>=1u) {
    if (lane<stride) { minima[lane]=min(minima[lane],minima[lane+stride]);maxima[lane]=max(maxima[lane],maxima[lane+stride]); }
    workgroupBarrier();
  }
  if (lane==0u) {
    // Leave empty texels around the edge for coverage filtering.
    let padding=max(maxima[0]-minima[0],vec2f(1e-4))/96.0;
    bounds=vec4f(minima[0]-padding,maxima[0]+padding);
  }
}
`;

const VOLUME_ATLAS_SHADER = ORBIT_MESH_PARAMETERS + VOLUME_PARAMETERS + `
@group(0) @binding(0) var<uniform> mesh:Mesh;
@group(0) @binding(1) var<storage,read> points:array<vec2f>;
@group(0) @binding(2) var<storage,read> strips:array<vec2u>;
@group(0) @binding(3) var<storage,read> field_values:array<vec2f>;
@group(0) @binding(4) var<uniform> volume:Volume;
@group(0) @binding(5) var<storage,read> bounds:vec4f;
struct Vertex {
  @builtin(position) position:vec4f,
  @location(0) coordinate:vec3f,
  @location(1) @interpolate(flat) surfaces:vec2u
}
@vertex fn vertex_main(@builtin(vertex_index) vertex:u32,@builtin(instance_index) instance:u32) -> Vertex {
  let layer=instance/volume.grid.w;let surfaces=strips[instance%volume.grid.w];
  let corner=array<u32,6>(0u,2u,1u,1u,2u,3u)[vertex%6u];
  let theta=vertex/6u+(corner&1u);let side=corner/2u;
  let point=points[(layer*mesh.ns+surfaces[side])*(mesh.theta_segments+1u)+theta];
  let xy=2.0*(point-bounds.xy)/(bounds.zw-bounds.xy)-1.0;
  return Vertex(vec4f(xy,0.0,1.0),vec3f(6.283185307179586*f32(theta)/f32(mesh.theta_segments),
    6.283185307179586*f32(layer)/f32(mesh.phi_segments*mesh.nfp),f32(side)),surfaces);
}
` + ORBIT_FIELD_SHADER + `
fn normalized(value:f32,range:vec2f) -> f32 {
  if (range.y>range.x) { return clamp((value-range.x)/(range.y-range.x),0.0,1.0); }
  return select(0.0,0.5,range.y>0.0);
}
@fragment fn fragment_main(vertex:Vertex) -> @location(0) vec4f {
  let value=mix(display_field(vertex.surfaces.x,vertex.coordinate.xy,mesh.field_accuracy==3u),
                display_field(vertex.surfaces.y,vertex.coordinate.xy,mesh.field_accuracy==3u),vertex.coordinate.z);
  var logarithmic=0.0;
  if (volume.has_logarithmic>0.5) { logarithmic=normalized(field_scalar(value,2.0),volume.logarithmic); }
  return vec4f(normalized(value.x,volume.ranges.xy),normalized(value.y,volume.ranges.zw),logarithmic,1.0);
}
`;

const VOLUME_ATLAS_FILTER = `
fn sample_atlas(uv:vec2f,layer:i32) -> vec4f {
  return textureSampleLevel(atlas,filtering,uv,layer,0.0);
}
`;
// Isosurface normals differentiate the atlas. Half-float rounding becomes
// visible banding, especially as Fine reduces the finite-difference spacing.
// Explicit f32 filtering works without the optional float32-filterable feature.
const CONTOUR_ATLAS_FILTER = `
fn sample_atlas(uv:vec2f,layer:i32) -> vec4f {
  let size=vec2i(textureDimensions(atlas));let position=uv*vec2f(size)-0.5;
  let lower=vec2i(floor(position));let weight=fract(position);
  let lo=clamp(lower,vec2i(0),size-1);let hi=clamp(lower+1,vec2i(0),size-1);
  return mix(mix(textureLoad(atlas,vec2i(lo.x,lo.y),layer,0),textureLoad(atlas,vec2i(hi.x,lo.y),layer,0),weight.x),
             mix(textureLoad(atlas,vec2i(lo.x,hi.y),layer,0),textureLoad(atlas,vec2i(hi.x,hi.y),layer,0),weight.x),weight.y);
}
`;

const VOLUME_RAY_SHADER = ORBIT_CAMERA_SHADER + ORBIT_FULLSCREEN_SHADER + ORBIT_FIELD_COLOR_SHADER + VOLUME_PARAMETERS + `
@group(1) @binding(0) var<storage,read> bounds:vec4f;
@group(1) @binding(1) var atlas:texture_2d_array<f32>;
@group(1) @binding(2) var filtering:sampler;
@group(1) @binding(3) var<uniform> volume:Volume;
@group(1) @binding(4) var scene:texture_multisampled_2d<f32>;
@group(1) @binding(5) var scene_depth:texture_depth_multisampled_2d;
` + VOLUME_ATLAS_FILTER + `
fn world(view:vec3f) -> vec3f {
  if (camera.eye.w>0.5) { return camera.right.xyz*view.x+camera.up.xyz*view.y+camera.forward.xyz*view.z; }
  let r=camera.rotation;let y=r.w*view.y+r.z*view.z;
  return vec3f(r.x*view.x+r.y*y,-r.y*view.x+r.x*y,r.z*view.y-r.w*view.z);
}
fn sample_cylindrical(rz:vec2f,angle:f32) -> vec4f {
  let uv=(rz-bounds.xy)/(bounds.zw-bounds.xy);
  if (any(uv<vec2f(0.0)) || any(uv>vec2f(1.0))) { return vec4f(0.0); }
  let xy=vec2f(uv.x,1.0-uv.y);
  if (volume.grid.y==1u) { return sample_atlas(xy,0); }
  let phi=fract(angle*f32(volume.grid.z)/6.283185307179586)*f32(volume.grid.y);
  // fract of a tiny negative angle can round to 1.0 in f32.
  let lower=u32(floor(phi))%volume.grid.y;
  let a=sample_atlas(xy,i32(lower));
  let b=sample_atlas(xy,i32((lower+1u)%volume.grid.y));
  return mix(a,b,fract(phi));
}
fn sample_volume(point:vec3f) -> vec4f {
  return sample_cylindrical(vec2f(length(point.xy),point.z),atan2(point.y,point.x));
}
fn accumulate(fog:vec4f,color:vec3f,extinction:f32,distance:f32) -> vec4f {
  let alpha=1.0-exp(-extinction*max(0.0,distance));
  return fog+(1.0-fog.a)*vec4f(color*alpha,alpha);
}
fn contour_sample_at(rz:vec2f,phi:f32) -> vec2f {
  let data=sample_cylindrical(rz,phi);
  return vec2f(data[u32(volume.style.x)]/max(data.w,1e-6),data.w);
}
fn contour_sample(point:vec3f) -> vec2f {
  return contour_sample_at(vec2f(length(point.xy),point.z),atan2(point.y,point.x));
}
fn contour_hit(eye:vec3f,direction:vec3f,begin:f32,end:f32) -> vec2f {
  if (end<=begin) { return vec2f(0.0); }
  let range=select(select(volume.ranges.xy,volume.ranges.zw,volume.style.x>0.5),volume.logarithmic,volume.style.x>1.5);
  if (range.y<=range.x) { return vec2f(0.0); }
  let cell=min(bounds.z-bounds.x,bounds.w-bounds.y)/f32(volume.grid.x);
  var spacing=cell;
  if (volume.grid.y>1u) { spacing=min(spacing,max(cell,bounds.x)*6.28318530718/f32(volume.grid.y*volume.grid.z)); }
  let quality=u32(clamp(volume.contour.z,1.0,3.0))-1u;
  let strides=array<f32,3>(1.25,0.75,0.375);let limits=array<f32,3>(512.0,1024.0,2048.0);
  let steps=u32(clamp(ceil((end-begin)/(strides[quality]*spacing)),32.0,limits[quality]));
  let step=(end-begin)/f32(steps);let level=volume.contour.x;
  var previous=vec2f(0.0);var previous_t=begin;var valid=false;var equal_samples=0u;
  for (var i=0u;i<=steps;i++) {
    let t=min(end,begin+(f32(i)+0.37)*step);
    let current=contour_sample(eye+direction*t);
    // Entering or leaving coverage is not a scalar crossing.
    if (current.y<0.999) { valid=false;equal_samples=0u;continue; }
    if (current.x==level) {
      equal_samples++;
      // A resolved plateau is a volume of equal values, not a unique surface.
      if (equal_samples>1u) { valid=false; }
      continue;
    }
    if (valid && (previous.x-level)*(current.x-level)<0.0) {
      var lo=previous_t;var hi=t;var low=previous.x-level;var covered=true;
      for (var j=0u;j<6u+2u*quality;j++) {
        let mid=0.5*(lo+hi);let sample=contour_sample(eye+direction*mid);
        if (sample.y<0.999) { covered=false;break; }
        if ((sample.x-level)*low>0.0) { lo=mid;low=sample.x-level; } else { hi=mid; }
      }
      if (covered) { return vec2f(0.5*(lo+hi),1.0); }
    }
    previous=current;previous_t=t;valid=true;equal_samples=0u;
  }
  return vec2f(0.0);
}
fn contour_difference(center:f32,before:vec2f,after:vec2f,h:f32) -> f32 {
  if (before.y>=0.999 && after.y>=0.999) { return (after.x-before.x)/(2.0*h); }
  if (after.y>=0.999) { return (after.x-center)/h; }
  if (before.y>=0.999) { return (center-before.x)/h; }
  return 0.0;
}
fn contour_gradient(point:vec3f) -> vec3f {
  let r=length(point.xy);let phi=atan2(point.y,point.x);let rz=vec2f(r,point.z);
  let center=contour_sample_at(rz,phi).x;
  let h=(bounds.zw-bounds.xy)/f32(volume.grid.x);
  let dr=contour_difference(center,contour_sample_at(rz-vec2f(h.x,0.0),phi),contour_sample_at(rz+vec2f(h.x,0.0),phi),h.x);
  let dz=contour_difference(center,contour_sample_at(rz-vec2f(0.0,h.y),phi),contour_sample_at(rz+vec2f(0.0,h.y),phi),h.y);
  var dp=0.0;
  if (volume.grid.y>1u && r>1e-8) {
    let angle=6.283185307179586/f32(volume.grid.y*volume.grid.z);
    dp=contour_difference(center,contour_sample_at(rz,phi-angle),contour_sample_at(rz,phi+angle),r*angle);
  }
  let radial=point.xy/max(r,1e-8);
  return vec3f(dr*radial+dp*vec2f(-radial.y,radial.x),dz);
}
fn contour_color(point:vec3f,direction:vec3f) -> vec3f {
  let gradient=contour_gradient(point);
  var normal=-direction;
  if (length(gradient)>1e-6) { normal=normalize(gradient); }
  if (dot(normal,direction)>0.0) { normal=-normal; }
  let light=normalize(-direction+world(vec3f(-0.35,0.55,0.0)));
  let diffuse=max(0.0,dot(normal,light));
  let shine=pow(max(0.0,dot(normal,normalize(light-direction))),40.0);
  let base=field_color(volume.contour.x,vec2f(0.0,1.0),volume.reverse_color>0.5);
  return base*(0.35+0.65*diffuse)+vec3f(0.18*shine);
}
@fragment fn fragment_main(@builtin(position) pixel:vec4f) -> @location(0) vec4f {
  let xy=vec2f(2.0*pixel.x/camera.viewport.x-1.0,1.0-2.0*pixel.y/camera.viewport.y);
  let focal=select(3.87,1.7320508,camera.eye.w>0.5)*camera.viewport.z;
  let view=normalize(vec3f(xy*camera.viewport.xy/(min(camera.viewport.x,camera.viewport.y)*focal),1.0));
  let direction=world(view);
  let eye=select(world(vec3f(0.0,0.0,-4.5*radius())),camera.eye.xyz,camera.eye.w>0.5);
  let near=select(0.1*radius(),max(1e-5,1e-4*bitcast<f32>(radius_bits[0])),camera.eye.w>0.5);
  let far=9.0*radius();
  var begin=near/view.z;var end=far/view.z;
  let lower=vec3f(-bounds.z,-bounds.z,bounds.y);let upper=vec3f(bounds.z,bounds.z,bounds.w);
  for (var axis=0u;axis<3u;axis++) {
    if (abs(direction[axis])<1e-7) {
      if (eye[axis]<lower[axis] || eye[axis]>upper[axis]) { end=-1.0; }
    } else {
      let a=(lower[axis]-eye[axis])/direction[axis];let b=(upper[axis]-eye[axis])/direction[axis];
      begin=max(begin,min(a,b));end=min(end,max(a,b));
    }
  }
  var stops:array<f32,4>;var prefixes:array<vec4f,4>;var saved:array<bool,4>;
  var last=0.0;
  for (var sample=0u;sample<4u;sample++) {
    let depth=textureLoad(scene_depth,vec2i(pixel.xy),i32(sample));
    stops[sample]=near*far/(far-depth*(far-near))/view.z;
    last=max(last,stops[sample]);saved[sample]=stops[sample]<=begin;
  }
  end=min(end,last);
  if (volume.contour.y>0.5) {
    let hit=contour_hit(eye,direction,begin,end);
    var color=vec4f(0.0);
    if (hit.y>0.5) { color=vec4f(contour_color(eye+direction*hit.x,direction),1.0); }
    var result=vec4f(0.0);
    for (var sample=0u;sample<4u;sample++) {
      if (hit.y>0.5 && hit.x<stops[sample]) { result+=color; }
      else { result+=textureLoad(scene,vec2i(pixel.xy),i32(sample)); }
    }
    return result*0.25;
  }
  var fog=vec4f(0.0);
  let maximum=select(select(volume.ranges.y,volume.ranges.w,volume.style.x>0.5),volume.logarithmic.y,volume.style.x>1.5);
  let has_field=maximum>0.0;
  if (end>begin && has_field && volume.style.y>0.0) {
    let step=(end-begin)/256.0;
    let jitter=fract(52.9829189*fract(dot(floor(pixel.xy),vec2f(0.06711056,0.00583715))));
    let scale=max(1e-5,min(bounds.z-bounds.x,bounds.w-bounds.y));
    for (var i=0u;i<256u;i++) {
      let t=begin+f32(i)*step;
      let data=sample_volume(eye+direction*(t+jitter*step));
      let value=clamp(data[u32(volume.style.x)]/max(data.w,1e-6),0.0,1.0);
      let color=select(field_color(value,vec2f(0.0,1.0),volume.reverse_color>0.5),vec3f(0.65),volume.style.w>0.5);
      let extinction=volume.style.y*(0.02+0.98*pow(value,volume.style.z))*data.w/scale;
      for (var sample=0u;sample<4u;sample++) {
        if (!saved[sample] && stops[sample]<=t+step) {
          prefixes[sample]=accumulate(fog,color,extinction,stops[sample]-t);saved[sample]=true;
        }
      }
      fog=accumulate(fog,color,extinction,step);
      if (fog.a>0.995) { break; }
    }
  }
  var result=vec4f(0.0);
  for (var sample=0u;sample<4u;sample++) {
    let front=select(fog,prefixes[sample],saved[sample]);
    result+=front+(1.0-front.a)*textureLoad(scene,vec2i(pixel.xy),i32(sample));
  }
  return result*0.25;
}
`;

const CONTOUR_RAY_SHADER = VOLUME_RAY_SHADER.replace(VOLUME_ATLAS_FILTER,CONTOUR_ATLAS_FILTER);

function orbitVolumeGrid(f,accuracy=2,limits={},contour=false) {
  const rows=f.surfaces.length,texelBytes=contour?16:8,budget=256*1024*1024;
  const baseTheta=Math.min(256,Math.max(160,12*f.mpol)),basePhi=f.ntor?Math.min(128,Math.max(32,4*f.ntor,2*f.fieldGrid.nzeta)):1;
  // Cap all three dimensions together so a finer R-Z grid cannot displace
  // toroidal layers when the higher-precision atlas reaches its memory limit.
  const memoryScale=contour?(budget/(192*192*basePhi*texelBytes))**(f.ntor?1/3:1/2):Infinity;
  const scale=Math.min(orbitAccuracyScale(accuracy),memoryScale);
  const bytes=Math.min(limits.maxStorageBufferBindingSize??Infinity,limits.maxBufferSize??Infinity);
  const size=Math.floor(Math.min(192*scale,limits.maxTextureDimension2D??Infinity));
  const points=bytes/(rows*8),maxTheta=Math.floor(Math.min(points,(limits.maxComputeWorkgroupsPerDimension??Infinity)*64/rows))-1;
  // Keep one atlas, bounded to 256 MiB even on adapters with larger limits.
  const layers=Math.floor(Math.min(limits.maxTextureArrayLayers??Infinity,limits.maxComputeWorkgroupsPerDimension??Infinity,
    budget/(size*size*texelBytes)));
  // Fit both angular dimensions together: finer theta must not displace phi
  // samples when their shared points buffer reaches its limit.
  const angularScale=Math.min(scale,maxTheta/baseTheta,layers/basePhi,
    (Math.sqrt(1+4*baseTheta*points/basePhi)-1)/(2*baseTheta));
  const theta=f.ntor?Math.floor(baseTheta*angularScale):Math.floor(Math.min(scale*baseTheta,maxTheta));
  const phi=f.ntor?Math.floor(basePhi*angularScale):1;
  return {size,theta,phi};
}

class VolumeRenderer {
  constructor(owner) { this.owner=owner;this.device=owner.device;this.buffers=new Set();this.builds=0; }
  buffer(bytes,usage,label,data) {
    if(!Number.isSafeInteger(bytes)||bytes<0||bytes>this.device.limits.maxStorageBufferBindingSize)throw Error('Volume exceeds the GPU buffer limit');
    const buffer=this.device.createBuffer({size:Math.max(16,bytes),usage,label});this.buffers.add(buffer);
    if(data)this.device.queue.writeBuffer(buffer,0,data);return buffer;
  }
  async initialize(cameraLayout) {
    const device=this.device;
    const geometry=device.createShaderModule({code:VOLUME_GEOMETRY_SHADER,label:'volume Fourier geometry'});
    const layout=device.createBindGroupLayout({entries:['uniform','read-only-storage','storage','storage'].map((type,binding)=>({
      binding,visibility:GPUShaderStage.COMPUTE,buffer:{type}}))});
    const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
    [this.geometryPipeline,this.boundsPipeline]=await Promise.all(['geometry','fit_bounds'].map(entryPoint=>
      device.createComputePipelineAsync({layout:pipelineLayout,compute:{module:geometry,entryPoint}})));
    const atlas=device.createShaderModule({code:VOLUME_ATLAS_SHADER,label:'volume field resampling'});
    [this.atlasPipeline,this.contourAtlasPipeline]=await Promise.all(['rgba16float','rgba32float'].map(format=>
      device.createRenderPipelineAsync({layout:'auto',vertex:{module:atlas,entryPoint:'vertex_main'},
        fragment:{module:atlas,entryPoint:'fragment_main',targets:[{format}]},primitive:{topology:'triangle-list'}})));
    const rayEntries=sampleType=>[
      {binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'read-only-storage'}},
      {binding:1,visibility:GPUShaderStage.FRAGMENT,texture:{viewDimension:'2d-array',sampleType}},
      {binding:2,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering'}},
      {binding:3,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}},
      {binding:4,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'unfilterable-float',multisampled:true}},
      {binding:5,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'depth',multisampled:true}}
    ];
    [this.fogRayPipeline,this.contourRayPipeline]=await Promise.all([false,true].map(contour=>{
      const ray=device.createShaderModule({code:contour?CONTOUR_RAY_SHADER:VOLUME_RAY_SHADER,label:contour?'magnetic isosurface':'magnetic fog ray integration'});
      const rayLayout=device.createBindGroupLayout({entries:rayEntries(contour?'unfilterable-float':'float')});
      return device.createRenderPipelineAsync({layout:device.createPipelineLayout({bindGroupLayouts:[cameraLayout,rayLayout]}),
        vertex:{module:ray,entryPoint:'vertex_main'},fragment:{module:ray,entryPoint:'fragment_main',targets:[{format:this.owner.format}]}});
    }));
    this.rayPipeline=this.fogRayPipeline;
    this.sampler=device.createSampler({minFilter:'linear',magFilter:'linear'});
  }
  setSource(f,encoder,accuracy=2,contour=false) {
    accuracy=orbitAccuracy(accuracy);
    const layout=orbitFieldSectionLayout(f);
    if(!layout.range)return false;
    if(this.fourier===f&&this.accuracy===accuracy&&this.contour===contour)return true;
    const sameSource=this.fourier===f;
    const device=this.device,grid=orbitVolumeGrid(f,accuracy,device.limits,contour),rows=f.surfaces.length,row=grid.theta+1;
    const count=rows*row*grid.phi,groups=Math.ceil(rows*row/64);
    const components=f.lasym?12:6,modes=f.mpol*(f.ntor+1),fieldBytes=rows*f.fieldGrid.ntheta*f.fieldGrid.nzeta*8;
    if(grid.theta<8||grid.phi<1||grid.size<1||!Number.isSafeInteger(count)||groups>device.limits.maxComputeWorkgroupsPerDimension||grid.phi>device.limits.maxTextureArrayLayers||
       grid.size>device.limits.maxTextureDimension2D||fieldBytes>device.limits.maxStorageBufferBindingSize||
       rows*(components*modes+1)*4>device.limits.maxStorageBufferBindingSize||
       count*8>device.limits.maxStorageBufferBindingSize)throw Error('Volume grid exceeds GPU limits');
    if(!sameSource&&!f.gpu)for(const s of f.surfaces) {
      if(s.coefficients?.length!==components*modes||!Number.isInteger(s.index)||s.index<0||s.index>=f.ns||
         !s.coefficients.every(value=>Number.isFinite(value)&&Number.isFinite(Math.fround(value))))
        throw Error('Invalid volume surface coefficients');
    }
    if(sameSource)this.releaseGrid();else this.release();
    const storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC;
    const uniform=GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST;
    this.mesh=this.buffer(48,uniform,'volume grid',new Uint32Array([f.mpol,f.ntor,f.nfp,rows,grid.theta,grid.phi,0,components,
      f.fieldGrid.ntheta,f.fieldGrid.nzeta,contour?accuracy:2,0]));
    let coefficients=sameSource?this.sourceCoefficients:f.gpu?.coefficients,values=sameSource?this.sourceValues:f.gpu?.values;
    if(!coefficients) {
      const stride=components*f.mpol*(f.ntor+1)+1,data=new Float32Array(rows*stride);
      f.surfaces.forEach((s,i)=>{data.set(s.coefficients,i*stride);data[(i+1)*stride-1]=s.index/(f.ns-1);});
      coefficients=this.buffer(data.byteLength,storage,'volume portable Fourier coefficients',data);
      const points=f.fieldGrid.ntheta*f.fieldGrid.nzeta,scalars=new Float32Array(rows*points*2);
      f.surfaces.forEach((s,i)=>{if(s.index>0)for(let p=0;p<points;p++){scalars[2*(i*points+p)]=s.bmag[p];scalars[2*(i*points+p)+1]=s.gradb[p];}});
      values=this.buffer(scalars.byteLength,storage,'volume portable scalars',scalars);
    }
    this.sourceValues=values;this.sourceCoefficients=coefficients;
    this.points=this.buffer(count*8,storage,'volume radial geometry');
    this.bounds=this.buffer(16,storage,'volume R-Z bounds');
    const strips=new Uint32Array(layout.strips);this.strips=this.buffer(strips.byteLength,storage,'volume radial strips',strips);
    this.parameters=this.buffer(80,uniform,'volume transfer parameters');
    this.parameterData=new ArrayBuffer(80);this.parametersFloat=new Float32Array(this.parameterData);
    this.parametersFloat.set([...layout.range,...orbitFieldSectionLayout(f,'gradb').range]);
    const logarithmic=orbitFieldSectionLayout(f,'gradlnb').range;
    this.parametersFloat.set([...(logarithmic||[0,0]),Number(!!logarithmic),0],12);
    new Uint32Array(this.parameterData).set([grid.size,grid.phi,f.nfp,strips.length/2],4);
    device.queue.writeBuffer(this.parameters,0,this.parameterData);
    const geometryGroup=device.createBindGroup({layout:this.geometryPipeline.getBindGroupLayout(0),entries:
      [this.mesh,coefficients,this.points,this.bounds].map((buffer,binding)=>({binding,resource:{buffer}}))});
    for(const [pipeline,x,y] of [[this.geometryPipeline,groups,grid.phi],[this.boundsPipeline,1,1]]) {
      const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,geometryGroup);pass.dispatchWorkgroups(x,y);pass.end();
    }
    this.atlas=device.createTexture({label:'magnetic volume atlas',size:[grid.size,grid.size,grid.phi],format:contour?'rgba32float':'rgba16float',
      usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_SRC});
    this.atlasView=this.atlas.createView({dimension:'2d-array'});
    const atlasPipeline=contour?this.contourAtlasPipeline:this.atlasPipeline;
    const atlasGroup=device.createBindGroup({layout:atlasPipeline.getBindGroupLayout(0),entries:
      [this.mesh,this.points,this.strips,values,this.parameters,this.bounds].map((buffer,binding)=>({binding,resource:{buffer}}))});
    for(let layer=0;layer<grid.phi;layer++) {
      const pass=encoder.beginRenderPass({label:'volume R-Z field slice',colorAttachments:[{
        view:this.atlas.createView({dimension:'2d',baseArrayLayer:layer,arrayLayerCount:1}),clearValue:[0,0,0,0],loadOp:'clear',storeOp:'store'}]});
      pass.setPipeline(atlasPipeline);pass.setBindGroup(0,atlasGroup);
      pass.draw(6*grid.theta,strips.length/2,0,layer*strips.length/2);pass.end();
    }
    this.rayPipeline=contour?this.contourRayPipeline:this.fogRayPipeline;
    this.fourier=f;this.grid=grid;this.accuracy=accuracy;this.contour=contour;this.builds++;return true;
  }
  draw(encoder,output,settings) {
    const owner=this.owner;
    this.parametersFloat.set([orbitFieldInfo(settings.quantity).index,settings.density,settings.contrast,Number(settings.volumeColor==='none')],8);
    const contour=settings.style==='contour';
    this.parametersFloat[15]=Number(contour?settings.contourReverse:settings.volumeReverse);
    this.parametersFloat.set([settings.contourLevel,Number(contour),orbitAccuracy(settings.contourAccuracy),0],16);
    this.device.queue.writeBuffer(this.parameters,0,this.parameterData);
    if(this.scene!==owner.colorView) {
      this.rayGroup=this.device.createBindGroup({layout:this.rayPipeline.getBindGroupLayout(1),entries:[
        {binding:0,resource:{buffer:this.bounds}},{binding:1,resource:this.atlasView},{binding:2,resource:this.sampler},
        {binding:3,resource:{buffer:this.parameters}},{binding:4,resource:owner.colorView},{binding:5,resource:owner.depthView}]});
      this.scene=owner.colorView;
    }
    const pass=encoder.beginRenderPass({label:contour?'magnetic isosurface':'integrate magnetic fog',colorAttachments:[{view:output,loadOp:'clear',storeOp:'store',clearValue:[0,0,0,0]}]});
    pass.setPipeline(this.rayPipeline);pass.setBindGroup(0,owner.cameraGroup);pass.setBindGroup(1,this.rayGroup);pass.draw(3);pass.end();
  }
  release() {
    for(const buffer of this.buffers)buffer.destroy();this.buffers.clear();
    this.atlas?.destroy();this.atlas=null;this.scene=null;this.fourier=null;
  }
  releaseGrid() {
    for(const name of ['mesh','points','bounds','strips','parameters']) {
      const buffer=this[name];buffer?.destroy();this.buffers.delete(buffer);this[name]=null;
    }
    this.atlas?.destroy();this.atlas=null;this.scene=null;
  }
  destroy() { this.release(); }
}

// Internal shader export used by numerical refinement tests.
export {VolumeRenderer, orbitVolumeGrid, VOLUME_RAY_SHADER, CONTOUR_RAY_SHADER};
