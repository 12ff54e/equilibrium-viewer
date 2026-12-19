import {orbitFieldInfo, ORBIT_SURFACE_DEFAULTS, orbitAccuracy, orbitSurfaceGrid, orbitSurfaceLayout, orbitFieldData, orbitFieldSectionLayout, sectionLineMode, sectionSurfaceSources} from './model.js';
import {ORBIT_RENDER_SHADER, ORBIT_SURFACE_SHADER, ORBIT_FIELD_SECTION_SHADER, CUT_FIELD_SHADER, ORBIT_SECTION_LINE_SHADER, CUT_LINE_SHADER, ORBIT_SECTION_GEOMETRY_SHADER, ORBIT_MESH_SHADER, ORBIT_PEEL_COMPOSITE_SHADER, ORBIT_COMPOSITE_SHADER, ORBIT_PEEL_LAYERS} from './shaders.js';
import {VolumeRenderer} from './volume.js';

class SectionGeometry {
  constructor(device) { this.device=device;this.buffers=new Set();this.segments=160; }
  buffer(previous,bytes,usage,label) {
    if(bytes>this.device.limits.maxStorageBufferBindingSize)throw Error('Section exceeds the GPU buffer limit');
    if(previous?.size>=bytes)return previous;
    if(previous){previous.destroy();this.buffers.delete(previous);}
    const buffer=this.device.createBuffer({size:Math.max(16,bytes),usage,label});this.buffers.add(buffer);return buffer;
  }
  async initialize() {
    const device=this.device,module=device.createShaderModule({code:ORBIT_SECTION_GEOMETRY_SHADER,label:'cuMES section geometry'});
    const layout=device.createBindGroupLayout({entries:Array.from({length:6},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,
      buffer:{type:binding===0||binding===3?'uniform':binding===1?'read-only-storage':'storage'}}))});
    const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
    [this.pipeline,this.boundsPipeline]=await Promise.all(['section','fit_bounds'].map(entryPoint=>
      device.createComputePipelineAsync({layout:pipelineLayout,compute:{module,entryPoint}})));
    const uniform=GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST;
    this.mesh=this.buffer(null,32,uniform,'section geometry grid');
    this.angle=this.buffer(null,16,uniform,'section angle');
    this.bounds=this.buffer(null,16,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,'section R-Z bounds');
  }
  setFourier(f,coefficients,segments=160) {
    const limits=this.device.limits,bytes=Math.min(limits.maxStorageBufferBindingSize,limits.maxBufferSize??Infinity),rows=f.surfaces.length;
    segments=Math.min(segments,Math.floor(Math.min(bytes/(8*rows),bytes/16,limits.maxComputeWorkgroupsPerDimension*64/rows))-1);
    if(segments<8)throw Error('Section grid exceeds the display GPU limit');
    if(this.fourier===f&&this.sourceCoefficients===coefficients&&this.segments===segments)return false;
    const sourceChanged=this.fourier!==f||this.sourceCoefficients!==coefficients;
    const sourceCoefficients=coefficients;
    this.segments=segments;
    const device=this.device,count=rows*(this.segments+1);
    this.groups=Math.ceil(count/64);
    if(!Number.isSafeInteger(count)||count<1||this.groups>device.limits.maxComputeWorkgroupsPerDimension)
      throw Error('Section grid exceeds the display GPU workgroup limit');
    const components=f.lasym?12:6,stride=components*f.mpol*(f.ntor+1)+1;
    const storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC;
    if(!coefficients&&sourceChanged) {
      const data=new Float32Array(rows*stride);
      f.surfaces.forEach((s,i)=>{data.set(s.coefficients,i*stride);data[(i+1)*stride-1]=s.index/(f.ns-1);});
      this.coefficients=this.buffer(this.coefficients,data.byteLength,storage,'cut physical Fourier coefficients');
      device.queue.writeBuffer(this.coefficients,0,data);coefficients=this.coefficients;
    }
    coefficients ||= this.coefficients;
    this.points=this.buffer(this.points,count*8,storage,'section full radial points');
    this.outline=this.buffer(this.outline,(this.segments+1)*16,storage,'section LCFS outline');
    const outer=f.surfaces.reduce((best,s,i)=>s.index>f.surfaces[best].index?i:best,0);
    device.queue.writeBuffer(this.mesh,0,new Uint32Array([f.mpol,f.ntor,f.nfp,rows,this.segments,outer,0,components]));
    this.group=device.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:
      [this.mesh,coefficients,this.points,this.angle,this.outline,this.bounds].map((buffer,binding)=>({binding,resource:{buffer}}))});
    this.fourier=f;this.sourceCoefficients=sourceCoefficients;this.generation=(this.generation||0)+1;this.phi=null;
    return true;
  }
  update(phi) {
    if(!Number.isFinite(phi)||phi===this.phi)return;
    const device=this.device;
    device.queue.writeBuffer(this.angle,0,new Float32Array([phi,0,0,0]));
    const encoder=device.createCommandEncoder({label:'section geometry and bounds'});
    for(const [pipeline,groups] of [[this.pipeline,this.groups],[this.boundsPipeline,1]]) {
      const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,this.group);pass.dispatchWorkgroups(groups);pass.end();
    }
    device.queue.submit([encoder.finish()]);this.phi=phi;
  }
  destroy() { for(const buffer of this.buffers)buffer.destroy();this.buffers.clear(); }
}

// A second canvas shares the display device, but owns its targets and uploads.
// It never borrows the orbit renderer's changing subset of scalar buffers.
class SectionRenderer {
  static async create(canvas, device, geometry) {
    const renderer=new SectionRenderer(canvas,device,geometry);
    try { await renderer.initialize();return renderer; }
    catch(error) { renderer.destroy();throw error; }
  }
  constructor(canvas,device,geometry) {
    this.canvas=canvas;this.device=device;this.buffers=new Set();
    this.geometry=geometry||new SectionGeometry(device);this.ownsGeometry=!geometry;
  }
  buffer(previous,bytes,usage,label) {
    if(bytes>this.device.limits.maxStorageBufferBindingSize)throw Error('2D cut exceeds the GPU buffer limit');
    if(previous?.size>=bytes)return previous;
    if(previous){previous.destroy();this.buffers.delete(previous);}
    const buffer=this.device.createBuffer({size:Math.max(16,bytes),usage,label});this.buffers.add(buffer);return buffer;
  }
  async initialize() {
    const device=this.device;
    this.context=this.canvas.getContext('webgpu');
    if(!this.context)throw Error('WebGPU cut canvas unavailable');
    this.format=navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({device,format:this.format,alphaMode:'premultiplied'});
    if(this.ownsGeometry)await this.geometry.initialize();
    const cameraLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}},
      {binding:1,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}}]});
    const makeLayout=types=>device.createBindGroupLayout({entries:types.map((type,binding)=>({binding,
      visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type}}))});
    const fieldLayout=makeLayout(['uniform','uniform','read-only-storage','read-only-storage','read-only-storage']);
    const lineLayout=makeLayout(['uniform','read-only-storage','read-only-storage']);
    const blend={color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'one',dstFactor:'one-minus-src-alpha'}};
    [this.pipeline,this.linePipeline]=await Promise.all([[CUT_FIELD_SHADER,fieldLayout],[CUT_LINE_SHADER,lineLayout]].map(([code,layout],i)=>{
      const module=device.createShaderModule({code,label:i?'cuMES R-Z outlines':'cuMES R-Z field colors'});
      return device.createRenderPipelineAsync({layout:device.createPipelineLayout({bindGroupLayouts:[cameraLayout,layout]}),
        vertex:{module,entryPoint:'vertex_main'},fragment:{module,entryPoint:'fragment_main',targets:[{format:this.format,...(i?{blend}:{})}]},
        primitive:{topology:'triangle-list'},multisample:{count:4}});
    }));
    const uniform=GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST;
    this.projection=this.buffer(null,64,uniform,'cut projection and outline colors');
    this.parameters=this.buffer(null,32,uniform,'cut field parameters');
    this.mesh=this.buffer(null,48,uniform,'cut field grid');
    this.cameraGroup=device.createBindGroup({layout:cameraLayout,entries:[this.projection,this.geometry.bounds]
      .map((buffer,binding)=>({binding,resource:{buffer}}))});
  }
  draw(view) {
    const {fourier:f,layout,viewport:{width,height,dpr:pixelRatio}}=view;
    if(width<2 || height<2)return;
    const device=this.device,storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST;
    if(this.fourier!==f||this.geometryGeneration!==this.geometry.generation||layout.range&&this.fieldSource!==f) {
      if(this.ownsGeometry)this.geometry.setFourier(f);
      // A currently unavailable quantity must not retain bindings to old points.
      this.fieldSource=null;
      const sources=new Uint32Array(sectionSurfaceSources(f));this.lineCount=sources.length;
      this.sources=this.buffer(this.sources,sources.byteLength,storage,'cut outline sources');
      device.queue.writeBuffer(this.sources,0,sources);
      this.lineGroup=device.createBindGroup({layout:this.linePipeline.getBindGroupLayout(1),entries:
        [this.parameters,this.geometry.points,this.sources].map((buffer,binding)=>({binding,resource:{buffer}}))});
      if(layout.range) {
        const grid=f.fieldGrid;
        device.queue.writeBuffer(this.mesh,0,new Uint32Array([f.mpol,f.ntor,f.nfp,f.ns,0,0,0,f.lasym?12:6,grid.ntheta,grid.nzeta,0,0]));
        const strips=new Uint32Array(layout.strips);
        this.strips=this.buffer(this.strips,strips.byteLength,storage,'cut radial strips');
        device.queue.writeBuffer(this.strips,0,strips);
        if(!view.gpu) {
          const points=grid.ntheta*grid.nzeta,data=new Float32Array(f.surfaces.length*points*2);
          f.surfaces.forEach((s,i)=>{if(s.index>0)for(let p=0;p<points;p++){data[2*(i*points+p)]=s.bmag[p];data[2*(i*points+p)+1]=s.gradb[p];}});
          this.values=this.buffer(this.values,data.byteLength,storage,'cut portable scalars');
          device.queue.writeBuffer(this.values,0,data);
        }
        this.fieldGroup=device.createBindGroup({layout:this.pipeline.getBindGroupLayout(1),entries:
          [this.parameters,this.mesh,this.geometry.points,this.strips,view.gpu||this.values].map((buffer,binding)=>({binding,resource:{buffer}}))});
        this.fieldSource=f;
      }
      this.fourier=f;
      this.geometryGeneration=this.geometry.generation;
    }
    this.geometry.update(view.phi);
    const lines=sectionLineMode(view.lines);
    const params=new ArrayBuffer(32);new Float32Array(params).set([view.phi,orbitFieldInfo(layout.quantity).index,...(layout.range||[0,0])]);
    new Uint32Array(params).set([this.geometry.segments,Number(layout.reverse),Number(lines==='contours'),0],4);device.queue.writeBuffer(this.parameters,0,params);
    const colored=view.colored&&!!layout.range;
    const limit=device.limits.maxTextureDimension2D,dpr=Math.min(2,pixelRatio||1,limit/width,limit/height);
    device.queue.writeBuffer(this.projection,0,new Float32Array([width,height,Number(colored),this.lineCount,
      ...(colored?[1,1,1]:view.palette[0]),1,...view.palette[1],1,dpr]));
    const w=Math.max(1,Math.round(width*dpr)),h=Math.max(1,Math.round(height*dpr));
    if(!this.color || this.canvas.width!==w || this.canvas.height!==h) {
      this.color?.destroy();this.canvas.width=w;this.canvas.height=h;
      this.color=device.createTexture({size:[w,h],format:this.format,sampleCount:4,usage:GPUTextureUsage.RENDER_ATTACHMENT});
    }
    const encoder=device.createCommandEncoder({label:'2D magnetic cut'});
    const pass=encoder.beginRenderPass({colorAttachments:[{view:this.color.createView(),resolveTarget:this.context.getCurrentTexture().createView(),
      loadOp:'clear',storeOp:'discard',clearValue:{r:0,g:0,b:0,a:0}}]});
    if(colored) {
      pass.setPipeline(this.pipeline);pass.setBindGroup(0,this.cameraGroup);pass.setBindGroup(1,this.fieldGroup);
      pass.draw(this.geometry.segments*6,layout.strips.length/2);
    }
    if(lines==='flux') {
      pass.setPipeline(this.linePipeline);pass.setBindGroup(0,this.cameraGroup);pass.setBindGroup(1,this.lineGroup);
      pass.draw(this.geometry.segments*6,this.lineCount);
    }
    pass.end();device.queue.submit([encoder.finish()]);
    if(this.canvas.dataset)this.canvas.dataset.renderer='webgpu';
    return true;
  }
  destroy() {
    if(this.ownsGeometry)this.geometry.destroy();
    for(const buffer of this.buffers)buffer.destroy();this.buffers.clear();
    this.color?.destroy();this.context?.unconfigure();
  }
}

class EquilibriumRenderer {
  static async create(canvas, borrowedDevice = null) {
    const adapter = borrowedDevice ? null : await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
    if (!adapter && !borrowedDevice) throw Error('WebGPU adapter unavailable');
    const device = borrowedDevice || await adapter.requestDevice({label: 'cuMES 3D viewer'});
    const renderer = new EquilibriumRenderer(canvas, device, !borrowedDevice);
    try { await renderer.initialize(); return renderer; }
    catch (error) { renderer.destroy(); throw error; }
  }

  constructor(canvas, device, ownsDevice = true) {
    this.ownsDevice = ownsDevice;
    this.canvas = canvas; this.device = device; this.layers = [];
    this.buffers = new Set(); this.targets = []; this.camera = new Float32Array(40);
  }

  buffer(previous, bytes, usage, label) {
    if (bytes > this.device.limits.maxStorageBufferBindingSize) throw Error('3D geometry exceeds the GPU buffer limit');
    if (previous?.size >= bytes) return previous;
    if (previous) { previous.destroy(); this.buffers.delete(previous); }
    const buffer = this.device.createBuffer({size: Math.max(16, bytes), usage, label});
    this.buffers.add(buffer); return buffer;
  }

  async initialize() {
    const device = this.device;
    this.context = this.canvas.getContext('webgpu');
    if (!this.context) throw Error('WebGPU canvas unavailable');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({device, format: this.format, alphaMode: 'premultiplied'});
    const cameraLayout = device.createBindGroupLayout({entries: [
      {binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {type: 'uniform'}},
      {binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {type: 'read-only-storage'}}
    ]});
    const lineLayout = device.createBindGroupLayout({entries: [0, 1].map(binding =>
      ({binding, visibility: GPUShaderStage.VERTEX, buffer: {type: 'read-only-storage'}}))});
    const module = device.createShaderModule({code: ORBIT_RENDER_SHADER, label: 'cuMES orbit projection and lines'});
    const linePipeline = {
      label: 'cuMES wireframe', layout: device.createPipelineLayout({bindGroupLayouts: [cameraLayout, lineLayout]}),
      vertex: {module, entryPoint: 'vertex_main'},
      fragment: {module, entryPoint: 'fragment_main', targets: [{format: this.format, blend: {
        color: {srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha'},
        alpha: {srcFactor: 'one', dstFactor: 'one-minus-src-alpha'}
      }}]},
      primitive: {topology: 'triangle-list'},
      depthStencil: {format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal'},
      multisample: {count: 4}
    };
    this.pipeline = await device.createRenderPipelineAsync(linePipeline);
    this.solidLinePipeline = await device.createRenderPipelineAsync({...linePipeline, label: 'cuMES depth-tested overlays',
      depthStencil: {format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal'}});
    this.cameraBuffer = this.buffer(null, this.camera.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'orbit camera');
    this.radiusBuffer = this.buffer(null, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'orbit bounds');
    this.cameraGroup = device.createBindGroup({layout: this.pipeline.getBindGroupLayout(0), entries: [
      {binding: 0, resource: {buffer: this.cameraBuffer}}, {binding: 1, resource: {buffer: this.radiusBuffer}}
    ]});
    this.surface = {}; this.section = {}; this.coils = {};
    this.layers.push(this.surface, this.coils, this.section);
    const geometry = device.createShaderModule({code: ORBIT_SURFACE_SHADER, label: 'cuMES Fourier surface geometry'});
    this.surfacePipeline = await device.createComputePipelineAsync({
      label: 'cuMES Fourier surface generation', layout: 'auto', compute: {module: geometry, entryPoint: 'build_surfaces'}
    });
    this.meshParams = this.buffer(null, 48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'orbit surface parameters');
    const fieldSection = device.createShaderModule({code: ORBIT_FIELD_SECTION_SHADER, label: 'cuMES magnetic section'});
    const sectionLayout = device.createBindGroupLayout({entries: [
      ...[0, 1].map(binding => ({binding, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {type: 'uniform'}})),
      ...[2, 3].map(binding => ({binding, visibility: GPUShaderStage.VERTEX, buffer: {type: 'read-only-storage'}})),
      {binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: {type: 'read-only-storage'}}
    ]});
    this.fieldSectionPipeline = await device.createRenderPipelineAsync({label: 'cuMES magnetic section',
      layout: device.createPipelineLayout({bindGroupLayouts: [cameraLayout, sectionLayout]}),
      vertex: {module: fieldSection, entryPoint: 'vertex_main'}, primitive: {topology: 'triangle-list'},
      fragment: {module: fieldSection, entryPoint: 'fragment_main', targets: [{format: this.format}]},
      depthStencil: {format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less'},
      multisample: {count: 4}});
    this.fieldSectionParams = this.buffer(null, 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'orbit field section parameters');
    const sectionLines=device.createShaderModule({code:ORBIT_SECTION_LINE_SHADER,label:'cuMES section flux lines'});
    const sectionLineLayout=device.createBindGroupLayout({entries:['uniform','read-only-storage','read-only-storage'].map((type,binding)=>
      ({binding,visibility:GPUShaderStage.VERTEX,buffer:{type}}))});
    this.fieldSectionLinePipeline=await device.createRenderPipelineAsync({...linePipeline,label:'cuMES section flux overlay',
      layout:device.createPipelineLayout({bindGroupLayouts:[cameraLayout,sectionLineLayout]}),
      vertex:{module:sectionLines,entryPoint:'vertex_main'},fragment:{...linePipeline.fragment,module:sectionLines},
      depthStencil:{format:'depth32float',depthWriteEnabled:false,depthCompare:'always'}});
    const meshLayout = device.createBindGroupLayout({entries: [
      ...[0, 1].map(binding => ({binding, visibility: GPUShaderStage.VERTEX, buffer: {type: 'read-only-storage'}})),
      {binding: 2, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {type: 'uniform'}},
      {binding: 3, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {type: 'read-only-storage'}},
      {binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: {type: 'read-only-storage'}}
    ]});
    const material = device.createShaderModule({code: ORBIT_MESH_SHADER, label: 'cuMES polished flux surfaces'});
    const meshPipeline = {layout: device.createPipelineLayout({bindGroupLayouts: [cameraLayout, meshLayout]}),
      vertex: {module: material, entryPoint: 'vertex_main'}, primitive: {topology: 'triangle-list', cullMode: 'none'},
      multisample: {count: 4}};
    this.opaquePipeline = await device.createRenderPipelineAsync({...meshPipeline, label: 'cuMES opaque flux surfaces',
      fragment: {module: material, entryPoint: 'fragment_opaque', targets: [{format: this.format}]},
      depthStencil: {format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less'}});
    this.endPipeline = await device.createRenderPipelineAsync({
      label: 'cuMES exposed tube ends', layout: meshPipeline.layout,
      vertex: {module: material, entryPoint: 'end_vertex'},
      fragment: {module: material, entryPoint: 'end_fragment', targets: [{format: this.format}]},
      primitive: {topology: 'triangle-strip'}, multisample: {count: 4},
      depthStencil: {format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less'}});
    const peelLayout = device.createBindGroupLayout({entries: [0, 1, 2].map(binding =>
      ({binding, visibility: GPUShaderStage.FRAGMENT,
        texture: {sampleType: binding < 2 ? 'depth' : 'unfilterable-float', multisampled: true}}))});
    const transparentLayout = device.createPipelineLayout({bindGroupLayouts: [cameraLayout, meshLayout, peelLayout]});
    this.peelPipeline = await device.createRenderPipelineAsync({...meshPipeline, layout: transparentLayout,
      label: 'cuMES nearest transparent layer',
      fragment: {module: material, entryPoint: 'fragment_peel', targets: [{format: 'rgba16float'}]},
      depthStencil: {format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less'}});
    const add = {srcFactor: 'one', dstFactor: 'one'}, reveal = {srcFactor: 'zero', dstFactor: 'one-minus-src-alpha'};
    this.tailPipeline = await device.createRenderPipelineAsync({...meshPipeline, layout: transparentLayout,
      label: 'cuMES remaining transparent folds',
      fragment: {module: material, entryPoint: 'fragment_tail', targets: [
        {format: 'rgba16float', blend: {color: add, alpha: add}},
        {format: 'rgba8unorm', blend: {color: reveal, alpha: reveal}}
      ]}});
    const peelComposite = device.createShaderModule({code: ORBIT_PEEL_COMPOSITE_SHADER, label: 'cuMES front-to-back transparency'});
    const behind = {srcFactor: 'one-minus-dst-alpha', dstFactor: 'one'};
    this.peelCompositePipeline = await device.createRenderPipelineAsync({label: 'cuMES accumulate transparent layer', layout: 'auto',
      vertex: {module: peelComposite, entryPoint: 'vertex_main'}, multisample: {count: 4},
      fragment: {module: peelComposite, entryPoint: 'fragment_main',
        targets: [{format: 'rgba16float', blend: {color: behind, alpha: behind}}]}});
    const composite = device.createShaderModule({code: ORBIT_COMPOSITE_SHADER, label: 'cuMES surface transparency composite'});
    this.compositePipeline = await device.createRenderPipelineAsync({label: 'cuMES surface composite', layout: 'auto',
      vertex: {module: composite, entryPoint: 'vertex_main'}, multisample: {count: 4},
      fragment: {module: composite, entryPoint: 'fragment_main', targets: [{format: this.format}]}});
    this.volume=new VolumeRenderer(this);
    await this.volume.initialize(cameraLayout);
  }

  reserveLines(layer, positionBytes, indexBytes) {
    const previousPositions = layer.positions, previousIndices = layer.indices;
    layer.positions = this.buffer(layer.positions, positionBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'orbit positions');
    layer.indices = this.buffer(layer.indices, indexBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'orbit line indices');
    layer.count = indexBytes / 8;
    if (previousPositions !== layer.positions || previousIndices !== layer.indices)
      layer.group = this.device.createBindGroup({layout: this.pipeline.getBindGroupLayout(1), entries: [
        {binding: 0, resource: {buffer: layer.positions}}, {binding: 1, resource: {buffer: layer.indices}}
      ]});
  }

  setLines(layer, positions, indices) {
    this.reserveLines(layer, positions.byteLength, indices.byteLength);
    this.device.queue.writeBuffer(layer.positions, 0, positions);
    this.device.queue.writeBuffer(layer.indices, 0, indices);
  }

  setFourier(fourier, encoder, accuracy=2) {
    const {mpol, ntor, nfp, ns, surfaces} = fourier, modes = mpol * (ntor + 1);
    if (![mpol, ntor, nfp, ns].every(Number.isInteger) || mpol < 1 || ntor < 0 || nfp < 1 || ns < 2 || modes > 4096 ||
        !surfaces.length || surfaces.length > this.device.limits.maxComputeWorkgroupsPerDimension)
      throw Error('Invalid 3D surface dimensions');
    const components = fourier.lasym ? 12 : 6;
    const {thetaSegments,phiSegments}=orbitSurfaceGrid(fourier,accuracy,this.device.limits);
    const row = thetaSegments + 1, vertices = row * (phiSegments + 1);
    const thetaStride = Math.ceil(thetaSegments / 10), phiStride = Math.ceil(phiSegments / 20);
    const indicesPerSurface = 2 * (Math.ceil(phiSegments / phiStride) * thetaSegments + Math.ceil(thetaSegments / thetaStride) * phiSegments);
    this.reserveLines(this.surface, 16 * vertices * surfaces.length, 4 * indicesPerSurface * surfaces.length);
    const topology = `${thetaSegments}:${phiSegments}:${surfaces.length}`;
    if (this.topology !== topology) {
      const indices = new Uint32Array(indicesPerSurface * surfaces.length); let i = 0;
      for (let s = 0; s < surfaces.length; s++) {
        const offset = s * vertices;
        for (let p = 0; p < phiSegments; p += phiStride)
          for (let t = 0; t < thetaSegments; t++) { indices[i++] = offset + p * row + t; indices[i++] = offset + p * row + t + 1; }
        for (let t = 0; t < thetaSegments; t += thetaStride)
          for (let p = 0; p < phiSegments; p++) { indices[i++] = offset + p * row + t; indices[i++] = offset + (p + 1) * row + t; }
      }
      this.device.queue.writeBuffer(this.surface.indices, 0, indices); this.topology = topology;
    }
    const meshTopology = `${thetaSegments}:${phiSegments}`;
    if (this.meshTopology !== meshTopology) {
      const triangles = new Uint32Array(6 * thetaSegments * phiSegments); let i = 0;
      for (let p = 0; p < phiSegments; p++) for (let t = 0; t < thetaSegments; t++) {
        const a = p * row + t, b = a + row;
        triangles.set([a, b, a + 1, a + 1, b, b + 1], i); i += 6;
      }
      this.triangles = this.buffer(this.triangles, triangles.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, 'orbit surface triangles');
      this.device.queue.writeBuffer(this.triangles, 0, triangles);
      this.triangleCount = triangles.length; this.meshTopology = meshTopology;
    }
    this.normals = this.buffer(this.normals, 16 * vertices * surfaces.length,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, 'orbit surface normals');
    this.materials = this.buffer(this.materials, 48 * surfaces.length,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'orbit surface materials and angles');
    const field = orbitFieldData(fourier);
    if(this.fourier!==fourier) {
      const scalars = new Float32Array(field ? 2 * field.points * surfaces.length : 4);
      if (field && !fourier.gpu) surfaces.forEach((surface, source) => {
        if (surface.index === 0) return;
        for (let point = 0; point < field.points; point++) {
          const offset = 2 * (source * field.points + point);
          scalars[offset] = surface.bmag[point]; scalars[offset + 1] = surface.gradb[point];
        }
      });
      this.fieldValues = this.buffer(this.fieldValues, scalars.byteLength,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'orbit magnetic surface scalars');
      if (fourier.gpu) surfaces.forEach((surface, s) => {
        const bytes = 8 * field.points;
        encoder.copyBufferToBuffer(fourier.gpu.values, surface.index * bytes, this.fieldValues, s * bytes, bytes);
      });
      else this.device.queue.writeBuffer(this.fieldValues, 0, scalars);
      const coefficients = new Float32Array(surfaces.length * (components * modes + 1));
      if (!fourier.gpu) surfaces.forEach((surface, s) => {
        if (surface.coefficients.length !== components * modes || !Number.isInteger(surface.index) || surface.index < 0 || surface.index >= ns) throw Error('Invalid 3D surface coefficients');
        coefficients.set(surface.coefficients, s * (components * modes + 1));
        coefficients[s * (components * modes + 1) + components * modes] = surface.index / (ns - 1);
      });
      if (!coefficients.every(Number.isFinite)) throw Error('3D surface coefficients exceed rendering precision');
      this.coefficients = this.buffer(this.coefficients, coefficients.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'orbit Fourier coefficients');
      if (fourier.gpu) surfaces.forEach((surface, s) => {
        const bytes = 4 * (components * modes + 1);
        encoder.copyBufferToBuffer(fourier.gpu.coefficients, surface.index * bytes, this.coefficients, s * bytes, bytes);
      });
      else this.device.queue.writeBuffer(this.coefficients, 0, coefficients);
    }
    this.meshGroup = this.device.createBindGroup({layout: this.opaquePipeline.getBindGroupLayout(1), entries: [
      {binding: 0, resource: {buffer: this.surface.positions}}, {binding: 1, resource: {buffer: this.normals}},
      {binding: 2, resource: {buffer: this.meshParams}}, {binding: 3, resource: {buffer: this.materials}},
      {binding: 4, resource: {buffer: this.fieldValues}}
    ]});
    this.device.queue.writeBuffer(this.meshParams, 0, new Uint32Array([mpol, ntor, nfp, ns, thetaSegments, phiSegments, vertices, components,
      field?.ntheta || 1, field?.nzeta || 1, 0, 0]));
    const group = this.device.createBindGroup({layout: this.surfacePipeline.getBindGroupLayout(0), entries: [
      {binding: 0, resource: {buffer: this.meshParams}}, {binding: 1, resource: {buffer: this.coefficients}},
      {binding: 2, resource: {buffer: this.surface.positions}}, {binding: 3, resource: {buffer: this.radiusBuffer}},
      {binding: 4, resource: {buffer: this.normals}}
    ]});
    encoder.clearBuffer(this.radiusBuffer, 0, 4);
    const pass = encoder.beginComputePass({label: 'build Fourier surfaces'});
    pass.setPipeline(this.surfacePipeline); pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(vertices / 64), surfaces.length); pass.end();
    this.mesh = {thetaSegments, phiSegments, vertices, surfaces: surfaces.length};
    this.fourier = fourier; this.meshAccuracy=accuracy;this.materialKey = null;
    this.fieldSectionSource = null;
  }

  setSurfaceView(settings) {
    const key = JSON.stringify(settings || ORBIT_SURFACE_DEFAULTS);
    if (this.materialKey === key) return;
    this.surfaceLayout = orbitSurfaceLayout(this.fourier, settings);
    const data = new Float32Array(12 * this.fourier.surfaces.length), radians = Math.PI / 180;
    const field = this.surfaceLayout.field;
    // Consecutive visible surfaces can skip radial samples in the nested viewer.
    for (const surface of this.surfaceLayout.surfaces) data.set([...surface.color, surface.innerSource ?? -1,
      surface.start * radians, surface.end * radians, surface.fade * radians, Number(surface.outer),
      field ? orbitFieldInfo(field.quantity).index : -1, field?.range[0] || 0, field?.range[1] || 0,
      Number(this.surfaceLayout.settings.fieldReverse) | (Number(this.surfaceLayout.settings.fieldContours) << 1) |
      (Number(this.surfaceLayout.settings.fieldAccuracy === 3) << 2) |
      (Number(this.surfaceLayout.settings.showMesh) << 3)], 12 * surface.source);
    this.device.queue.writeBuffer(this.materials, 0, data);
    this.materialKey = key;
  }

  setSection(section) {
    if (section?.gpu) {
      const indices = new Uint32Array(2 * section.segments);
      for (let i=0;i<section.segments;i++) indices.set([i,i+1],2*i);
      this.reserveLines(this.section, 16 * (section.segments+1), indices.byteLength);
      this.device.queue.writeBuffer(this.section.indices, 0, indices);
      this.section.group = this.device.createBindGroup({layout: this.pipeline.getBindGroupLayout(1), entries: [
        {binding:0,resource:{buffer:section.gpu}}, {binding:1,resource:{buffer:this.section.indices}}
      ]});
      this.sectionSource = section; return;
    }
    if (!section?.length) { this.section.count = 0; this.sectionSource = section; return; }
    const count = section.length / 3, positions = new Float32Array(4 * count), indices = new Uint32Array(2 * (count - 1));
    for (let i = 0; i < count; i++) {
      positions.set(section.slice(3 * i, 3 * i + 3), 4 * i); positions[4 * i + 3] = -1;
      if (i + 1 < count) { indices[2 * i] = i; indices[2 * i + 1] = i + 1; }
    }
    this.setLines(this.section, positions, indices); this.sectionSource = section;
  }

  setFieldSection(section) {
    const colored=!!section.layout.range;
    if (this.fieldSectionSource !== section.points||this.fieldSectionGeneration!==section.generation||this.fieldSectionColored!==colored) {
      if (section.gpu || section.residentPoints) this.fieldSectionPoints = section.points;
      else {
        this.ownedFieldSectionPoints = this.buffer(this.ownedFieldSectionPoints, section.points.byteLength,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'orbit R-Z section points');
        this.fieldSectionPoints = this.ownedFieldSectionPoints;
        this.device.queue.writeBuffer(this.fieldSectionPoints, 0, section.points);
      }
      // These source indices address the full section, even when the resident
      // renderer keeps only the LCFS in its surrounding wireframe mesh.
      const surfaces=section.layout.surfaces;
      const sources=sectionSurfaceSources({surfaces}).map(i=>surfaces[i].source);
      const lineSources=new Uint32Array(sources.flatMap((source,i)=>[source,Number(i===sources.length-1)|(Number(colored)<<1)]));
      this.fieldSectionLineCount=sources.length;
      this.fieldSectionLineSources=this.buffer(this.fieldSectionLineSources,lineSources.byteLength,
        GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC,'orbit section flux sources');
      this.device.queue.writeBuffer(this.fieldSectionLineSources,0,lineSources);
      this.fieldSectionLineGroup=this.device.createBindGroup({layout:this.fieldSectionLinePipeline.getBindGroupLayout(1),entries:
        [this.fieldSectionParams,this.fieldSectionPoints,this.fieldSectionLineSources].map((buffer,binding)=>({binding,resource:{buffer}}))});
      this.fieldSectionGroup=null;
      if(colored) {
        const strips = new Uint32Array(section.layout.strips);
        this.fieldSectionStrips = this.buffer(this.fieldSectionStrips, strips.byteLength,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'orbit sampled radial strips');
        this.device.queue.writeBuffer(this.fieldSectionStrips, 0, strips);
        this.fieldSectionGroup = this.device.createBindGroup({layout: this.fieldSectionPipeline.getBindGroupLayout(1), entries:
          [this.fieldSectionParams, this.meshParams, this.fieldSectionPoints, this.fieldSectionStrips, section.gpu || this.fieldValues]
            .map((buffer, binding) => ({binding, resource: {buffer}}))});
      }
      this.fieldSectionSource = section.points;
      this.fieldSectionGeneration = section.generation;
      this.fieldSectionColored=colored;
    }
    const data = new ArrayBuffer(32);
    new Float32Array(data).set([section.phi, orbitFieldInfo(section.layout.quantity).index, ...(section.layout.range||[0,0])]);
    new Uint32Array(data).set([section.segments, Number(section.layout.reverse), Number(section.layout.contours), orbitAccuracy(section.layout.accuracy)], 4);
    this.device.queue.writeBuffer(this.fieldSectionParams, 0, data);
  }

  setCoils(coils) {
    if (coils?.indices.length) this.setLines(this.coils, coils.positions, coils.indices);
    else this.coils.count = 0;
    this.device.queue.writeBuffer(this.radiusBuffer, 4, new Float32Array([coils?.radius || 0]));
    this.coilSource = coils;
  }

  resize(width, height, fading) {
    if (this.color && this.canvas.width === width && this.canvas.height === height && (!fading || this.frontView)) return;
    for (const target of this.targets) target.destroy();
    this.targets.length = 0; this.frontView = null;
    this.canvas.width = width; this.canvas.height = height;
    const texture = (format, label) => {
      const target = this.device.createTexture({size: [width, height], sampleCount: 4, format, label,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING});
      this.targets.push(target); return target;
    };
    this.color = texture(this.format, 'orbit multisampling');
    this.depth = texture('depth32float', 'orbit depth');
    this.colorView = this.color.createView(); this.depthView = this.depth.createView();
    if (fading) {
      this.frontView = texture('rgba16float', 'orbit front layers').createView();
      this.layerView = texture('rgba16float', 'orbit current layer and tail').createView();
      this.revealageView = texture('rgba8unorm', 'orbit tail revealage').createView();
      this.peelDepthViews = [0, 1].map(i => texture('depth32float', `orbit peel depth ${i}`).createView());
      this.finalView = texture(this.format, 'orbit composited samples').createView();
      this.peelGroups = this.peelDepthViews.map(previous => this.device.createBindGroup({
        layout: this.peelPipeline.getBindGroupLayout(2),
        entries: [this.depthView, previous, this.frontView].map((resource, binding) => ({binding, resource}))}));
      this.peelCompositeGroup = this.device.createBindGroup({layout: this.peelCompositePipeline.getBindGroupLayout(0),
        entries: [{binding: 0, resource: this.layerView}]});
      this.compositeGroup = this.device.createBindGroup({layout: this.compositePipeline.getBindGroupLayout(0),
        entries: [this.colorView, this.frontView, this.layerView, this.revealageView]
          .map((resource, binding) => ({binding, resource}))});
    }
  }

  draw(state) {
    const rect = state.viewport;
    if (!rect) throw Error('Supply a viewport in CSS pixels');
    if (rect.width < 2 || rect.height < 2 || !state.fourier) return;
    const encoder = this.device.createCommandEncoder({label: 'orbit frame'});
    const volumeRequested=!state.fieldSection&&!state.inset&&['volume','contour'].includes(state.surfaceView?.style);
    let meshFourier=state.fourier;
    if(volumeRequested&&!state.volumeFourier) {
      if(this.volumeMeshSource!==state.fourier) {
        const f=state.fourier,outer=f.surfaces.reduce((best,s,i)=>s.index>f.surfaces[best].index?i:best,0);
        this.volumeMesh={...f,surfaces:[f.surfaces[outer]],
          ...(f.resident?{resident:{ranges:[f.resident.ranges[outer]],axisEstimate:false}}:{})};
        this.volumeMeshSource=f;
      }
      meshFourier=this.volumeMesh;
    }
    const meshAccuracy=!state.fieldSection&&!state.inset&&state.surfaceView?.style==='field'?orbitAccuracy(state.surfaceView.fieldAccuracy):2;
    if (this.fourier !== meshFourier||this.meshAccuracy!==meshAccuracy) this.setFourier(meshFourier, encoder,meshAccuracy);
    this.setSurfaceView(state.surfaceView);
    const fieldSection = state.fieldSection;
    const volumeSource=state.volumeFourier||state.fourier;
    const contour=this.surfaceLayout.settings.style==='contour',contourAccuracy=contour?this.surfaceLayout.settings.contourAccuracy:2;
    const volume=volumeRequested&&!!orbitFieldSectionLayout(volumeSource,this.surfaceLayout.settings.quantity).range&&this.volume.setSource(volumeSource,encoder,contourAccuracy,contour);
    const shaded = !volumeRequested && !fieldSection && this.surfaceLayout.settings.style !== 'wireframe' && !state.inset;
    const outer = this.surfaceLayout.surfaces.at(-1);
    const fading = shaded && outer && outer.fade < outer.end;
    if (this.sectionSource !== state.section) this.setSection(state.section);
    if (this.coilSource !== state.coils) this.setCoils(state.coils);
    if (fieldSection) this.setFieldSection(fieldSection);
    const limit = this.device.limits.maxTextureDimension2D;
    const dpr = Math.min(volume?1:2, state.viewport.dpr || 1, limit / rect.width, limit / rect.height,
      volume?1000/Math.max(rect.width,rect.height):Infinity);
    const width = Math.max(1, Math.round(rect.width * dpr)), height = Math.max(1, Math.round(rect.height * dpr));
    this.resize(width, height, fading);
    const palette = state.palette || ['#167d8d', '#b75c45', '#725b9d', '#5d766f'];
    if (palette.length !== 4) throw Error('Supply four palette colors');
    const theme = palette.join(':');
    if (this.theme !== theme) {
      palette.forEach((hex, i) => {
        if (!/^#[0-9a-f]{6}$/i.test(hex)) throw Error('Palette colors must be six-digit hex values');
        this.camera.set([1, 3, 5].map(start => parseInt(hex.slice(start, start + 2), 16) / 255), 8 + 4 * i);
      });
      this.theme = theme;
    }
    const axis=state.axisFrame;
    this.camera.set([Math.cos(state.yaw), Math.sin(state.yaw), Math.cos(state.pitch), Math.sin(state.pitch), width, height, axis?.zoom||state.zoom, dpr]);
    this.camera.fill(0,24);
    if(axis)this.camera.set([...axis.eye,1,...axis.right,0,...axis.up,0,...axis.forward,0],24);
    this.camera[39]=Number(volume);
    this.device.queue.writeBuffer(this.cameraBuffer, 0, this.camera);
    const output = this.context.getCurrentTexture().createView();
    const pass = encoder.beginRenderPass({label: 'orbit opaque surfaces and overlays',
      colorAttachments: [{view: this.colorView, resolveTarget: fading || volume ? undefined : output,
        clearValue: {r: 0, g: 0, b: 0, a: 0}, loadOp: 'clear', storeOp: fading || volume ? 'store' : 'discard'}],
      depthStencilAttachment: {view: this.depthView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: fading || volume ? 'store' : 'discard'}
    });
    pass.setBindGroup(0, this.cameraGroup);
    if (fieldSection?.layout.range) {
      pass.setPipeline(this.fieldSectionPipeline); pass.setBindGroup(1, this.fieldSectionGroup);
      pass.draw(6 * fieldSection.segments, fieldSection.layout.strips.length / 2);
    }
    if(fieldSection&&sectionLineMode(fieldSection.layout.lines,fieldSection.layout.contours)==='flux'&&this.fieldSectionLineCount) {
      // Overlay the coplanar curves without writing depth. Subsequent context
      // and coils still test against the filled plane, including its edges.
      pass.setPipeline(this.fieldSectionLinePipeline);pass.setBindGroup(1,this.fieldSectionLineGroup);
      pass.draw(6,fieldSection.segments*this.fieldSectionLineCount);
    }
    if (shaded) {
      pass.setPipeline(this.opaquePipeline); pass.setBindGroup(1, this.meshGroup);
      pass.setIndexBuffer(this.triangles, 'uint32');
      for (const surface of this.surfaceLayout.surfaces) pass.drawIndexed(this.triangleCount, 1, 0, 0, surface.source);
      if (this.surfaceLayout.settings.style === 'surfaces') {
        pass.setPipeline(this.endPipeline);
        for (const surface of this.surfaceLayout.surfaces) {
          // Close only the start. The trailing fade remains transparent.
          if (surface.startFace)
            pass.draw(2 * (2 * this.mesh.thetaSegments + 1), 1, 0, surface.source);
        }
      }
    }
    pass.setPipeline(shaded || volume ? this.solidLinePipeline : this.pipeline);
    for (const layer of this.layers) if (layer.count && (layer !== this.coils || state.showCoils) &&
        (layer !== this.surface || !shaded&&!volume) && (layer !== this.section || !fieldSection)) {
      pass.setBindGroup(1, layer.group);
      // The outer wireframe locates the moving section without obscuring its
      // quantitative colors with every interior flux surface.
      if (fieldSection && layer === this.surface) {
        const outer = fieldSection.layout.surfaces.at(-1);
        if (outer) pass.draw(6, layer.count / this.mesh.surfaces, 0, (fieldSection.outerSource ?? outer.source) * layer.count / this.mesh.surfaces);
      } else pass.draw(6, layer.count);
    }
    pass.end();
    if (fading) {
      // Each pass finds the next intersection at every MSAA sample. Composite
      // those samples before resolving, so coverage edges obey the same order.
      const clear = encoder.beginRenderPass({label: 'orbit initialize depth peeling',
        colorAttachments: [{view: this.frontView, clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store'}],
        depthStencilAttachment: {view: this.peelDepthViews[0], depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store'}});
      clear.end();
      for (let layer = 0; layer < ORBIT_PEEL_LAYERS; layer++) {
        const peel = encoder.beginRenderPass({label: `orbit transparent layer ${layer + 1}`,
          colorAttachments: [{view: this.layerView, clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store'}],
          depthStencilAttachment: {view: this.peelDepthViews[(layer + 1) % 2],
            depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store'}});
        peel.setPipeline(this.peelPipeline); peel.setBindGroup(0, this.cameraGroup);
        peel.setBindGroup(1, this.meshGroup); peel.setBindGroup(2, this.peelGroups[layer % 2]);
        peel.setIndexBuffer(this.triangles, 'uint32'); peel.drawIndexed(this.triangleCount, 1, 0, 0, outer.source);
        peel.end();
        const accumulate = encoder.beginRenderPass({label: 'orbit accumulate front layers',
          colorAttachments: [{view: this.frontView, loadOp: 'load', storeOp: 'store'}]});
        accumulate.setPipeline(this.peelCompositePipeline); accumulate.setBindGroup(0, this.peelCompositeGroup);
        accumulate.draw(3); accumulate.end();
      }
      const tail = encoder.beginRenderPass({label: 'orbit remaining transparent folds', colorAttachments: [
        {view: this.layerView, clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store'},
        {view: this.revealageView, clearValue: [1, 1, 1, 1], loadOp: 'clear', storeOp: 'store'}
      ]});
      tail.setPipeline(this.tailPipeline); tail.setBindGroup(0, this.cameraGroup);
      tail.setBindGroup(1, this.meshGroup); tail.setBindGroup(2, this.peelGroups[ORBIT_PEEL_LAYERS % 2]);
      tail.setIndexBuffer(this.triangles, 'uint32'); tail.drawIndexed(this.triangleCount, 1, 0, 0, outer.source);
      tail.end();
      const composite = encoder.beginRenderPass({label: 'orbit surface composite',
        colorAttachments: [{view: this.finalView, resolveTarget: output, loadOp: 'clear', storeOp: 'discard', clearValue: [0, 0, 0, 0]}]});
      composite.setPipeline(this.compositePipeline); composite.setBindGroup(0, this.compositeGroup);
      composite.draw(3); composite.end();
    }
    if(volume)this.volume.draw(encoder,output,this.surfaceLayout.settings);
    this.device.queue.submit([encoder.finish()]);
    this.surfaceStyle = fieldSection ? 'section' : volume || shaded ? this.surfaceLayout.settings.style : 'wireframe';
    this.cameraMode=axis?'axis':'orbit';
    if (this.canvas.dataset) { this.canvas.dataset.renderer = 'webgpu'; this.canvas.dataset.surfaceStyle = this.surfaceStyle; this.canvas.dataset.camera=this.cameraMode; }
    return true;
  }

  destroy() {
    this.volume?.destroy();
    for (const buffer of this.buffers) buffer.destroy();
    this.buffers.clear();
    for (const target of this.targets) target.destroy();
    this.targets.length = 0;
    this.context?.unconfigure(); if (this.ownsDevice) this.device.destroy();
  }
}


export {SectionGeometry, SectionRenderer, EquilibriumRenderer};
