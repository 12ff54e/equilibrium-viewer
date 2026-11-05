import assert from 'node:assert/strict';
import test from 'node:test';
import {equilibrium} from '../examples/equilibrium.js';
import {fourierPoint, validateEquilibrium, fieldData, EquilibriumRenderer} from '../src/index.js';

test('physical Fourier convention agrees with independent cylindrical harmonics', () => {
  for (const asymmetric of [false,true]) for (const periods of [1,3,5]) {
    const f = equilibrium({asymmetric, periods});
    validateEquilibrium(f);
    for (const surface of f.surfaces) for (const theta of [0,.3,1.9,2*Math.PI]) for (const phi of [0,.7,2*Math.PI/periods,2*Math.PI]) {
      const radius = .7*Math.sqrt(surface.index/(f.ns-1));
      const expected = [3+radius*Math.cos(theta)+(asymmetric?.1*Math.sin(periods*phi):0),
        radius*Math.sin(theta)+(asymmetric?.06*Math.cos(periods*phi):0)];
      const actual = fourierPoint(f,surface.coefficients,theta,phi);
      actual.forEach((value,i)=>assert(Math.abs(value-expected[i])<1e-14));
    }
  }
});
test('portable data rejects malformed rows before GPU allocation', () => {
  for (const corrupt of [f=>f.nfp=0,f=>f.ns=1,f=>f.surfaces[1].index=0,
    f=>f.surfaces[1].coefficients[0]=Infinity,f=>f.surfaces[1].coefficients=new Float32Array(2),
    f=>f.surfaces[1].gradb[0]=-1,f=>f.fieldGrid.ntheta=0]) {
    const f=equilibrium();corrupt(f);assert.throws(()=>validateEquilibrium(f));
  }
  const f=equilibrium();delete f.fieldGrid;f.surfaces.forEach(s=>{delete s.bmag;delete s.gradb;});
  validateEquilibrium(f);assert.equal(fieldData(f),null);
});
test('borrowed descriptors require same device, storage/copy usage, size, order and ranges', () => {
  const portable=equilibrium(),device={};
  const f={...portable,gpu:{device,coefficients:{size:7*49*4,usage:132},values:{size:7*32*16*8,usage:132}},
    resident:{ranges:fieldData(portable).ranges}};
  validateEquilibrium(f,device);
  assert.throws(()=>validateEquilibrium(f,{}),/owning device/);
  for(const corrupt of [f=>f.gpu.coefficients.size=4,f=>f.gpu.values.usage=128,
    f=>f.surfaces.reverse(),f=>f.resident.ranges[1].gradlnb=[Infinity,2]]) {
    const bad=structuredClone(f);bad.gpu.device=device;corrupt(bad);assert.throws(()=>validateEquilibrium(bad,device));
  }
});
test('changing section source never destroys borrowed point buffers', () => {
  globalThis.GPUBufferUsage={STORAGE:128,COPY_DST:8,COPY_SRC:4};
  const device={limits:{maxStorageBufferBindingSize:1e6},queue:{writeBuffer(){}},
    createBuffer({size}){return {size,destroy(){this.destroyed=true;}};},createBindGroup(){return {};}};
  const renderer=new EquilibriumRenderer({},device,false);
  renderer.fieldSectionLinePipeline={getBindGroupLayout(){return {};}};
  const borrowed={size:16,destroy(){throw Error('Destroyed borrowed buffer');}};
  const layout={range:null,surfaces:[{index:1,source:0}]};
  renderer.setFieldSection({points:borrowed,residentPoints:true,layout,generation:1});
  renderer.setFieldSection({points:new Float32Array(64),layout,generation:2});
  assert.notEqual(renderer.fieldSectionPoints,borrowed);
  renderer.destroy();delete globalThis.GPUBufferUsage;
});
