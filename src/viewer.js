import {EquilibriumRenderer, SectionGeometry, SectionRenderer} from './renderer.js';
import {orbitSurfaceSettings, orbitCameraSettings, orbitCameraFrame, orbitFieldSectionLayout, sectionLineMode} from './model.js';
import {validateEquilibrium, coilGeometry} from './geometry.js';

// All GPU work stays on this viewer's device and queue, including borrowed data.
export async function createViewer({canvas, sectionCanvas, device, equilibrium, viewport, sectionViewport,
  view = {}, palette, onError = () => {}, signal} = {}) {
  if (!canvas?.getContext) throw Error('Supply an HTMLCanvasElement or OffscreenCanvas');
  signal?.throwIfAborted();
  const renderer = await EquilibriumRenderer.create(canvas, device);
  let geometry, sectionRenderer;
  try {
    geometry = new SectionGeometry(renderer.device);
    await geometry.initialize();
    if (sectionCanvas) sectionRenderer = await SectionRenderer.create(sectionCanvas, renderer.device, geometry);
    signal?.throwIfAborted();
  } catch (error) {
    sectionRenderer?.destroy(); geometry?.destroy(); renderer.destroy(); throw error;
  }
  let disposed = false, destruction, failure, data, coils, outline;
  let state = {yaw: -.55, pitch: .42, zoom: 1, showCoils: true,
    camera: orbitCameraSettings(), surfaceView: orbitSurfaceSettings(),
    section: {enabled: false, phi: 0, colored: true, lines: 'flux'}};
  const listeners = new Set();
  const report = error => {
    if (!disposed) { failure = error; onError(error); }
  };
  const gpuError = event => report(event.error);
  renderer.device.addEventListener('uncapturederror', gpuError);
  renderer.device.lost.then(info => report(Error('WebGPU device lost: ' + info.message)));
  const check = () => { if (disposed) throw Error('Viewer is disposed'); if (failure) throw failure; };
  function dimensions(target, supplied) {
    const rect = !supplied && target.getBoundingClientRect?.();
    const result = supplied || (rect ? {width: rect.width, height: rect.height,
      dpr: target.ownerDocument?.defaultView?.devicePixelRatio || 1} : null);
    if (!result || ![result.width, result.height, result.dpr ?? 1].every(Number.isFinite) ||
        result.width < 0 || result.height < 0 || (result.dpr ?? 1) <= 0)
      throw Error('Supply a finite viewport in CSS pixels, including for OffscreenCanvas');
    return result;
  }
  const snapshot = () => ({...state, camera: {...state.camera}, surfaceView: {...state.surfaceView}, section: {...state.section}});
  function render() {
    check();
    if (!data) return false;
    const field = orbitFieldSectionLayout(data, state.surfaceView.quantity,
      state.surfaceView.fieldReverse, state.section.lines === 'contours', state.surfaceView.fieldAccuracy);
    geometry.setFourier(data, data.gpu?.coefficients);
    geometry.update(state.section.phi);
    outline ||= {gpu: geometry.outline, segments: geometry.segments};
    const section = {phi: state.section.phi, layout: {...field, lines: state.section.lines},
      segments: geometry.segments, generation: geometry.generation, points: geometry.points,
      residentPoints: true, gpu: data.gpu?.values};
    const frame = {...state, fourier: data, coils, section: outline,
      fieldSection: state.section.enabled ? section : null,
      viewport: dimensions(canvas, viewport), palette};
    frame.axisFrame = orbitCameraFrame(frame);
    const drawn = renderer.draw(frame);
    if (sectionRenderer) sectionRenderer.draw({fourier: data, phi: state.section.phi, layout: field,
      colored: state.section.colored, lines: state.section.lines, gpu: data.gpu?.values,
      viewport: dimensions(sectionCanvas, sectionViewport), palette: [[.09,.49,.55], [.12,.15,.18]]});
    return Boolean(drawn);
  }
  const api = {
    device: renderer.device,
    canvas,
    setEquilibrium(value) {
      check(); validateEquilibrium(value, renderer.device);
      // A new descriptor invalidates geometry and range caches on every update.
      data = {...value, surfaces: value.surfaces.map(surface => ({...surface})),
        ...(value.fieldGrid ? {fieldGrid: {...value.fieldGrid}} : {})};
      outline = null;
      render(); for (const listener of listeners) listener(snapshot());
    },
    setView(value) {
      check();
      const next = {...state, ...value,
        camera: orbitCameraSettings({...state.camera, ...value.camera}),
        surfaceView: orbitSurfaceSettings({...state.surfaceView, ...value.surfaceView}),
        section: {...state.section, ...value.section}};
      if (![next.yaw, next.pitch, next.zoom, next.section.phi].every(Number.isFinite) || next.zoom <= 0)
        throw Error('View angles and zoom must be finite; zoom must be positive');
      next.section.lines = sectionLineMode(next.section.lines);
      state = next; render(); for (const listener of listeners) listener(snapshot());
    },
    getView: snapshot,
    setCoils(curves) { check(); coils = coilGeometry(curves); render(); },
    setPalette(value) {
      check();
      if (value?.length !== 4 || !value.every(color => /^#[0-9a-f]{6}$/i.test(color)))
        throw Error('Supply four six-digit hex palette colors');
      palette = [...value]; render();
    },
    resize(value, sectionValue) { check(); viewport = value; sectionViewport = sectionValue; render(); },
    render,
    subscribe(listener) { check(); listeners.add(listener); return () => listeners.delete(listener); },
    async clear() {
      check(); data = undefined; outline = undefined;
      const encoder = renderer.device.createCommandEncoder();
      for (const target of [renderer, sectionRenderer]) if (target) {
        const pass = encoder.beginRenderPass({colorAttachments: [{
          view: target.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0,0,0,0]
        }]});
        pass.end();
      }
      renderer.device.queue.submit([encoder.finish()]);
      await renderer.device.queue.onSubmittedWorkDone();
    },
    destroy() {
      if (disposed) return destruction;
      disposed = true; listeners.clear();
      renderer.device.removeEventListener('uncapturederror', gpuError);
      destruction = (async () => {
        try { await renderer.device.queue.onSubmittedWorkDone(); } catch {}
        sectionRenderer?.destroy(); geometry.destroy(); renderer.destroy();
        data = undefined; coils = undefined;
      })();
      return destruction;
    }
  };
  try {
    api.setView(view);
    if (palette) api.setPalette(palette);
    if (equilibrium) api.setEquilibrium(equilibrium);
    return api;
  } catch (error) { await api.destroy(); throw error; }
}
