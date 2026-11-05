# Changelog

## 0.1.0 — 2026-11-05

- Extract WebGPU surfaces, fields, cross-sections, fog and isosurfaces from
  cuMES into an ESM package with TypeScript declarations.
- Add a standalone viewer API and optional camera, surface and field controls.
  Support HTMLCanvasElement, OffscreenCanvas, orbit and magnetic-axis cameras,
  coil overlays, and explicit disposal.
- Accept physical six- or twelve-family Fourier coefficients and optional
  magnetic-field samples. Borrow GPU buffers on their owning device without
  full CPU readback. File readers and solver-specific conversion stay outside
  the package. Rendering uses f32 and requires WebGPU in a secure context.
