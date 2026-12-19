# equilibrium-viewer

A WebGPU viewer for magnetic equilibria. It renders Fourier surfaces, wireframes,
sampled magnetic fields, toroidal cross-sections, fog and isosurfaces. It includes
orbit and magnetic-axis cameras, coil overlays, and optional DOM controls.

The package is ESM, has TypeScript declarations, and has no runtime dependencies.
It works with HTMLCanvasElement and OffscreenCanvas. It needs WebGPU in a secure
context (HTTPS or localhost). It does not contain a solver or file readers.

Install the tagged source with
`npm install https://github.com/12ff54e/equilibrium-viewer/archive/refs/tags/v0.1.0.tar.gz`.
To install a local build, run `npm pack --pack-destination /path/to/output`, then
install the resulting `.tgz` in the consuming project.

## Use

```js
import {createViewer} from '@12ff54e/equilibrium-viewer';
import {mountControls} from '@12ff54e/equilibrium-viewer/controls';
import '@12ff54e/equilibrium-viewer/style.css'; // with a CSS-aware bundler

const viewer = await createViewer({canvas, sectionCanvas, equilibrium});
const controls = mountControls(panel, viewer);
viewer.setView({surfaceView: {style: 'field', quantity: 'bmag'}});
// On teardown:
controls.destroy();
await viewer.destroy();
```

Give each canvas a CSS width and height. Controls are optional and require an HTML
canvas. They manage pointer rotation, wheel zoom, animation, and resize events.
Without controls, call `viewer.render()` after a canvas changes size. Supply
`viewport: {width, height, dpr}` for an OffscreenCanvas; use `viewer.resize()` when
it changes. A worker can import the main entry without DOM globals. See
[examples/index.html](examples/index.html) and [examples/worker.mjs](examples/worker.mjs).

`setView()` merges partial camera, surface and section settings. Section `phi`,
orbit `yaw` and `pitch` use radians. Camera `angle` and `sectionOffset`, and surface
cutaway angles, use degrees. `surface` is normalized toroidal flux `s`, not minor
radius. `contourLevel` is a fraction of the sampled quantity's displayed range.
Quantities are `bmag`, `gradb`, and `gradlnb`; the last is derived as `gradb / bmag`.
A zero or unrepresentable field strength disables its logarithmic view.

In `surfaces` mode, each cut starts with a solid face that extends to the
preceding visible surface. The innermost face closes to a disk. A fading outer
surface keeps its starting face. Set `surfaceView.showMesh` to draw a grid on
the surfaces and their ends. Set `surfaceView.focus` to a source array index
to highlight that surface, or use `-1` to show all colors at full strength.

`setPalette()` takes four six-digit hex colors for surface, section, coil and
auxiliary line colors. `setCoils()` takes arrays of XYZ polylines in metres; repeat
the first point to close a coil. `subscribe()` reports view changes and returns an
unsubscribe function. `clear()` clears both canvases and waits for submitted GPU
work. `setEquilibrium()` can then load another result. `destroy()` waits for work,
releases owned resources, and is idempotent. Destroy controls before the viewer.

## Equilibrium data

The public descriptor is `{ns, mpol, ntor, nfp, lasym, surfaces, fieldGrid?}`.
It uses **physical** coefficients: restore any solver radius references and
combine compensated words before passing data to this package.

- `ns` is the full radial grid size, at least two. Each surface has a unique full
  grid `index`, with `s = index / (ns - 1)`. CPU surfaces may be sparse or shuffled.
- Each surface has `coefficients`, an array of `6 * mpol * (ntor + 1)` numbers.
  Families are `Rcc, Zsc, Lsc, Rss, Zcs, Lcs`. With `lasym: true`, append
  `Rsc, Zcc, Lcc, Rcs, Zss, Lss`, for twelve families. Within each family,
  mode index is `m * (ntor + 1) + n`. Lambda families are retained but not rendered.
- The first/second suffix denotes cosine or sine of `m * theta` and
  `n * nfp * phi`. `phi` is the physical toroidal angle in radians. R and Z use
  metres. Coefficients must be finite and representable as f32; GPU rendering
  uses f32 even when CPU input is Float64Array.
- Optional `fieldGrid: {ntheta, nzeta}` describes a periodic grid over one field
  period, with theta contiguous: `thetaIndex + zetaIndex * ntheta`. Every nonaxis
  surface must then supply `bmag` in tesla and `gradb` in tesla/metre, both of that
  grid's length. These are finite, nonnegative physical samples, without repeated
  angular endpoints. Geometry-only descriptors omit `fieldGrid`.
- The axis is not a closed surface. Portable field views leave the unsampled core
  empty. Magnetic-axis cameras need the axis surface's CPU coefficients; they
  use its m=0 families. If no valid axis is supplied, the camera falls back to orbit.

Descriptors and their arrays must stay unchanged between calls. Call
`setEquilibrium()` again after changing them, including after GPU buffer updates.
The function validates descriptors before rendering and invalidates cached geometry
and ranges. It does not convert Fourier conventions or units.

## Borrow GPU data

Pass `device` to `createViewer()` and add these fields to the descriptor:

```js
{
  gpu: {device, coefficients: coefficientBuffer, values: scalarBuffer},
  resident: {ranges: perSurfaceRanges, axisEstimate: false}
}
```

Both buffers must belong to that exact device and have `STORAGE | COPY_SRC`
usage. GPU descriptors require all `ns` surfaces, ordered by radial index.
Coefficients are f32 rows of `families * modes + 1` words: the physical families
followed by `s`. Scalars are interleaved f32 `[bmag, gradb]`, ordered by radial
surface, then zeta, then theta. `ranges[index]` contains `{bmag: [min,max],
gradb: [min,max], gradlnb: [min,max] | null}`. Supply true bounds over each row;
the viewer does not read buffers back to compute or verify them. Set
`axisEstimate: true` only when the axis scalar row and its ranges are valid.

The viewer borrows the device and input buffers. It never destroys them, requests
a second device, or reads their full contents back to the CPU. It owns derived
geometry, selected GPU copies and render targets. Keep borrowed buffers alive
until `clear()`, replacement work followed by `device.queue.onSubmittedWorkDone()`,
or `destroy()` completes. Separate viewer instances can share a device.

An `onError` callback reports uncaptured GPU errors and device loss. Later draw
calls throw after failure. Destroy the viewer and create another after device
loss. An AbortSignal can cancel initialization; in-progress pipeline creation
finishes before cleanup. The signal does not control an initialized viewer.

`EquilibriumRenderer`, `SectionGeometry`, `SectionRenderer` and `VolumeRenderer`
are lower-level exports for host applications that own scheduling and controls.
They require explicit viewports and palettes and leave descriptor validation and
GPU completion before disposal to the caller. cuMES uses these exports to retain
its existing worker display protocol and UI. Its solver-buffer conversion remains
in cuMES; the package has no dependency on cuMES or webui.

## Development

```sh
npm ci
npm test
npm run test:types
npm run test:package
node tests/browser-run.mjs http://localhost:PORT/path/to/tests/browser.html
```

Types are checked with TypeScript 7's DOM WebGPU declarations. Older TypeScript
consumers need compatible WebGPU ambient types in their own compiler setup.
Serve this directory over localhost or HTTPS for the example and browser checks.
The browser runner connects to an existing Chrome through CDP (default
`http://localhost:9333/json/version`, overridden by `CDP_URL`), creates one tab in
its current window and closes it afterwards. It tests every render mode, optional
controls, two viewers, same-device borrowed buffers, reload, teardown, device
loss, initialization abort, and the worker import. Node checks cover physical
Fourier conventions, field ranges, sparse radial selection, limits and ownership.
