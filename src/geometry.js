// Physical real Fourier families. phi is the physical toroidal angle.
export function fourierPoint(surface, coefficients, theta, phi) {
  const {mpol, ntor, nfp, lasym} = surface, modes = mpol * (ntor + 1);
  let r = 0, z = 0;
  for (let m = 0; m < mpol; m++) {
    const cm = Math.cos(m * theta), sm = Math.sin(m * theta);
    for (let n = 0; n <= ntor; n++) {
      const mode = m * (ntor + 1) + n;
      const cn = Math.cos(n * nfp * phi), sn = Math.sin(n * nfp * phi);
      r += coefficients[mode] * cm * cn + coefficients[3 * modes + mode] * sm * sn;
      z += coefficients[modes + mode] * sm * cn + coefficients[4 * modes + mode] * cm * sn;
      if (lasym) {
        r += coefficients[6 * modes + mode] * sm * cn + coefficients[9 * modes + mode] * cm * sn;
        z += coefficients[7 * modes + mode] * cm * cn + coefficients[10 * modes + mode] * sm * sn;
      }
    }
  }
  return [r, z];
}

export function validateEquilibrium(data, device) {
  const {mpol, ntor, nfp, ns, surfaces, fieldGrid, gpu, resident} = data || {};
  if (![mpol, ntor, nfp, ns].every(Number.isSafeInteger) || mpol < 1 || ntor < 0 || nfp < 1 || ns < 2 ||
      mpol * (ntor + 1) > 4096 || !Array.isArray(surfaces) || !surfaces.length)
    throw Error('Invalid equilibrium dimensions');
  const components = data.lasym ? 12 : 6, width = components * mpol * (ntor + 1);
  const indices = new Set();
  const points = fieldGrid ? fieldGrid.ntheta * fieldGrid.nzeta : 0;
  if (fieldGrid && (![fieldGrid.ntheta, fieldGrid.nzeta].every(n => Number.isSafeInteger(n) && n > 0) || points > 1048576))
    throw Error('Invalid field grid');
  for (const surface of surfaces) {
    if (!Number.isSafeInteger(surface.index) || surface.index < 0 || surface.index >= ns || indices.has(surface.index))
      throw Error('Surface indices must be unique full-grid indices');
    indices.add(surface.index);
    if (!gpu && (surface.coefficients?.length !== width ||
        !Array.from(surface.coefficients).every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value)))))
      throw Error('Invalid physical Fourier coefficients');
    if (!gpu && fieldGrid && surface.index > 0) {
      for (const name of ['bmag', 'gradb']) {
        if (surface[name]?.length !== points || !Array.from(surface[name]).every(value =>
            Number.isFinite(value) && value >= 0 && Number.isFinite(Math.fround(value))))
          throw Error('Invalid field samples: ' + name);
      }
    }
  }
  if (gpu) {
    if (!device || gpu.device !== device) throw Error('Borrowed buffers require their owning device');
    if (surfaces.length !== ns || surfaces.some((surface, index) => surface.index !== index))
      throw Error('Borrowed buffers require the complete ordered radial grid');
    if (!fieldGrid || resident?.ranges?.length !== ns) throw Error('Borrowed fields require grid dimensions and per-surface ranges');
    if (gpu.coefficients?.size < ns * (width + 1) * 4 || gpu.values?.size < ns * points * 8 ||
        !gpu.coefficients || !gpu.values) throw Error('Borrowed buffers are too small');
    // Both buffers are bound as storage and copied when selecting radial rows.
    const usage = 128 | 4; // GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    if ((gpu.coefficients.usage & usage) !== usage || (gpu.values.usage & usage) !== usage)
      throw Error('Borrowed buffers require STORAGE and COPY_SRC usage');
    for (const surface of surfaces) if (surface.index > 0 || resident.axisEstimate) {
      for (const name of ['bmag', 'gradb']) {
        const range = resident.ranges[surface.index]?.[name];
        if (range?.length !== 2 || !range.every(Number.isFinite) || range[0] < 0 || range[1] < range[0])
          throw Error('Invalid borrowed field ranges');
      }
      const log = resident.ranges[surface.index].gradlnb;
      if (log != null && (log.length !== 2 || !log.every(Number.isFinite) || log[0] < 0 || log[1] < log[0]))
        throw Error('Invalid borrowed logarithmic field range');
    }
  } else if (resident) throw Error('Resident ranges require borrowed GPU buffers');
  return data;
}

export function coilGeometry(curves) {
  const positions = [], indices = [];
  let radius = 0;
  for (const curve of curves || []) {
    const first = positions.length / 4;
    for (const point of curve) {
      if (point.length !== 3 || !Array.from(point).every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value))))
        throw Error('Coil points must be finite XYZ coordinates');
      positions.push(...point, -2);
      radius = Math.max(radius, Math.hypot(...point));
    }
    for (let i = 1; i < curve.length; i++) indices.push(first + i - 1, first + i);
  }
  return {positions: new Float32Array(positions), indices: new Uint32Array(indices), radius};
}
