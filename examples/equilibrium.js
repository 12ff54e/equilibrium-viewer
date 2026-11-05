// Circular tori with a small asymmetric n=1 displacement and analytic samples.
export function equilibrium({asymmetric = true, periods = 3} = {}) {
  const ns = 7, mpol = 2, ntor = 1, modes = 4, components = asymmetric ? 12 : 6;
  const ntheta = 32, nzeta = 16;
  return {ns, mpol, ntor, nfp: periods, lasym: asymmetric, fieldGrid: {ntheta, nzeta},
    surfaces: Array.from({length: ns}, (_, index) => {
      const radius = .7 * Math.sqrt(index / (ns - 1));
      const coefficients = new Float64Array(components * modes);
      coefficients[0] = 3; coefficients[2] = radius; coefficients[modes + 2] = radius;
      if (asymmetric) { coefficients[9 * modes + 1] = .1; coefficients[7 * modes + 1] = .06; }
      const bmag = new Float32Array(ntheta * nzeta), gradb = new Float32Array(bmag.length);
      for (let z = 0; z < nzeta; z++) for (let t = 0; t < ntheta; t++) {
        const theta = 2*Math.PI*t/ntheta, phi = 2*Math.PI*z/nzeta;
        bmag[z*ntheta+t] = 2 + .3*radius*Math.cos(theta) + .1*Math.cos(phi);
        gradb[z*ntheta+t] = .4 + .1*radius*Math.sin(theta) + .03*Math.sin(phi);
      }
      return {index, coefficients, bmag, gradb};
    })};
}
