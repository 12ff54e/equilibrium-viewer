import {ORBIT_FIELD_COLORS} from './model.js';

const ORBIT_CAMERA_SHADER = `
struct Camera { rotation: vec4f, viewport: vec4f,
                inner_color: vec4f, outer_color: vec4f, section_color: vec4f, coil_color: vec4f,
                eye: vec4f, right: vec4f, up: vec4f, forward: vec4f }
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> radius_bits: array<u32>;
fn radius() -> f32 { return max(1.0, max(bitcast<f32>(radius_bits[0]), bitcast<f32>(radius_bits[1]))); }
fn rotate(point: vec3f) -> vec3f {
  if (camera.eye.w > 0.5) { return vec3f(dot(point,camera.right.xyz),dot(point,camera.up.xyz),dot(point,camera.forward.xyz)); }
  let rotation = camera.rotation;
  let x = rotation.x * point.x - rotation.y * point.y;
  let y = rotation.y * point.x + rotation.x * point.y;
  let depth = rotation.z * y - rotation.w * point.z;
  let vertical = rotation.w * y + rotation.z * point.z;
  return vec3f(x, vertical, depth);
}
fn view_position(point: vec3f) -> vec3f {
  if (camera.eye.w > 0.5) { return rotate(point - camera.eye.xyz); }
  return rotate(point);
}
fn project(point: vec3f) -> vec4f {
  let radius = radius();
  if (camera.eye.w > 0.5) {
    let view = view_position(point);
    let near = max(1e-5, 1e-4 * bitcast<f32>(radius_bits[0]));
    let far = 9.0 * radius;
    let xy = view.xy * min(camera.viewport.x,camera.viewport.y) * (1.7320508 * camera.viewport.z) / camera.viewport.xy;
    return vec4f(xy, far / (far - near) * (view.z - near), view.z);
  }
  let view = rotate(point);
  let depth = view.z;
  let distance = 4.5 * radius + depth;
  let scale = min(camera.viewport.x, camera.viewport.y) * 0.86 * camera.viewport.z / radius;
  let xy = view.xy * scale * (4.5 * radius) / camera.viewport.xy;
  let near = 0.1 * radius;
  let far = 9.0 * radius;
  return vec4f(xy, far / (far - near) * (distance - near), distance);
}
`;

const ORBIT_LINE_SHADER = `
struct Vertex { @builtin(position) position: vec4f, @location(0) color: vec4f }
fn line_vertex(first: vec3f, second: vec3f, vertex: u32, width: f32, color: vec4f) -> Vertex {
  var a = project(first);
  var b = project(second);
  if (camera.eye.w > 0.5) {
    // Clip the centerline before screen-space extrusion or division by w.
    if (a.z < 0.0 && b.z < 0.0) { return Vertex(vec4f(0.0,0.0,2.0,1.0),vec4f(0.0)); }
    if (a.z < 0.0) { a = mix(a,b,-a.z / (b.z - a.z)); }
    else if (b.z < 0.0) { b = mix(b,a,-b.z / (a.z - b.z)); }
  }
  let direction = (b.xy / b.w - a.xy / a.w) * camera.viewport.xy;
  let normal = vec2f(-direction.y, direction.x) / max(length(direction), 1e-6);
  let corner = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u)[vertex];
  var position = select(a, b, corner >= 2u);
  position = vec4f(position.xy + normal * select(-1.0, 1.0, (corner & 1u) != 0u) *
                   width / camera.viewport.xy * position.w, position.zw);
  return Vertex(position, color);
}
@fragment fn fragment_main(vertex: Vertex) -> @location(0) vec4f { return vertex.color; }
`;

const ORBIT_RENDER_SHADER = ORBIT_CAMERA_SHADER + ORBIT_LINE_SHADER + `
@group(1) @binding(0) var<storage, read> points: array<vec4f>;
@group(1) @binding(1) var<storage, read> indices: array<u32>;
@vertex fn vertex_main(@builtin(vertex_index) vertex: u32,
                       @builtin(instance_index) segment: u32) -> Vertex {
  let first = points[indices[2u * segment]];
  let second = points[indices[2u * segment + 1u]];
  let radial = first.w;
  let width = select(select(0.6 + 0.75 * radial, 2.5, radial < 0.0),
                     1.8, radial < -1.5) * camera.viewport.w;
  let color = mix(camera.inner_color.rgb, camera.outer_color.rgb, radial);
  let alpha = select(0.12 + 0.35 * radial, 0.78, radial >= 1.0);
  let line_color = select(vec4f(color, alpha), vec4f(camera.section_color.rgb, 1.0), radial < 0.0);
  let coil_alpha = select(0.9, 1.0, camera.forward.w > 0.5);
  return line_vertex(first.xyz, second.xyz, vertex, width,
    select(line_color, vec4f(camera.coil_color.rgb, coil_alpha), radial < -1.5));
}
`;

// Same active real Fourier families used by the 2D view and solver output.
// Geometry and its bounding radius are produced once per changed input, with
// no GPU-to-CPU transfer. The render pass reads both buffers directly.
const ORBIT_FOURIER_SHADER = `
struct FourierPoint { r: f32, z: f32, rt: f32, zt: f32, rp: f32, zp: f32 }
fn fourier_point(surface: u32, theta: f32, phi: f32) -> FourierPoint {
    let modes = mesh.mpol * (mesh.ntor + 1u);
    let base = surface * (mesh.components * modes + 1u);
    var r = 0.0;
    var z = 0.0;
    var rt = 0.0; var zt = 0.0;
    var rp = 0.0; var zp = 0.0;
    for (var m = 0u; m < mesh.mpol; m++) {
      let cm = cos(f32(m) * theta);
      let sm = sin(f32(m) * theta);
      for (var n = 0u; n <= mesh.ntor; n++) {
        let mode = m * (mesh.ntor + 1u) + n;
        let cn = cos(f32(n * mesh.nfp) * phi);
        let sn = sin(f32(n * mesh.nfp) * phi);
        r += coefficients[base + mode] * cm * cn + coefficients[base + 3u * modes + mode] * sm * sn;
        z += coefficients[base + modes + mode] * sm * cn + coefficients[base + 4u * modes + mode] * cm * sn;
        rt += f32(m) * (-coefficients[base + mode] * sm * cn + coefficients[base + 3u * modes + mode] * cm * sn);
        zt += f32(m) * (coefficients[base + modes + mode] * cm * cn - coefficients[base + 4u * modes + mode] * sm * sn);
        rp += f32(n * mesh.nfp) * (-coefficients[base + mode] * cm * sn + coefficients[base + 3u * modes + mode] * sm * cn);
        zp += f32(n * mesh.nfp) * (-coefficients[base + modes + mode] * sm * sn + coefficients[base + 4u * modes + mode] * cm * cn);
        if (mesh.components == 12u) {
          r += coefficients[base + 6u * modes + mode] * sm * cn + coefficients[base + 9u * modes + mode] * cm * sn;
          z += coefficients[base + 7u * modes + mode] * cm * cn + coefficients[base + 10u * modes + mode] * sm * sn;
          rt += f32(m) * (coefficients[base + 6u * modes + mode] * cm * cn - coefficients[base + 9u * modes + mode] * sm * sn);
          zt += f32(m) * (-coefficients[base + 7u * modes + mode] * sm * cn + coefficients[base + 10u * modes + mode] * cm * sn);
          rp += f32(n * mesh.nfp) * (-coefficients[base + 6u * modes + mode] * sm * sn + coefficients[base + 9u * modes + mode] * cm * cn);
          zp += f32(n * mesh.nfp) * (-coefficients[base + 7u * modes + mode] * cm * sn + coefficients[base + 10u * modes + mode] * sm * cn);
        }
      }
    }
    return FourierPoint(r,z,rt,zt,rp,zp);
}
`;

const ORBIT_SURFACE_SHADER = ORBIT_FOURIER_SHADER + `
struct Mesh { mpol: u32, ntor: u32, nfp: u32, ns: u32,
              theta_segments: u32, phi_segments: u32, vertices: u32, components: u32 }
@group(0) @binding(0) var<uniform> mesh: Mesh;
@group(0) @binding(1) var<storage, read> coefficients: array<f32>;
@group(0) @binding(2) var<storage, read_write> points: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> radius_bits: atomic<u32>;
@group(0) @binding(4) var<storage, read_write> normals: array<vec4f>;
var<workgroup> radii: array<u32, 64>;

@compute @workgroup_size(64)
fn build_surfaces(@builtin(global_invocation_id) id: vec3u,
                  @builtin(local_invocation_index) lane: u32) {
  var radius = 0.0;
  if (id.x < mesh.vertices) {
    let row = mesh.theta_segments + 1u;
    let theta = 6.283185307179586 * f32(id.x % row) / f32(mesh.theta_segments);
    let phi = 6.283185307179586 * f32(id.x / row) / f32(mesh.phi_segments);
    let modes = mesh.mpol * (mesh.ntor + 1u);
    let base = id.y * (mesh.components * modes + 1u);
    let f = fourier_point(id.y,theta,phi);
    let r=f.r; let z=f.z; let rt=f.rt; let zt=f.zt; let rp=f.rp; let zp=f.zp;
    let position = vec3f(r * cos(phi), r * sin(phi), z);
    points[id.y * mesh.vertices + id.x] = vec4f(position, coefficients[base + mesh.components * modes]);
    let theta_tangent = vec3f(rt * cos(phi), rt * sin(phi), zt);
    let phi_tangent = vec3f(rp * cos(phi) - r * sin(phi), rp * sin(phi) + r * cos(phi), zp);
    let normal = cross(phi_tangent, theta_tangent);
    // The magnetic axis is a line and has no surface normal; it is excluded from solid meshes.
    normals[id.y * mesh.vertices + id.x] = vec4f(normal / max(length(normal), 1e-20), 0.0);
    radius = length(position);
  }
  radii[lane] = bitcast<u32>(radius);
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { radii[lane] = max(radii[lane], radii[lane + stride]); }
    workgroupBarrier();
  }
  if (lane == 0u) { atomicMax(&radius_bits, radii[0]); }
}
`;

const ORBIT_MESH_PARAMETERS = `
struct Mesh { mpol: u32, ntor: u32, nfp: u32, ns: u32,
              theta_segments: u32, phi_segments: u32, vertices: u32, components: u32,
              field_ntheta: u32, field_nzeta: u32, field_accuracy: u32, padding: u32 }
`;

const ORBIT_FIELD_COLOR_SHADER = `
fn field_color(value: f32, range: vec2f, reverse: bool) -> vec3f {
  var fraction = 0.5;
  if (range.y > range.x) { fraction = clamp((value - range.x) / (range.y - range.x), 0.0, 1.0); }
  if (reverse) { fraction = 1.0 - fraction; }
  let colors = array<vec3f, ${ORBIT_FIELD_COLORS.length}>(${ORBIT_FIELD_COLORS.map(rgb => `vec3f(${rgb.join(', ')})`).join(', ')});
  let position = fraction * f32(${ORBIT_FIELD_COLORS.length - 1});
  let index = min(u32(position), ${ORBIT_FIELD_COLORS.length - 2}u);
  return mix(colors[index], colors[index + 1u], position - f32(index));
}
`;

// Magnetic figures interpolate physical scalars before applying one map.
const ORBIT_FIELD_SHADER = ORBIT_FIELD_COLOR_SHADER + `
fn field_sample(surface: u32, theta: u32, phi: u32) -> vec2f {
  let point = theta % mesh.field_ntheta + (phi % mesh.field_nzeta) * mesh.field_ntheta;
  return field_values[surface * mesh.field_ntheta * mesh.field_nzeta + point];
}
fn sample_field(surface: u32, angles: vec2f) -> vec2f {
  let grid = fract(angles / 6.283185307179586 * vec2f(1.0, f32(mesh.nfp))) *
             vec2f(f32(mesh.field_ntheta), f32(mesh.field_nzeta));
  let lower = vec2u(floor(grid));
  let weight = fract(grid);
  let a = mix(field_sample(surface, lower.x, lower.y),
              field_sample(surface, lower.x + 1u, lower.y), weight.x);
  let b = mix(field_sample(surface, lower.x, lower.y + 1u),
              field_sample(surface, lower.x + 1u, lower.y + 1u), weight.x);
  return mix(a, b, weight.y);
}
fn field_slope(a: vec2f, b: vec2f) -> vec2f {
  // Uniform-grid monotone Hermite slopes. Avoid products and sums of secants,
  // which can overflow even when every field sample is finite.
  let low = min(abs(a), abs(b));
  let high = max(abs(a), abs(b));
  let divisor = select(high, vec2f(1.0), high == vec2f(0.0));
  let slope = sign(a) * (low / (0.5 + 0.5 * low / divisor));
  return select(vec2f(0.0), slope, sign(a) == sign(b));
}
fn field_cubic(before: vec2f, a: vec2f, b: vec2f, after: vec2f, t: f32) -> vec2f {
  let delta = b - a;
  let left = field_slope(a - before, delta);
  let right = field_slope(delta, after - b);
  let value = mix(a, b, t) + t * (1.0 - t) * mix(left - delta, delta - right, t);
  // The cubic is monotone; also bound floating-point roundoff at plateaus.
  return clamp(value, min(a, b), max(a, b));
}
fn field_theta(surface: u32, lower: vec2u, weight: f32) -> vec2f {
  return field_cubic(field_sample(surface, lower.x + mesh.field_ntheta - 1u, lower.y),
    field_sample(surface, lower.x, lower.y), field_sample(surface, lower.x + 1u, lower.y),
    field_sample(surface, lower.x + 2u, lower.y), weight);
}
fn display_field(surface: u32, angles: vec2f, fine: bool) -> vec2f {
  if (!fine) { return sample_field(surface, angles); }
  let grid = fract(angles / 6.283185307179586 * vec2f(1.0, f32(mesh.nfp))) *
             vec2f(f32(mesh.field_ntheta), f32(mesh.field_nzeta));
  let lower = vec2u(floor(grid));
  let weight = fract(grid);
  if (mesh.field_nzeta == 1u) { return field_theta(surface, lower, weight.x); }
  return field_cubic(field_theta(surface, vec2u(lower.x, lower.y + mesh.field_nzeta - 1u), weight.x),
    field_theta(surface, lower, weight.x), field_theta(surface, lower + vec2u(0u, 1u), weight.x),
    field_theta(surface, lower + vec2u(0u, 2u), weight.x), weight.y);
}
fn field_scalar(values: vec2f, quantity: f32) -> f32 {
  if (quantity > 1.5) {
    // The log option is available only on rows with positive field strength.
    if (values.x > 0.0) {
      // Bounded components can still give a larger ratio between samples.
      // Saturate f32 overflow before evaluating screen-space derivatives.
      let largest = 3.402823466e38;
      if (values.x < 1.0 && values.y >= values.x * largest) { return largest; }
      return values.y / values.x;
    }
    return 0.0;
  }
  return select(values.x, values.y, quantity > 0.5);
}
fn field_contours(color: vec3f, value: f32, range: vec2f, gradient: f32, pixel_ratio: f32, enabled: bool) -> vec3f {
  if (!enabled || range.y <= range.x || gradient <= 0.0) { return color; }
  // Nine interior levels use physical values, independent of palette direction.
  let step = (range.y - range.x) / 10.0;
  let level = (value - range.x) / step;
  let nearest = round(level);
  if (nearest < 1.0 || nearest > 9.0) { return color; }
  let footprint = gradient / step;
  let distance = abs(level - nearest) / max(footprint, 1e-6);
  let half_width = 0.55 * pixel_ratio;
  let coverage = 1.0 - smoothstep(max(0.0, half_width - 0.5), half_width + 0.5, distance);
  // Fade unresolved levels instead of tinting the entire distant surface.
  let resolved = 1.0 - smoothstep(0.25, 0.5, footprint * pixel_ratio);
  let ink = select(vec3f(0.98), vec3f(0.05), dot(color, vec3f(0.2126, 0.7152, 0.0722)) > 0.5);
  return mix(color, ink, 0.9 * coverage * resolved);
}
`;

const ORBIT_FIELD_SECTION_BODY = ORBIT_MESH_PARAMETERS + `
struct Section { field: vec4f, segments: u32, reverse_color: u32, contours: u32, accuracy: u32 }
@group(1) @binding(0) var<uniform> section: Section;
@group(1) @binding(1) var<uniform> mesh: Mesh;
@group(1) @binding(2) var<storage, read> points: array<vec2f>;
@group(1) @binding(3) var<storage, read> strips: array<vec2u>;
@group(1) @binding(4) var<storage, read> field_values: array<vec2f>;
struct Vertex {
  @builtin(position) position: vec4f,
  @location(0) coordinate: vec2f,
  @location(1) @interpolate(flat) surfaces: vec2u
}
@vertex fn vertex_main(@builtin(vertex_index) vertex: u32,
                       @builtin(instance_index) strip: u32) -> Vertex {
  let corner = array<u32, 6>(0u, 2u, 1u, 1u, 2u, 3u)[vertex % 6u];
  let theta = vertex / 6u + (corner & 1u);
  let side = corner / 2u;
  let surfaces = strips[strip];
  let point = points[surfaces[side] * (section.segments + 1u) + theta];
  return Vertex(project_section(point, section.field.x),
    vec2f(6.283185307179586 * f32(theta) / f32(section.segments), f32(side)), surfaces);
}
` + ORBIT_FIELD_SHADER + `
@fragment fn fragment_main(vertex: Vertex) -> @location(0) vec4f {
  let angles = vec2f(vertex.coordinate.x, section.field.x);
  let values = mix(display_field(vertex.surfaces.x, angles, section.accuracy == 3u),
                   display_field(vertex.surfaces.y, angles, section.accuracy == 3u), vertex.coordinate.y);
  let scalar = field_scalar(values, section.field.y);
  let gradient = length(vec2f(dpdx(scalar), dpdy(scalar)));
  let color = field_color(scalar, section.field.zw, section.reverse_color != 0u);
  return vec4f(field_contours(color, scalar, section.field.zw, gradient, section_pixel_ratio(), section.contours != 0u), 1.0);
}
`;

const ORBIT_FIELD_SECTION_SHADER = ORBIT_CAMERA_SHADER + `
fn section_pixel_ratio() -> f32 { return camera.viewport.w; }
fn project_section(point: vec2f, phi: f32) -> vec4f {
  return project(vec3f(point.x * cos(phi), point.x * sin(phi), point.y));
}
` + ORBIT_FIELD_SECTION_BODY;

const CUT_PROJECTION_SHADER = `
struct Cut { viewport: vec4f, inner_color: vec4f, outer_color: vec4f, pixel_ratio: f32 }
@group(0) @binding(0) var<uniform> cut: Cut;
@group(0) @binding(1) var<storage, read> bounds: vec4f;
fn section_pixel_ratio() -> f32 { return cut.pixel_ratio; }
fn project_section(point: vec2f, phi: f32) -> vec4f {
  // Match viewBox="0 0 700 520", pad=55 and xMidYMid meet, including letterboxing.
  let span = max(bounds.zw - bounds.xy, vec2f(0.1));
  let scale = min(590.0 / span.x, 410.0 / span.y);
  let fit = min(cut.viewport.x / 700.0, cut.viewport.y / 520.0) * scale;
  return vec4f((point - (bounds.xy + bounds.zw) * 0.5) * 2.0 * fit / cut.viewport.xy, 0.0, 1.0);
}
`;
const CUT_FIELD_SHADER = CUT_PROJECTION_SHADER + ORBIT_FIELD_SECTION_BODY;

const ORBIT_SECTION_LINE_SHADER = ORBIT_CAMERA_SHADER + ORBIT_LINE_SHADER + `
struct Section { field: vec4f, segments: u32, reverse_color: u32, contours: u32, accuracy: u32 }
@group(1) @binding(0) var<uniform> section: Section;
@group(1) @binding(1) var<storage, read> points: array<vec2f>;
@group(1) @binding(2) var<storage, read> sources: array<vec2u>;
@vertex fn vertex_main(@builtin(vertex_index) vertex: u32,
                       @builtin(instance_index) segment: u32) -> Vertex {
  let source = sources[segment / section.segments];
  let first = source.x * (section.segments + 1u) + segment % section.segments;
  let a = points[first]; let b = points[first + 1u];
  let direction = vec2f(cos(section.field.x), sin(section.field.x));
  let outer = (source.y & 1u) != 0u;
  let inner_color = select(camera.inner_color.rgb, vec3f(1.0), (source.y & 2u) != 0u);
  let color = select(vec4f(inner_color, 0.65), vec4f(camera.section_color.rgb, 1.0), outer);
  return line_vertex(vec3f(a.x * direction, a.y), vec3f(b.x * direction, b.y), vertex,
    select(1.15, 2.5, outer) * camera.viewport.w, color);
}
`;

const CUT_LINE_SHADER = CUT_PROJECTION_SHADER + `
struct Section { field: vec4f, segments: u32, reverse_color: u32, contours: u32, accuracy: u32 }
@group(1) @binding(0) var<uniform> section: Section;
@group(1) @binding(1) var<storage, read> points: array<vec2f>;
@group(1) @binding(2) var<storage, read> sources: array<u32>;
struct Vertex { @builtin(position) position: vec4f, @location(0) color: vec4f }
@vertex fn vertex_main(@builtin(vertex_index) vertex: u32,
                       @builtin(instance_index) ring: u32) -> Vertex {
  let row = section.segments + 1u;
  let segment = vertex / 6u;
  let a = project_section(points[sources[ring] * row + segment], section.field.x);
  let b = project_section(points[sources[ring] * row + segment + 1u], section.field.x);
  let direction = (b.xy - a.xy) * cut.viewport.xy;
  let normal = vec2f(-direction.y, direction.x) / max(length(direction), 1e-6);
  let corner = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u)[vertex % 6u];
  let outer = ring + 1u == u32(cut.viewport.w);
  let width = select(1.15, 2.5, outer) * min(cut.viewport.x / 700.0, cut.viewport.y / 520.0);
  let point = select(a, b, corner >= 2u);
  let offset = normal * select(-1.0, 1.0, (corner & 1u) != 0u) * width / cut.viewport.xy;
  let alpha = select(0.65 + 0.35 * f32(ring + 1u) / cut.viewport.w, 0.55, cut.viewport.z > 0.5);
  let color = select(vec4f(cut.inner_color.rgb, alpha), vec4f(cut.outer_color.rgb, 1.0), outer);
  return Vertex(vec4f(point.xy + offset, point.zw), color);
}
@fragment fn fragment_main(vertex: Vertex) -> @location(0) vec4f { return vertex.color; }
`;

// Shared by the live worker and portable cuts. All published rows stay on the
// GPU; a second pass fits the view without copying geometry back to JavaScript.
const ORBIT_SECTION_GEOMETRY_SHADER = ORBIT_FOURIER_SHADER + `
struct Mesh { mpol:u32, ntor:u32, nfp:u32, ns:u32,
              theta_segments:u32, outer_source:u32, padding:u32, components:u32 }
@group(0) @binding(0) var<uniform> mesh:Mesh;
@group(0) @binding(1) var<storage,read> coefficients:array<f32>;
@group(0) @binding(2) var<storage,read_write> points:array<vec2f>;
@group(0) @binding(3) var<uniform> angle:vec4f;
@group(0) @binding(4) var<storage,read_write> outline:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> bounds:vec4f;
@compute @workgroup_size(64)
fn section(@builtin(global_invocation_id) id:vec3u) {
  let row=mesh.theta_segments+1u;
  if (id.x>=mesh.ns*row) { return; }
  let surface=id.x/row;
  let f=fourier_point(surface,6.283185307179586*f32(id.x%row)/f32(mesh.theta_segments),angle.x);
  points[id.x]=vec2f(f.r,f.z);
  if (surface==mesh.outer_source) { outline[id.x%row]=vec4f(f.r*cos(angle.x),f.r*sin(angle.x),f.z,-1.0); }
}
var<workgroup> minima:array<vec2f,64>;
var<workgroup> maxima:array<vec2f,64>;
@compute @workgroup_size(64)
fn fit_bounds(@builtin(local_invocation_index) lane:u32) {
  var lower=vec2f(3.402823e38); var upper=-lower;
  for (var i=lane; i<mesh.ns*(mesh.theta_segments+1u); i+=64u) {
    lower=min(lower,points[i]); upper=max(upper,points[i]);
  }
  minima[lane]=lower; maxima[lane]=upper;
  workgroupBarrier();
  for (var stride=32u; stride>0u; stride>>=1u) {
    if (lane<stride) { minima[lane]=min(minima[lane],minima[lane+stride]); maxima[lane]=max(maxima[lane],maxima[lane+stride]); }
    workgroupBarrier();
  }
  if (lane==0u) { bounds=vec4f(minima[0],maxima[0]); }
}
`;

const ORBIT_MESH_SHADER = ORBIT_CAMERA_SHADER + ORBIT_MESH_PARAMETERS + `
struct Material { color: vec3f, inner: f32, angles: vec4f, field: vec4f }
@group(1) @binding(0) var<storage, read> points: array<vec4f>;
@group(1) @binding(1) var<storage, read> normals: array<vec4f>;
@group(1) @binding(2) var<uniform> mesh: Mesh;
@group(1) @binding(3) var<storage, read> materials: array<Material>;
@group(1) @binding(4) var<storage, read> field_values: array<vec2f>;
@group(2) @binding(0) var opaque_depth: texture_depth_multisampled_2d;
@group(2) @binding(1) var previous_depth: texture_depth_multisampled_2d;
@group(2) @binding(2) var front_layers: texture_multisampled_2d<f32>;
struct Vertex {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(perspective, sample) point: vec3f,
  @location(1) @interpolate(perspective, sample) normal: vec3f,
  @location(2) @interpolate(perspective, sample) angles: vec2f,
  @location(3) @interpolate(flat) surface: u32
}
@vertex fn vertex_main(@builtin(vertex_index) vertex: u32,
                       @builtin(instance_index) surface: u32) -> Vertex {
  let point = points[surface * mesh.vertices + vertex].xyz;
  let normal = normals[surface * mesh.vertices + vertex].xyz;
  let row = mesh.theta_segments + 1u;
  let angles = 6.283185307179586 * vec2f(f32(vertex % row) / f32(mesh.theta_segments),
                                        f32(vertex / row) / f32(mesh.phi_segments));
  return Vertex(project(point), view_position(point), rotate(normal), angles, surface);
}
// Match the clipping plane on the existing triangles, including their diagonals.
// No assumption about the spacing of the visible radial samples is needed.
fn cut_point(source: u32, column: u32, q: f32) -> vec3f {
  let row = mesh.theta_segments + 1u;
  let p = min(u32(q), mesh.phi_segments - 1u);
  let a = source * mesh.vertices + row * p + column / 2u;
  return mix(points[a + column % 2u].xyz, points[a + row].xyz, q - f32(p));
}
struct EndVertex {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(perspective, sample) fraction: f32,
  @location(1) @interpolate(flat) surface: u32,
  @location(2) @interpolate(flat) facing: f32,
  @location(3) @interpolate(perspective, sample) poloidal: f32
}
@vertex fn end_vertex(@builtin(vertex_index) vertex: u32,
                      @builtin(instance_index) surface: u32) -> EndVertex {
  let material = materials[surface];
  let phi = material.angles.x;
  let q = fract(phi / 6.283185307179586) * f32(mesh.phi_segments);
  let column = vertex / 2u;
  let outer_edge = (vertex & 1u) == 1u;
  var point: vec3f;
  if (outer_edge) {
    point = cut_point(surface, column, q);
  } else if (material.inner >= 0.0) {
    point = cut_point(u32(material.inner), column, q);
  } else {
    // The core closes to an interior point on this section, not a fitted magnetic axis.
    point = 0.5 * (cut_point(surface, 0u, q) + cut_point(surface, mesh.theta_segments, q));
  }
  let normal = rotate(vec3f(sin(phi), -cos(phi), 0.0));
  // Match the side's poloidal coordinate even when a cut crosses a triangle
  // diagonal. Weight it by radius on a disk so every spoke meets at the center.
  let theta = (f32(column / 2u) + f32(column % 2u) * (1.0 - fract(q))) / f32(mesh.theta_segments);
  let fraction = select(0.0, 1.0, outer_edge);
  let weighted = theta * select(fraction, 1.0, material.inner >= 0.0);
  return EndVertex(project(point), fraction, surface, abs(normal.z), weighted);
}
@fragment fn end_fragment(v: EndVertex) -> @location(0) vec4f {
  let material = materials[v.surface];
  let t = clamp(v.fraction, 0.0, 1.0);
  let rate = max(length(vec2f(dpdx(t), dpdy(t))) * camera.viewport.w, 0.00001);
  let lip = 1.0 - smoothstep(0.1, 1.4, (1.0 - t) / rate);
  let joint = select(0.0, 1.0 - smoothstep(0.0, 1.5, t / rate), material.inner >= 0.0);
  let face = material.color * (0.72 + 0.15 * v.facing + 0.13 * t - 0.23 * joint) + 0.045;
  let rim = mix(material.color, vec3f(1.0), 0.72);
  let annulus = material.inner >= 0.0;
  let theta = v.poloidal / select(max(v.fraction, 0.00001), 1.0, annulus);
  let rings = select(3.0, 2.0, annulus);
  let lines = grid_lines(vec2f(theta * POLOIDAL_LINES, t * rings));
  let spokes = lines.x * select(smoothstep(0.5, 2.0, t / rate), 1.0, annulus);
  let circles = select(0.0, lines.y, min(t, 1.0 - t) * rings > 0.5);
  let gain = grid_gain(material, max(spokes, circles));
  return vec4f(mix(face * gain, rim, 0.88 * lip), 1.0);
}
const POLOIDAL_LINES = 14.0;
// Use the same pixel width on the cut and curved surfaces. Suppress lines
// where the projected grid collapses, particularly near the disk center.
fn grid_lines(uv: vec2f) -> vec2f {
  let dx = dpdx(uv); let dy = dpdy(uv);
  let scale = max(sqrt(dx * dx + dy * dy), vec2f(0.00001));
  let d = abs(fract(uv + 0.5) - 0.5) / scale;
  let half_width = vec2f(0.48 * camera.viewport.w);
  let lines = (vec2f(1.0) - smoothstep(half_width - 0.5, half_width + 0.5, d)) *
              (vec2f(1.0) - smoothstep(vec2f(0.18), vec2f(0.50), scale));
  return lines;
}
fn grid_gain(material: Material, coverage: f32) -> f32 {
  return select(1.0, 1.0 - 0.35 * coverage, (u32(material.field.w) & 8u) != 0u);
}
fn mesh_gain(vertex: Vertex) -> f32 {
  let lines = grid_lines(vertex.angles * vec2f(POLOIDAL_LINES, 72.0) / 6.283185307179586);
  return grid_gain(materials[vertex.surface], max(lines.x, lines.y));
}
fn opacity(vertex: Vertex) -> f32 {
  let angles = materials[vertex.surface].angles;
  if (angles.y <= angles.x) { return 0.0; }
  var phi = vertex.angles.y;
  // Evaluate each patch on the turn beginning at its start angle, so its
  // clipping and fade remain continuous across the mesh's 0/2pi seam.
  let turn = 6.283185307179586;
  phi += ceil(max(angles.x - phi, 0.0) / turn) * turn;
  if (phi < angles.x || phi > angles.y) { return 0.0; }
  if (angles.w > 0.5 && angles.z < angles.y) { return 1.0 - smoothstep(angles.z, angles.y, phi); }
  return 1.0;
}
fn polished_color(vertex: Vertex) -> vec3f {
  let eye = select(vec3f(0.0, 0.0, -4.5 * radius()), vec3f(0.0), camera.eye.w > 0.5);
  let view = normalize(eye - vertex.point);
  var normal = normalize(vertex.normal);
  // Two-sided lighting keeps the exposed inside of a cut surface legible.
  if (dot(normal, view) < 0.0) { normal = -normal; }
  let key = normalize(vec3f(-0.5, 0.85, -1.0));
  let fill = normalize(vec3f(0.8, -0.25, -0.6));
  let half_key = normalize(key + view);
  let half_fill = normalize(fill + view);
  let base = pow(materials[vertex.surface].color.rgb, vec3f(2.2));
  // Subtle periodic brushing plus broad and sharp specular reflections. These
  // describe a display material, independent of the equilibrium's physical fields.
  let grain = 0.985 + 0.015 * cos(128.0 * vertex.angles.x + 8.0 * sin(vertex.angles.y));
  let diffuse = 0.25 + 0.60 * max(dot(normal, key), 0.0) + 0.22 * max(dot(normal, fill), 0.0);
  let broad = 0.24 * pow(max(dot(normal, half_key), 0.0), 14.0);
  let shine = 0.85 * pow(max(dot(normal, half_key), 0.0), 100.0) +
              0.22 * pow(max(dot(normal, half_fill), 0.0), 48.0);
  let rim = 0.12 * pow(1.0 - max(dot(normal, view), 0.0), 3.0);
  let color = base * diffuse * grain + mix(base, vec3f(1.0), 0.65) * broad + vec3f(shine + rim);
  return pow(clamp(color, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}
` + ORBIT_FIELD_SHADER + `
@fragment fn fragment_opaque(vertex: Vertex) -> @location(0) vec4f {
  let field = materials[vertex.surface].field;
  let gain = mesh_gain(vertex);
  // field.w holds reverse, contours, Fine sampling and mesh in bits 0 through 3.
  let flags = u32(field.w);
  var scalar = 0.0;
  if (field.x >= 0.0) { scalar = field_scalar(display_field(vertex.surface, vertex.angles, (flags & 4u) != 0u), field.x); }
  // Take derivatives after reconvergence and before any per-fragment discard.
  let gradient = length(vec2f(dpdx(scalar), dpdy(scalar)));
  if (opacity(vertex) < 1.0) { discard; }
  // Quantitative colors are unlit: reflections must not invent field extrema.
  if (field.x >= 0.0) {
    let color = field_color(scalar, field.yz, (flags & 1u) != 0u);
    return vec4f(field_contours(color, scalar, field.yz, gradient, camera.viewport.w, (flags & 2u) != 0u), 1.0);
  }
  return vec4f(polished_color(vertex) * gain, 1.0);
}
fn behind_front_layers(vertex: Vertex, sample: u32) -> bool {
  let pixel = vec2i(vertex.position.xy);
  let depth = vertex.position.z;
  return depth > textureLoad(previous_depth, pixel, sample) &&
         depth < textureLoad(opaque_depth, pixel, sample) &&
         textureLoad(front_layers, pixel, sample).a < 1.0;
}
struct Peel { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 }
@fragment fn fragment_peel(vertex: Vertex, @builtin(sample_index) sample: u32) -> Peel {
  let gain = mesh_gain(vertex);
  let alpha = opacity(vertex);
  if (alpha <= 0.0 || alpha >= 1.0 || !behind_front_layers(vertex, sample)) { discard; }
  // Store exactly the value compared on the next pass. Fixed-function depth
  // interpolation can round differently and otherwise peel a face twice.
  return Peel(vec4f(polished_color(vertex) * gain * alpha, alpha), vertex.position.z);
}
struct Transparent { @location(0) accumulation: vec4f, @location(1) revealage: vec4f }
@fragment fn fragment_tail(vertex: Vertex, @builtin(sample_index) sample: u32) -> Transparent {
  let gain = mesh_gain(vertex);
  let alpha = opacity(vertex);
  if (alpha <= 0.0 || alpha >= 1.0 || !behind_front_layers(vertex, sample)) { discard; }
  // Retain any deeper folds after the exact front layers. Their approximation
  // is attenuated by the front transmittance, including at the opaque/fade join.
  let weight = clamp(pow(alpha + 0.01, 3.0) * 8.0 + 0.01, 0.01, 8.0);
  return Transparent(vec4f(polished_color(vertex) * gain * alpha, alpha) * weight, vec4f(0.0, 0.0, 0.0, alpha));
}
`;

const ORBIT_FULLSCREEN_SHADER = `
@vertex fn vertex_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
  return vec4f(array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0))[vertex], 0.0, 1.0);
}
`;

const ORBIT_PEEL_COMPOSITE_SHADER = ORBIT_FULLSCREEN_SHADER + `
@group(0) @binding(0) var layer: texture_multisampled_2d<f32>;
@fragment fn fragment_main(@builtin(position) pixel: vec4f, @builtin(sample_index) sample: u32) -> @location(0) vec4f {
  return textureLoad(layer, vec2i(pixel.xy), sample);
}
`;

const ORBIT_COMPOSITE_SHADER = ORBIT_FULLSCREEN_SHADER + `
@group(0) @binding(0) var opaque: texture_multisampled_2d<f32>;
@group(0) @binding(1) var front_layers: texture_multisampled_2d<f32>;
@group(0) @binding(2) var accumulation: texture_multisampled_2d<f32>;
@group(0) @binding(3) var revealage: texture_multisampled_2d<f32>;
@fragment fn fragment_main(@builtin(position) pixel: vec4f, @builtin(sample_index) sample: u32) -> @location(0) vec4f {
  let uv = vec2i(pixel.xy);
  let background = textureLoad(opaque, uv, sample);
  let front = textureLoad(front_layers, uv, sample);
  let sum = textureLoad(accumulation, uv, sample);
  let reveal = clamp(textureLoad(revealage, uv, sample).r, 0.0, 1.0);
  let color = sum.rgb / max(sum.a, 1e-6);
  let tail = vec4f(color * (1.0 - reveal) + background.rgb * reveal, 1.0 - reveal + background.a * reveal);
  return front + tail * (1.0 - front.a);
}
`;

const ORBIT_PEEL_LAYERS = 8;

export {ORBIT_CAMERA_SHADER, ORBIT_LINE_SHADER, ORBIT_RENDER_SHADER, ORBIT_FOURIER_SHADER, ORBIT_SURFACE_SHADER, ORBIT_MESH_PARAMETERS, ORBIT_FIELD_COLOR_SHADER, ORBIT_FIELD_SHADER, ORBIT_FIELD_SECTION_BODY, ORBIT_FIELD_SECTION_SHADER, CUT_PROJECTION_SHADER, CUT_FIELD_SHADER, ORBIT_SECTION_LINE_SHADER, CUT_LINE_SHADER, ORBIT_SECTION_GEOMETRY_SHADER, ORBIT_MESH_SHADER, ORBIT_FULLSCREEN_SHADER, ORBIT_PEEL_COMPOSITE_SHADER, ORBIT_COMPOSITE_SHADER, ORBIT_PEEL_LAYERS};
