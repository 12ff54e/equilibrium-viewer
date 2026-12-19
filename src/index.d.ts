export type Canvas = HTMLCanvasElement | OffscreenCanvas;
export type Numbers = readonly number[] | Float32Array | Float64Array;
export type Quantity = 'bmag' | 'gradb' | 'gradlnb';
export type Range = readonly [number, number];
export type Palette = readonly [string, string, string, string];
export interface Viewport { width: number; height: number; dpr?: number }
export interface FourierGrid { mpol: number; ntor: number; nfp: number; lasym?: boolean }
export interface Surface { index: number; coefficients?: Numbers; bmag?: Numbers; gradb?: Numbers }
export interface Equilibrium extends FourierGrid {
  ns: number;
  surfaces: Surface[];
  fieldGrid?: {ntheta: number; nzeta: number};
  gpu?: {device: GPUDevice; coefficients: GPUBuffer; values: GPUBuffer};
  resident?: {axisEstimate?: boolean; ranges: ({bmag?: Range; gradb?: Range; gradlnb?: Range | null})[]};
}
export interface CameraSettings {
  mode: 'orbit' | 'axis'; angle: number; sectionOffset: number; yaw: number; pitch: number; zoom: number;
}
export interface SurfaceSettings {
  style: 'surfaces' | 'wireframe' | 'field' | 'volume' | 'contour';
  showMesh: boolean;
  /** Source surface to highlight, or -1 for all surfaces. */
  focus: number;
  count: number; quantity: Quantity; surface: number; density: number; contrast: number;
  volumeColor: 'field' | 'none'; volumeReverse: boolean;
  contourLevel: number; contourReverse: boolean; contourAccuracy: number;
  fieldReverse: boolean; fieldContours: boolean; fieldAccuracy: number;
  innerStart: number; innerStep: number; outerFade: number; outerEnd: number;
}
export type SectionLines = 'flux' | 'contours' | 'none';
export interface SectionSettings { enabled: boolean; phi: number; colored: boolean; lines: SectionLines }
export interface View {
  yaw: number; pitch: number; zoom: number; showCoils: boolean;
  camera: CameraSettings; surfaceView: SurfaceSettings; section: SectionSettings;
}
export type ViewUpdate = Partial<Omit<View, 'camera' | 'surfaceView' | 'section'>> & {
  camera?: Partial<CameraSettings>; surfaceView?: Partial<SurfaceSettings>; section?: Partial<SectionSettings>;
};
export interface ViewerOptions {
  canvas: Canvas; sectionCanvas?: Canvas; device?: GPUDevice; equilibrium?: Equilibrium;
  viewport?: Viewport; sectionViewport?: Viewport; view?: ViewUpdate; palette?: Palette;
  onError?: (error: Error | GPUError) => void; signal?: AbortSignal;
}
export interface Viewer {
  readonly device: GPUDevice; readonly canvas: Canvas;
  setEquilibrium(data: Equilibrium): void;
  setView(view: ViewUpdate): void;
  getView(): View;
  setCoils(curves: readonly (readonly (readonly [number, number, number])[])[]): void;
  setPalette(palette: Palette): void;
  resize(viewport?: Viewport, sectionViewport?: Viewport): void;
  render(): boolean;
  subscribe(listener: (view: View) => void): () => void;
  clear(): Promise<void>;
  destroy(): Promise<void>;
}
export function createViewer(options: ViewerOptions): Promise<Viewer>;
export function validateEquilibrium(data: Equilibrium, device?: GPUDevice): Equilibrium;
export function fourierPoint(grid: FourierGrid, coefficients: Numbers, theta: number, phi: number): [number, number];
export const FIELD_COLORS: number[][];
export const FIELD_QUANTITIES: Readonly<Record<Quantity, {index: number; label: string; unit: string; description: string}>>;
export const SURFACE_DEFAULTS: Readonly<SurfaceSettings>;
export const ACCURACY_LABELS: string[];
export function fieldQuantity(value: unknown): Quantity;
export function fieldInfo(value: unknown): typeof FIELD_QUANTITIES[Quantity];
export function accuracy(value?: number): number;
export function accuracyScale(value?: number): number;
export function sectionSegments(value?: number): number;
export function surfaceGrid(data: Equilibrium, accuracy?: number, limits?: Partial<GPUSupportedLimits>): {thetaSegments: number; phiSegments: number};
export function volumeGrid(data: Equilibrium, accuracy?: number, limits?: Partial<GPUSupportedLimits>, contour?: boolean): {theta: number; phi: number; size: number};
export function cameraSettings(value?: Partial<CameraSettings>): CameraSettings;
export function surfaceSettings(value?: Partial<SurfaceSettings>): SurfaceSettings;
export function surfaceColor(rank: number, count: number): number[];
export interface AxisFrame {eye: number[]; right: number[]; up: number[]; forward: number[]; zoom: number}
export function axisData(data: Equilibrium): {fourier: FourierGrid; coefficients: Float64Array} | null;
export function axisFrame(data: Equilibrium, camera?: Partial<CameraSettings>, sectionPhi?: number | null): AxisFrame | null;
export function cameraFrame(state: {fourier: Equilibrium; camera?: Partial<CameraSettings>; fieldSection?: {phi: number}; inset?: boolean}): AxisFrame | null;
export interface SurfaceLayout {
  settings: SurfaceSettings; available: number; field?: {quantity: Quantity; range: Range} | null;
  surfaces: {source: number; index: number; outer: boolean; color: number[]; start: number; end: number; fade: number; startFace?: boolean; innerSource?: number}[];
}
export function surfaceLayout(data: Equilibrium | null, settings?: Partial<SurfaceSettings>): SurfaceLayout;
export function fieldData(data: Equilibrium): {ntheta: number; nzeta: number; points: number; ranges: NonNullable<Equilibrium['resident']>['ranges']} | null;
export interface SectionLayout {
  quantity: Quantity; reverse: boolean; contours: boolean; accuracy: number;
  surfaces: {index: number; source: number}[]; range: Range | null; inner: number | null; strips: number[];
}
export function fieldSectionLayout(data: Equilibrium, quantity?: Quantity, reverse?: boolean, contours?: boolean, accuracy?: number): SectionLayout;
export function sectionLineMode(value?: SectionLines, contours?: boolean): SectionLines;
export function sectionSurfaceSources(data: {surfaces: Surface[]}, count?: number): number[];

/** Low-level renderers for applications with their own scheduling and controls. */
export class SectionGeometry {
  constructor(device: GPUDevice);
  readonly device: GPUDevice; readonly segments: number; readonly generation: number;
  readonly points: GPUBuffer; readonly outline: GPUBuffer; readonly bounds: GPUBuffer;
  initialize(): Promise<void>;
  setFourier(data: Equilibrium, coefficients?: GPUBuffer, segments?: number): boolean;
  update(phi: number): void;
  destroy(): void;
}
export interface SectionView {
  fourier: Equilibrium; phi: number; layout: SectionLayout; colored?: boolean; lines?: SectionLines;
  gpu?: GPUBuffer; viewport: Viewport; palette: number[][];
}
export class SectionRenderer {
  static create(canvas: Canvas, device: GPUDevice, geometry?: SectionGeometry): Promise<SectionRenderer>;
  readonly device: GPUDevice; readonly geometry: SectionGeometry;
  draw(view: SectionView): boolean | undefined;
  destroy(): void;
}
export interface RenderState {
  fourier: Equilibrium; yaw: number; pitch: number; zoom: number; viewport: Viewport;
  palette?: Palette; surfaceView?: Partial<SurfaceSettings>; axisFrame?: AxisFrame | null;
  inset?: boolean; showCoils?: boolean;
  coils?: {positions: Float32Array; indices: Uint32Array; radius: number};
  section?: Float32Array | {gpu: GPUBuffer; segments: number};
  fieldSection?: {phi: number; layout: SectionLayout & {lines?: SectionLines};
    points: Float32Array | GPUBuffer; segments: number; generation?: number; gpu?: GPUBuffer; residentPoints?: boolean};
  volumeFourier?: Equilibrium;
}
export class EquilibriumRenderer {
  static create(canvas: Canvas, device?: GPUDevice): Promise<EquilibriumRenderer>;
  constructor(canvas: Canvas, device: GPUDevice, ownsDevice?: boolean);
  readonly device: GPUDevice; readonly canvas: Canvas;
  initialize(): Promise<void>;
  draw(state: RenderState): boolean | undefined;
  destroy(): void;
}
export class VolumeRenderer {
  constructor(owner: EquilibriumRenderer);
  initialize(cameraLayout: GPUBindGroupLayout): Promise<void>;
  setSource(data: Equilibrium, encoder: GPUCommandEncoder, accuracy?: number, contour?: boolean): boolean;
  draw(encoder: GPUCommandEncoder, output: GPUTextureView, settings: SurfaceSettings): void;
  destroy(): void;
}
