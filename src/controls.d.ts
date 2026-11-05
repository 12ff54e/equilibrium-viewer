import type {Viewer} from './index.js';
/** Mount after creating a viewer with an HTMLCanvasElement. Destroy controls before the viewer. */
export function mountControls(container: HTMLElement, viewer: Viewer): {element: HTMLFormElement; destroy(): void};
