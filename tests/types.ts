import {createViewer, type Equilibrium, type Viewer} from '@12ff54e/equilibrium-viewer';
import {mountControls} from '@12ff54e/equilibrium-viewer/controls';
declare const canvas: HTMLCanvasElement, panel: HTMLElement, data: Equilibrium;
const viewer: Viewer = await createViewer({canvas, equilibrium:data, view:{surfaceView:{style:'field',quantity:'gradlnb'}}});
viewer.setView({camera:{mode:'axis'},section:{phi:Math.PI,enabled:true}});
const controls = mountControls(panel, viewer);
viewer.setPalette(['#000000','#ffffff','#123456','#789abc']);
// @ts-expect-error Only supported quantities are accepted.
viewer.setView({surfaceView:{quantity:'pressure'}});
controls.destroy();
await viewer.destroy();
