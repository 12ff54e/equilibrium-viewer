import {createViewer} from '../src/index.js';
import {equilibrium} from '../examples/equilibrium.js';
self.onmessage=async ({data:{canvas}})=>{
  let viewer;
  try {
    const errors=[];
    viewer=await createViewer({canvas,viewport:{width:360,height:240,dpr:1},equilibrium:equilibrium(),onError:error=>errors.push(error.message)});
    for(const style of ['surfaces','wireframe','field','volume','contour']) {
      viewer.setView({surfaceView:{style}});await viewer.device.queue.onSubmittedWorkDone();
    }
    viewer.setView({surfaceView:{style:'field'},section:{enabled:true,phi:.4},camera:{mode:'axis'}});
    await viewer.device.queue.onSubmittedWorkDone();
    viewer.render();const bitmap=canvas.transferToImageBitmap();
    await viewer.destroy();viewer=null;
    postMessage({ok:!errors.length,errors,bitmap},[bitmap]);
  } catch(error) {postMessage({ok:false,error:error.stack});} finally {await viewer?.destroy();}
};
