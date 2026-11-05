import {connectCdp} from './cdp.mjs';
const [url]=process.argv.slice(2);
if(!url)throw Error('Pass the HTTP URL of tests/browser.html served in a secure context');
const browser=await(await fetch(process.env.CDP_URL||'http://localhost:9333/json/version')).json();
const cdp=await connectCdp(browser.webSocketDebuggerUrl,60000);
let target;
try {
  target=(await cdp.call('Target.createTarget',{url:'about:blank',newWindow:false})).targetId;
  const session=(await cdp.call('Target.attachToTarget',{targetId:target,flatten:true})).sessionId;
  const call=(method,params)=>cdp.call(method,params,session);
  await call('Page.enable',{});await call('Network.enable',{});
  await call('Network.setCacheDisabled',{cacheDisabled:true});
  await call('Page.navigate',{url});await call('Page.bringToFront',{});
  for(let i=0;i<200;i++) {
    const exists=await call('Runtime.evaluate',{expression:'!!window.testResult',returnByValue:true});
    if(exists.result.value)break;
    if(i===199)throw Error('Browser test module did not load');
    await new Promise(resolve=>setTimeout(resolve,100));
  }
  const result=await call('Runtime.evaluate',{expression:'window.testResult',returnByValue:true,awaitPromise:true});
  console.log(JSON.stringify(result.result.value,null,2));
  if(!result.result.value?.ok)process.exitCode=1;
} finally {if(target)await cdp.call('Target.closeTarget',{targetId:target});cdp.close();}
