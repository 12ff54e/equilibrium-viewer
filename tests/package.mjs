import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile,rm,cp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {execFileSync} from 'node:child_process';
const root=resolve(new URL('..',import.meta.url).pathname),scratch=await mkdtemp(join(tmpdir(),'equilibrium-viewer-package-'));
try {
  const run=(args,cwd=root)=>execFileSync('npm',args,{cwd,encoding:'utf8'});
  const [pack]=JSON.parse(run(['pack','--json','--pack-destination',scratch]));
  assert(pack.files.some(file=>file.path==='src/index.d.ts'));
  assert(pack.files.some(file=>file.path==='styles/viewer.css'));
  assert(!pack.files.some(file=>file.path.startsWith('node_modules/')));
  const consumer=join(scratch,'consumer');
  run(['install','--prefix',consumer,'--ignore-scripts','--no-audit','--no-fund',join(scratch,pack.filename)]);
  await writeFile(join(consumer,'package.json'),'{"type":"module"}');
  await writeFile(join(consumer,'entry.mjs'),"import {createViewer, fourierPoint} from '@12ff54e/equilibrium-viewer';\nimport {mountControls} from '@12ff54e/equilibrium-viewer/controls';\nif(typeof createViewer!=='function'||typeof mountControls!=='function'||typeof fourierPoint!=='function')throw Error('Missing export');\n");
  execFileSync(process.execPath,['entry.mjs'],{cwd:consumer});
  await cp(join(root,'tests/types.ts'),join(consumer,'types.ts'));
  await cp(join(root,'tests/tsconfig.json'),join(consumer,'tsconfig.json'));
  execFileSync(join(root,'node_modules/.bin/tsc'),['-p',join(consumer,'tsconfig.json')],{stdio:'inherit'});
  const manifest=JSON.parse(await readFile(join(consumer,'node_modules/@12ff54e/equilibrium-viewer/package.json'),'utf8'));
  assert(!manifest.dependencies,'The viewer has no runtime dependencies');
  console.log('PASS: packed npm consumer, DOM-free imports and public TypeScript API');
} finally {await rm(scratch,{recursive:true,force:true});}
