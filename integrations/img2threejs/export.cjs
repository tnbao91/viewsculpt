// Serialize a trusted, agent-authored factory. No scene rendering or geometry edits.
const fs = require('node:fs');
const path = require('node:path');
const {createRequire} = require('node:module');
const [factory, name, out] = process.argv.slice(2);
if (process.argv.length !== 5 || !out.endsWith('.glb') || fs.existsSync(out)) {
  console.error('Usage: ./generate img2threejs IMAGES FACTORY.ts FUNCTION NEW.glb');
  process.exit(2);
}
const base = process.env.VIEWSCULPT_PROVIDERS_DIR ||
  path.resolve(__dirname, '../../.runtime/providers');
const deps = path.resolve(base, 'three-export');
const tools = createRequire(path.join(deps, 'package.json'));
const workspace = fs.realpathSync(process.cwd());
const origin = 'http://factory.localhost';
async function run() {
  const bundle = tools('esbuild').buildSync({
    stdin: {contents: `
      import * as factory from ${JSON.stringify(path.resolve(factory))};
      import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
      import {DefaultLoadingManager as loader} from 'three';
      window.serialize = async () => {
        const errors = [];
        let loaded = Promise.resolve();
        loader.onStart = () => {loaded = new Promise(resolve => loader.onLoad = resolve)};
        loader.onError = url => errors.push(url);
        const root = await factory[${JSON.stringify(name)}]();
        if (!root?.isObject3D) throw Error('Expected a Three.js Object3D');
        await loaded;
        if (errors.length) throw Error('Missing local textures ' + errors.join(', '));
        const bytes = await new GLTFExporter().parseAsync(root, {binary:true});
        const reader = new FileReader();
        const data = new Promise((resolve, reject) => {
          reader.onload = () => resolve(reader.result.split(',')[1]);
          reader.onerror = reject;
        });
        reader.readAsDataURL(new Blob([bytes]));
        return data;
      };
    `, resolveDir: workspace},
    nodePaths: [path.join(deps, 'node_modules')], bundle: true, write: false,
  });
  const browser = await tools('playwright-core').chromium.launch({channel:'chrome'});
  try {
    const page = await browser.newPage({serviceWorkers:'block'});
    await page.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      if (url.pathname === '/') return route.fulfill({contentType:'text/html',body:'<!doctype html>'});
      try {
        const file = decodeURIComponent(url.pathname);
        const real = fs.realpathSync(file.startsWith(workspace + '/') ? file : path.join(workspace,file));
        if (real.startsWith(workspace + '/') && /\.(png|webp|jpe?g)$/i.test(real))
          return route.fulfill({path:real});
      } catch {}
      return route.abort();
    });
    await page.goto(origin);
    await page.addScriptTag({content:bundle.outputFiles[0].text});
    const data = await page.evaluate(() => window.serialize());
    fs.mkdirSync(path.dirname(out), {recursive:true});
    fs.writeFileSync(out, Buffer.from(data,'base64'), {flag:'wx'});
  } finally {
    await browser.close();
  }
}
run().catch(error => {console.error(error.message); process.exitCode = 1});
