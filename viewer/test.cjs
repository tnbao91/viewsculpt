const assert = require('node:assert/strict')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { execFileSync } = require('node:child_process')
const { chromium } = require('playwright-core')

async function test() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'viewsculpt-viewer-'))
  const sample = path.join(tmp, 'box.glb')
  const local = path.resolve(__dirname, '../.venv/bin/python')
  const python = process.env.PYTHON || (fs.existsSync(local) ? local : 'python3')
  const html = path.join(tmp, 'offline.html')
  let browser
  try {
    execFileSync(python, ['-c', 'import sys, trimesh; trimesh.creation.box().export(sys.argv[1])', sample])
    execFileSync(python, [path.join(__dirname, 'pack.py'), sample, '-o', html])
    assert(fs.readFileSync(html, 'utf8').includes('"box.glb":'))
    if (process.argv.includes('--pack-only')) return
    browser = await chromium.launch({
      channel: 'chrome',
      args: ['--enable-gpu', '--disable-software-rasterizer', ...(process.platform === 'darwin' ? ['--use-angle=metal'] : [])]
    })
    const page = await browser.newPage({viewport: {width: 1024, height: 768}})
    const errors = []
    page.on('pageerror', error => errors.push(error.message))
    await page.route(/^https?:/, route => route.abort())
    await page.goto(pathToFileURL(path.join(__dirname, 'index.html')).href)
    assert(await page.isVisible('#empty'))
    const gpu = await page.evaluate(() => {
      const gl = document.querySelector('canvas').getContext('webgl2')
      return gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)
    })
    assert.doesNotMatch(gpu, /SwiftShader|software|llvmpipe/i)
    const ready = () => page.waitForFunction(() => document.querySelector('#status').textContent.includes('triangle'))
    await page.setInputFiles('#pick', sample)
    await ready()
    const status = await page.textContent('#status')
    assert.match(status, /box\.glb · 12 triangles/)
    console.log(gpu, status)
    for (const id of ['front', 'side', 'rear', 'oblique', 'clay', 'wire']) await page.click('#'+id)
    assert.equal(await page.getAttribute('#wire', 'aria-pressed'), 'true')
    await page.evaluate(() => {
      const dataTransfer = new DataTransfer()
      dataTransfer.items.add(new File([new Uint8Array([1])], 'bad.txt'))
      window.dispatchEvent(new DragEvent('drop', {dataTransfer}))
    })
    assert.match(await page.textContent('#status'), /Choose a GLB file/)
    await page.evaluate(() => {
      const transfer = new DataTransfer()
      const picker = document.querySelector('#pick')
      picker.onchange = () => {
        transfer.items.add(picker.files[0])
        window.dispatchEvent(new DragEvent('drop', {dataTransfer: transfer}))
      }
    })
    await page.setInputFiles('#pick', sample)
    await ready()
    assert.equal(await page.textContent('#status'), status)
    await page.goto(pathToFileURL(html).href)
    await ready()
    assert.equal(await page.textContent('#status'), status)
    if (process.env.SCREENSHOT) await page.screenshot({path: process.env.SCREENSHOT})
    // Draw and sample in the same task before the WebGL drawing buffer clears.
    const centerVisible = pose => page.evaluate(id => {
      document.getElementById(id).click()
      const gl = document.querySelector('canvas').getContext('webgl2')
      const pixel = (x, y) => {
        const rgba = new Uint8Array(4)
        gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, rgba)
        return rgba.join(',')
      }
      return pixel(gl.drawingBufferWidth / 2, gl.drawingBufferHeight / 2) !== pixel(1, 1)
    }, pose)
    for (const sided of ['False', 'True']) {
      const plane = path.join(tmp, 'plane-' + sided + '.glb')
      execFileSync(python, ['-c', `
import sys, trimesh
mesh = trimesh.Trimesh(vertices=[(-1,-1,0), (1,-1,0), (0,1,0)], faces=[[0,1,2]])
mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(doubleSided=${sided}))
mesh.export(sys.argv[1])
`, plane])
      await page.setInputFiles('#pick', plane)
      await page.waitForFunction(name => document.querySelector('#status').textContent.startsWith(name), path.basename(plane))
      assert(await centerVisible('front'))
      assert.equal(await centerVisible('rear'), sided === 'True')
      await page.click('#clay')
      assert.equal(await centerVisible('rear'), sided === 'True')
      await page.click('#clay')
    }
    assert.deepEqual(errors, [])
  } finally {
    await browser?.close()
    fs.rmSync(tmp, {recursive:true, force:true})
  }
}

test().catch(error => { console.error(error); process.exitCode = 1 })
