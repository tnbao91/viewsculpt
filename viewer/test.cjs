const assert = require('node:assert/strict')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { execFileSync } = require('node:child_process')
const { chromium } = require('playwright-core')

async function test() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'viewsculpt-viewer-'))
  const sample = path.resolve(__dirname, '../tests/fixtures/otter/source.glb')
  const html = path.join(tmp, 'offline.html')
  const browser = await chromium.launch({
    channel: 'chrome',
    args: ['--enable-gpu', '--disable-software-rasterizer', ...(process.platform === 'darwin' ? ['--use-angle=metal'] : [])]
  })
  try {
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
    const ready = () => page.waitForFunction(() => document.querySelector('#status').textContent.includes('tam giác'))
    await page.setInputFiles('#pick', sample)
    await ready()
    const status = await page.textContent('#status')
    console.log(gpu, status)
    for (const id of ['front', 'side', 'rear', 'oblique', 'clay', 'wire']) await page.click('#'+id)
    assert.equal(await page.getAttribute('#wire', 'aria-pressed'), 'true')
    await page.evaluate(() => {
      const dataTransfer = new DataTransfer()
      dataTransfer.items.add(new File([new Uint8Array([1])], 'bad.txt'))
      window.dispatchEvent(new DragEvent('drop', {dataTransfer}))
    })
    assert.match(await page.textContent('#status'), /chọn file GLB/)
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
    execFileSync(process.env.PYTHON || 'python3', [path.join(__dirname, 'pack.py'), sample, '-o', html])
    await page.goto(pathToFileURL(html).href)
    await ready()
    assert.equal(await page.textContent('#status'), status)
    if (process.env.SCREENSHOT) await page.screenshot({path: process.env.SCREENSHOT})
    assert.deepEqual(errors, [])
  } finally {
    await browser.close()
    fs.rmSync(tmp, {recursive:true, force:true})
  }
}

test().catch(error => { console.error(error); process.exitCode = 1 })
