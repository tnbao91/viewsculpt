import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'

const $ = id => document.getElementById(id)
const models = JSON.parse($('models').textContent)
for (const name of Object.keys(models)) $('model').add(new Option(name, name))
$('model').hidden = !Object.keys(models).length

const scene = new T.Scene()
const camera = new T.OrthographicCamera(-1, 1, 1, -1, .01, 20)
const renderer = new T.WebGLRenderer({ antialias: true, failIfMajorPerformanceCaveat: true })
renderer.setClearColor(0xeef1f3)
renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
renderer.localClippingEnabled = true
document.body.appendChild(renderer.domElement)
const orbit = new OrbitControls(camera, renderer.domElement)
orbit.minZoom = .5
orbit.maxZoom = 14
const light = new T.DirectionalLight(0xfff7ef, 2.35)
const rim = new T.DirectionalLight(0xcbdfff, 1.22)
rim.position.set(3, 1, -3)
scene.add(new T.HemisphereLight(0xf3f7ff, 0xc4c5d6, 1.28), light, rim)
const plane = new T.Plane(new T.Vector3(0, -1, 0), 2)
const clay = new T.MeshStandardMaterial({color: 0xa1b2c4, roughness: .82})
const doubleClay = clay.clone()
doubleClay.side = T.DoubleSide
const originals = new WeakMap()
let current
let sequence = 0

function draw() {
  renderer.render(scene, camera)
}

function resize() {
  const height = Math.max(1.24, 1.12 * innerHeight / innerWidth)
  const width = height * innerWidth / innerHeight
  Object.assign(camera, {left: -width, right: width, top: height, bottom: -height})
  camera.updateProjectionMatrix()
  renderer.setSize(innerWidth, innerHeight)
  draw()
}

function pose(degrees) {
  const angle = degrees * Math.PI / 180
  orbit.target.set(0, 0, 0)
  camera.position.set(5 * Math.sin(angle), 0, 5 * Math.cos(angle))
  camera.zoom = 1
  camera.updateProjectionMatrix()
  orbit.update()
  draw()
}

function update() {
  const angle = $('light').value * Math.PI / 180
  light.position.set(Math.sin(angle), .84, Math.cos(angle))
  plane.constant = Number($('slice').value) / 100
  current?.traverse(mesh => {
    if (!mesh.isMesh) return
    const original = originals.get(mesh)
    const asClay = material => material.side === T.DoubleSide ? doubleClay : clay
    mesh.material = $('clay').ariaPressed === 'true'
      ? (Array.isArray(original) ? original.map(asClay) : asClay(original))
      : original
    for (const material of [mesh.material].flat()) {
      material.wireframe = $('wire').ariaPressed === 'true'
      material.clippingPlanes = [plane]
    }
  })
  draw()
}

function dispose(object) {
  const resources = new Set()
  object.traverse(mesh => {
    if (!mesh.isMesh) return
    resources.add(mesh.geometry)
    for (const material of [originals.get(mesh) ?? mesh.material].flat()) {
      resources.add(material)
      for (const value of Object.values(material)) {
        if (value?.isTexture) resources.add(value)
      }
    }
  })
  for (const resource of resources) resource.dispose()
}

async function embedded(name) {
  const bytes = Uint8Array.from(atob(models[name]), c => c.charCodeAt(0))
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  return new Response(stream).arrayBuffer()
}

async function show(file) {
  const id = ++sequence
  const name = file?.name ?? $('model').value
  $('status').textContent = 'Opening…'
  try {
    if (!/\.glb$/i.test(name)) throw Error('Choose a GLB file.')
    const bytes = file ? await file.arrayBuffer() : await embedded(name)
    const manager = new T.LoadingManager()
    manager.setURLModifier(url => {
      if (!/^(blob:|data:)/.test(url)) throw Error('Only self-contained GLBs are supported.')
      return url
    })
    const object = (await new GLTFLoader(manager).parseAsync(bytes, '')).scene
    if (id !== sequence) return dispose(object)
    const box = new T.Box3().setFromObject(object)
    const size = box.getSize(new T.Vector3())
    const extent = Math.max(size.x, size.y, size.z)
    if (!(extent > 0)) {
      dispose(object)
      throw Error('The GLB has no visible geometry.')
    }
    if (current) {
      scene.remove(current)
      dispose(current)
    }
    current = new T.Group()
    current.add(object)
    current.scale.setScalar(1.68 / extent)
    current.position.copy(box.getCenter(new T.Vector3())).multiplyScalar(-1.68 / extent)
    let triangles = 0
    object.traverse(mesh => {
      if (!mesh.isMesh) return
      originals.set(mesh, mesh.material)
      const count = mesh.geometry.index?.count ?? mesh.geometry.attributes.position.count
      triangles += count / 3 * (mesh.isInstancedMesh ? mesh.count : 1)
    })
    scene.add(current)
    $('status').textContent = name + ' · ' + triangles.toLocaleString('en-US') + (triangles === 1 ? ' triangle' : ' triangles')
    $('empty').hidden = true
    $('controls').hidden = false
    $('slice').value = 100
    update()
  } catch (error) {
    if (id === sequence) $('status').textContent = error.message
  }
}

for (const [id, angle] of Object.entries({front: 0, oblique: 37, side: -90, rear: 180})) {
  $(id).onclick = () => pose(angle)
}
for (const id of ['clay', 'wire']) {
  $(id).onclick = () => {
    $(id).ariaPressed = String($(id).ariaPressed !== 'true')
    update()
  }
}
$('light').oninput = $('slice').oninput = update
$('model').onchange = () => show()
$('open').onclick = () => $('pick').click()
$('pick').onchange = event => {
  const file = event.target.files[0]
  if (file) show(file)
  event.target.value = ''
}
window.ondragover = event => event.preventDefault()
window.ondrop = event => {
  event.preventDefault()
  if (event.dataTransfer.files.length) show(event.dataTransfer.files[0])
}
orbit.addEventListener('change', draw)
window.onresize = resize
resize()
pose(37)
if (!$('model').hidden) show()
