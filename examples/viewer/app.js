import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
const $=s=>document.getElementById(s)
const models=JSON.parse($('models').textContent)
for (let name of Object.keys(models)) $('model').add(new Option(name,name))
let current,seq=0
const scene=new T.Scene(),cam=new T.OrthographicCamera(-1,1,1,-1,.01,20)
const r=new T.WebGLRenderer({antialias:true})
r.setClearColor(0xeef1f3);r.setPixelRatio(Math.min(devicePixelRatio,2));r.localClippingEnabled=true
document.body.appendChild(r.domElement)
const c=new OrbitControls(cam,r.domElement)
c.minZoom=.5;c.maxZoom=14
const light=new T.DirectionalLight(0xfff7ef,2.35),rim=new T.DirectionalLight(0xcbdfff,1.22)
rim.position.set(3,1,-3)
scene.add(new T.HemisphereLight(0xf3f7ff,0xc4c5d6,1.28),light,rim)
const plane=new T.Plane(new T.Vector3(0,-1,0),2)
const clay=new T.MeshStandardMaterial({color:0xa1b2c4,roughness:.82})
function draw(){r.render(scene,cam)}
function resize(){
 const h=Math.max(1.24,1.12*innerHeight/innerWidth),w=h*innerWidth/innerHeight
 Object.assign(cam,{left:-w,right:w,top:h,bottom:-h})
 cam.updateProjectionMatrix();r.setSize(innerWidth,innerHeight);draw()
}
function pose(angle){
 let a=angle*Math.PI/180
 c.target.set(0,0,0);cam.position.set(5*Math.sin(a),0,5*Math.cos(a))
 cam.zoom=1;cam.updateProjectionMatrix();c.update();draw()
}
function update(){
 let a=$('light').value*Math.PI/180
 light.position.set(Math.sin(a),.84,Math.cos(a))
 plane.constant=Number($('slice').value)/100
 current?.traverse(o=>{
  if(!o.isMesh)return
  o.material=$('clay').classList.contains('on')?clay:o.userData.saved
  o.material.wireframe=$('wire').classList.contains('on')
  o.material.clippingPlanes=[plane];o.material.side=T.DoubleSide
 })
 draw()
}
for(let [id,a] of Object.entries({front:0,oblique:37,side:-90,rear:180}))$(id).onclick=()=>pose(a)
for(let id of ['clay','wire'])$(id).onclick=()=>{$(id).classList.toggle('on');update()}
$('light').oninput=$('slice').oninput=update
c.addEventListener('change',draw);onresize=resize;resize();pose(37)
async function show(file){
 const id=++seq
 $('status').textContent='Đang mở…'
 try{
 const bytes=file?await file.arrayBuffer():await new Response(new Blob([Uint8Array.from(atob(models[$('model').value]),s=>s.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
 const manager=new T.LoadingManager()
 manager.setURLModifier(url=>{if(!/^(blob:|data:)/.test(url))throw Error('Chỉ hỗ trợ GLB tự chứa');return url})
 const obj=(await new GLTFLoader(manager).parseAsync(bytes,'')).scene
 if(id!==seq)return
 if(current){scene.remove(current);current.traverse(o=>{if(o.isMesh){o.geometry.dispose();o.userData.saved.dispose()}})}
 current=obj
 const box=new T.Box3().setFromObject(obj),center=box.getCenter(new T.Vector3()),dim=box.getSize(new T.Vector3())
 const scale=1.68/Math.max(dim.x,dim.y,dim.z)
 obj.scale.multiplyScalar(scale);obj.position.sub(center.multiplyScalar(scale))
 let triangles=0
 obj.traverse(o=>{if(o.isMesh){o.userData.saved=o.material;triangles+=(o.geometry.index?.count??o.geometry.attributes.position.count)/3}})
 scene.add(obj)
 $('status').textContent=(file?file.name+' · ':'')+triangles.toLocaleString('vi-VN')+' tam giác'
 $('slice').value=100
 update()
 }catch(e){$('status').textContent=e.message;console.error(e)}
}
$('model').onchange=()=>show()
$('pick').onchange=e=>show(e.target.files[0])
ondragover=e=>e.preventDefault()
ondrop=e=>{e.preventDefault();show(e.dataTransfer.files[0])}
show()
