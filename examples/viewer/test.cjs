const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright')
const path=require('node:path')
;(async()=>{
 const b=await chromium.launch({args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']})
 try{
 const page=await b.newPage({viewport:{width:960,height:720}})
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 await page.goto('file://'+path.resolve('output/exports/viewer.html'))
 for(let i=0;i<9;i++){
  await page.selectOption('#model',{index:i})
  await page.waitForFunction(()=>document.getElementById('status').textContent.includes('tam giác'),null,{timeout:12000})
  console.log(i,await page.textContent('#status'))
  if([0,7,8].includes(i))await page.screenshot({path:'output/results/sample'+i+'.png'})
 }
 for (let control of ['front','side','rear','oblique','clay','wire','wire'])await page.click('#'+control)
 await page.setInputFiles('#pick','output/results/otter/one.glb')
 await page.waitForFunction(()=>document.getElementById('status').textContent.startsWith('one.glb'))
 if(errors.length)throw Error(errors)
 }finally{await b.close()}
})()
