/* Offline KaTeX -> native-font vector PDF pages. All input/output stays in r2. */
const fs = require('fs');
const path = require('path');
const {pathToFileURL} = require('url');
const reqPath = process.argv[2];
if (!reqPath) throw new Error('Pass a batch request JSON path');
const input = JSON.parse(fs.readFileSync(reqPath,'utf8'));
// Packages are installed by the researcher from their public npm releases.
const katex = require('katex');
const {chromium} = require('playwright');
const cssPath = require.resolve('katex/dist/katex.css');
const executablePath = process.env.KAIROS_CHROMIUM || undefined;
function renderVariant(v,r){
 // Greek prose labels are an explicit Unicode text extension, not a math fallback.
 // Unknown commands and all other unsupported input remain fatal.
 const strict=(code,message)=>code==='unknownSymbol'&&/character "[\u0370-\u03ff\u1f00-\u1fff]"/.test(message)?'ignore':'error';
 try{return {tex:v.tex,lines:v.lines,html:katex.renderToString(v.tex,{displayMode:r.display!==false,output:'html',throwOnError:true,strict,trust:false})};}
 catch(e){process.stderr.write(`Equation ${r.key}: ${e.message}\n`);process.exit(1);}
}
const records = input.requests.map((r,i)=>({...r,index:i,variants:r.variants.map(v=>renderVariant(v,r))}));
const cssurl=pathToFileURL(cssPath).href;
const initial = records.map((r,i)=>`<section class="record" id="r${i}"><span class="math" style="font-size:${r.font_size}pt">${r.variants[0].html}${r.display===false?'<span class="baseline"></span>':''}</span></section>`).join('\n');
const html=`<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="${cssurl}"><style>
html,body{margin:0;padding:0;background:transparent;color:#173e49}
body{font-family:serif} .record{display:block;break-after:page;margin:0;padding:0;overflow:visible}
.record:last-child{break-after:auto}.math{display:inline-block;padding:2pt;white-space:nowrap;line-height:normal;vertical-align:top}
.katex{font-size:1em}.katex-display{margin:0;text-align:left}.katex-display>.katex{display:inline-block;text-align:left;white-space:nowrap}
.baseline{display:inline-block;width:0;height:0;vertical-align:baseline}
@page{margin:0;size:600pt 150pt}
</style></head><body>${initial}</body></html>`;
fs.writeFileSync(input.html,html,'utf8');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath,args:['--disable-gpu','--allow-file-access-from-files'],timeout:60000});
 try{
  const page=await browser.newPage({viewport:{width:1800,height:900},deviceScaleFactor:1});
  await page.goto(pathToFileURL(input.html).href,{waitUntil:'load'});
  await page.evaluate(()=>document.fonts.ready);
  const measurements=await page.evaluate(async (records)=>{
   const output=[];const rules=[];
   for(const r of records){
    const section=document.getElementById('r'+r.index), math=section.querySelector('.math');
    let best=null;
    for(const variant of r.variants){
     math.innerHTML=variant.html+(r.display===false?'<span class="baseline"></span>':'');
     math.style.fontSize=r.font_size+'pt';
     await document.fonts.ready;
     const rect=math.getBoundingClientRect(),width=rect.width*.75,height=rect.height*.75;
     if(!best||width<best.width)best={variant,width,height};
     if(width<=r.maxwidth+.05){best={variant,width,height};break;}
    }
    math.innerHTML=best.variant.html+(r.display===false?'<span class="baseline"></span>':'');
    const factor=Math.min(1,(r.maxwidth-4)/Math.max(.01,best.width-4));
    const size=r.font_size*factor;
    if(size<7.8)throw new Error(`Too wide at readable size: ${r.key} needs ${size.toFixed(2)} pt`);
    math.style.fontSize=size+'pt';await document.fonts.ready;
    const rect=math.getBoundingClientRect();
    const width=Math.ceil(rect.width*.75*100)/100+.02,height=Math.ceil(rect.height*.75*100)/100+.02;
    const marker=math.querySelector('.baseline');
    const baseline=marker?(marker.getBoundingClientRect().top-rect.top)*.75:null;
    section.style.page='p'+r.index;
    section.style.width=width+'pt';section.style.height=height+'pt';
    rules.push(`@page p${r.index}{size:${width}pt ${height}pt;margin:0}`);
    output.push({key:r.key,tex:r.tex,rendered_tex:best.variant.tex,display:r.display!==false,maxwidth:r.maxwidth,requested_font_size:r.font_size,font_size:size,lines:best.variant.lines,width,height,baseline_from_top:baseline,baseline_from_bottom:baseline===null?null:height-baseline,page_index:r.index});
   }
   const style=document.createElement('style');style.textContent=rules.join('\n');document.head.appendChild(style);
   return output;
  },records);
  await page.pdf({path:input.pdf,preferCSSPageSize:true,printBackground:true,displayHeaderFooter:false,margin:{top:0,right:0,bottom:0,left:0},timeout:120000});
  for (const item of measurements) item.engine=`KaTeX ${katex.version}; Chromium ${browser.version()}; native vector PDF`;
  fs.writeFileSync(input.metadata,JSON.stringify(measurements,null,2),'utf8');
  fs.writeFileSync(input.html,await page.content(),'utf8');
  process.stdout.write(JSON.stringify({rendered:measurements.length,pdf:input.pdf}));
 }finally{await browser.close();}
})().catch(e=>{process.stderr.write(e.stack+'\n');process.exitCode=1;});
