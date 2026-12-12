/* Native images and ID contours; captions follow actual marker positions. */
(() => {
'use strict';
const NS='http://www.w3.org/2000/svg', asset=n=>n.startsWith('img/')?n:'img/interactive/'+n;
const make=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!=null)n.textContent=text;return n;};
const button=(text,fn)=>{const b=document.createElement('button');b.type='button';b.className='demo-button';b.textContent=text;b.addEventListener('click',fn);return b;};
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
async function data(path){const r=await fetch(path);if(!r.ok)throw Error('Preview unavailable');return r.json();}
function error(root){const p=document.createElement('p');p.className='demo-error';p.textContent='This preview could not load. ';p.append(button('Try again',()=>location.reload()));root.append(p);}
function interaction(root){
 const views=[];
 function select(number){const active=number==null?null:Number(number);root.querySelectorAll('[data-label]').forEach(n=>{const on=active!==null&&Number(n.dataset.label)===active;n.classList.toggle('is-active',on);if(n.tagName==='BUTTON')n.setAttribute('aria-pressed',String(on));});views.forEach(v=>v.show(active));}
 root.addEventListener('pointerleave',()=>select(null));
 root.addEventListener('keydown',e=>{if(e.key==='Escape'){document.activeElement?.blur();select(null);}});
 document.addEventListener('pointerdown',e=>{if(!root.contains(e.target))select(null);});
 return {select,views};
}
function bind(node,id,select){
 node.addEventListener('pointerenter',e=>{if(e.pointerType!=='touch')select(id);});
 node.addEventListener('pointerleave',()=>select(null));
 node.addEventListener('focus',()=>select(id));node.addEventListener('blur',()=>select(null));node.addEventListener('click',()=>select(id));
}
function key(host,labels,select){
 host.replaceChildren();labels.forEach(l=>{const li=document.createElement('li'),b=button('',()=>{}),n=document.createElement('span');b.className='';b.dataset.label=l.number;b.setAttribute('aria-pressed','false');n.className='key-n';n.textContent=l.number;b.append(n,document.createTextNode(l.text));bind(b,l.number,select);li.append(b);host.append(li);});
}
function createView(host,source,width,height,labels,controller,options={}){
 host._dispose?.();
 const svg=make('svg',{'aria-hidden':'true',class:'anatomy-scene'}),image=make('image',{href:asset(source),class:'anatomy-image'});svg.append(image);
 const overlay=document.createElement('div');overlay.className='anatomy-overlay';
 const caption=document.createElement('span');caption.className='anatomy-caption';caption.hidden=true;
 const leader=make('path',{class:'anatomy-leader'});leader.style.display='none';svg.append(leader);
 host.setAttribute('aria-label',options.alt||'Anatomy preview');host.replaceChildren(svg,overlay,caption);
 let current=null,points=new Map(),bounds;
 const groups=labels.filter(l=>options.scan?l.scanPoint:l.point).map(l=>{
  const g=make('g',{'data-label':l.number,class:'anatomy-label'});svg.insertBefore(g,leader);
  if(!options.scan)(l.polygons||[]).forEach(poly=>{if(poly.length>=3){const p=make('polygon',{class:'anatomy-contour'});p._points=poly;g.append(p);}});
  const pin=button(String(l.number),()=>{});pin.className='demo-pin';pin.dataset.label=l.number;pin.setAttribute('aria-label',l.text);pin.setAttribute('aria-pressed','false');bind(pin,l.number,controller.select);overlay.append(pin);
  return {l,g,pin};
 });
 function project(p){return [bounds.x+p[0]*bounds.w,bounds.y+p[1]*bounds.h];}
 function draw(){
  const W=host.clientWidth,H=host.clientHeight;if(!W||!H)return;
  svg.setAttribute('viewBox','0 0 '+W+' '+H);
  // Frame transparent padding without altering the native specimen.
  const crop=options.section?{x:.25,y:.11,w:.5,h:.80}:{x:0,y:0,w:1,h:1};
  const areaW=W*(W<450?.95:options.section?.75:.70),areaH=H-24;
  const s=Math.min(areaW/(width*crop.w),areaH/(height*crop.h));
  bounds={x:(W-width*crop.w*s)/2-crop.x*width*s,y:(H-height*crop.h*s)/2-crop.y*height*s,w:width*s,h:height*s};
  Object.entries({x:bounds.x,y:bounds.y,width:bounds.w,height:bounds.h}).forEach(([k,v])=>image.setAttribute(k,v));
  groups.forEach(({l,g,pin})=>{const p=project(options.scan?l.scanPoint:l.point);points.set(Number(l.number),p);pin.style.left=p[0]+'px';pin.style.top=p[1]+'px';g.querySelectorAll('polygon').forEach(n=>n.setAttribute('points',n._points.map(p=>project(p).join(',')).join(' ')));});
  show(current);
 }
 function show(number){
  current=number;const l=labels.find(l=>Number(l.number)===number),p=points.get(number);
  if(!l||!p){caption.hidden=true;leader.style.display='none';return;}
  caption.textContent=l.text;caption.hidden=false;
  const W=host.clientWidth,H=host.clientHeight,left=p[0]<W/2;
  const sb=options.specimenBounds||[0,0,1,1],edgeX=bounds.x+(left?sb[0]:sb[0]+sb[2])*bounds.w;
  const wallSpace=left?edgeX-32:W-edgeX-32;
  caption.style.maxWidth=(W<450?110:Math.min(230,Math.max(72,wallSpace)))+'px';
  const cw=caption.offsetWidth,ch=caption.offsetHeight;
  const x=left?Math.max(4,edgeX-cw-28):Math.min(W-cw-4,edgeX+28),y=clamp(p[1]-ch/2,4,H-ch-4);
  caption.style.left=x+'px';caption.style.top=y+'px';caption.classList.toggle('is-left',left);
  const rail=left?x+cw+7:x-7,cy=y+ch/2,edge=p[0]+(left?-10:10);
  leader.setAttribute('d','M'+edge+' '+p[1]+'H'+rail+'V'+cy+' M'+rail+' '+(cy-6)+'V'+(cy+6));leader.style.display='';
 }
 const api={show};controller.views.push(api);
 const observer=new ResizeObserver(draw);observer.observe(host);draw();
 host._dispose=()=>{observer.disconnect();const i=controller.views.indexOf(api);if(i>=0)controller.views.splice(i,1);};
}
function section(d){
 const root=document.querySelector('#section-demo'),stage=root.querySelector('.demo-stage'),list=root.querySelector('.anatomy-key'),slider=root.querySelector('input'),out=root.querySelector('output'),ctl=interaction(root);
 let index=d.defaultFrame??Math.floor(d.frames.length/2);slider.max=d.frames.length-1;slider.value=index;
 function render(){const f=d.frames[index],labels=f.labels.filter(l=>Number(l.number)<=10);
  if(labels.length<7)for(const l of [...f.labels].sort((a,b)=>(b.visiblePixels||0)-(a.visiblePixels||0))){if(labels.length>=10)break;if(!labels.includes(l)&&labels.every(a=>Math.hypot(a.point[0]-l.point[0],a.point[1]-l.point[1])>.045))labels.push(l);}
  ctl.select(null);createView(stage,f.image,d.width,d.height,labels,ctl,{section:true,specimenBounds:[.2625,.12364,.475,.77182],alt:'Coronal section of the upper body'});key(list,labels,ctl.select);out.textContent=Math.round(f.fraction*100)+'%';slider.setAttribute('aria-valuetext',out.textContent+' from anterior to posterior');root.querySelector('.section-empty').hidden=f.labels.length>0;}
 slider.addEventListener('input',()=>{index=Number(slider.value);render();warm(index);});
 const loaded=new Set();function warm(i){for(let n=Math.max(0,i-3);n<=Math.min(d.frames.length-1,i+3);n++)if(!loaded.has(n)){loaded.add(n);const image=new Image();image.src=asset(d.frames[n].image);}}
 render();const observer=new IntersectionObserver(entries=>{if(entries.some(e=>e.isIntersecting)){warm(index);observer.disconnect();}},{rootMargin:'400px'});observer.observe(root);
}
function radiology(root,d){const ctl=interaction(root);createView(root.querySelector('.scan-stage'),d.scan.image,d.scan.width,d.scan.height,d.labels,ctl,{scan:true,alt:root.querySelector('h3').textContent});createView(root.querySelector('.model-stage'),d.image,d.width,d.height,d.labels,ctl,{specimenBounds:d.caseId.includes('renal')||root.id==='case-kidney'?[.16333,0,.67333,1]:[0,0,1,1],alt:'Matching anatomical reference'});key(root.querySelector('.anatomy-key'),d.labels,ctl.select);}
function lessons(d){
 const root=document.querySelector('#lesson-demo'),steps=d.steps,menu=root.querySelector('.lesson-step-select'),stage=root.querySelector('.demo-stage'),ctl=interaction(root);let index=0;
 root.querySelector('.lesson-title').textContent=d.title;
 steps.forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=(s.sourceStep||i+1)+'. '+s.title;menu.append(o);});menu.addEventListener('change',()=>show(Number(menu.value)));
 const previous=button('Back',()=>show(index-1)),next=button('Next',()=>show(index+1));root.querySelector('.lesson-nav').append(previous,next);
 function show(i){index=i;const s=steps[i];menu.value=i;ctl.select(null);root.querySelector('.lesson-step-count').textContent='Step '+(s.sourceStep||i+1)+' of '+(d.sourceStepCount||steps.length);
  root.querySelector('h3').textContent=s.title;const body=root.querySelector('.lesson-body');body.replaceChildren();
  if(s.bodyHtml){body.innerHTML=s.bodyHtml;}else{(Array.isArray(s.body)?s.body:[s.body]).forEach(t=>{const p=document.createElement('p');p.textContent=t;body.append(p);});}
  const objectives=root.querySelector('.lesson-objectives');objectives.replaceChildren();if(i===0&&d.objectives?.length){const title=document.createElement('p');title.textContent='By the end you should be able to';objectives.append(title);const ul=document.createElement('ul');d.objectives.forEach(t=>{const li=document.createElement('li');li.textContent=t;ul.append(li);});objectives.append(ul);}
  root.querySelector('.lesson-recall').hidden=!s.question;root.querySelector('.lesson-question').textContent=s.question;root.querySelector('.lesson-answer').textContent=s.answer;root.querySelector('details').open=false;
  createView(stage,s.image,d.width||s.width,d.height||s.height,s.labels,ctl,{specimenBounds:s.specimenBounds?[s.specimenBounds.x/(d.width||s.width),s.specimenBounds.y/(d.height||s.height),s.specimenBounds.width/(d.width||s.width),s.specimenBounds.height/(d.height||s.height)]:[.25,0,.5,1],alt:s.alt||s.title});key(root.querySelector('.anatomy-key'),s.labels,ctl.select);previous.disabled=i===0;next.disabled=i===steps.length-1;
 }show(0);
}
data('img/interactive/render-data.json').then(d=>{section(d.section);radiology(document.querySelector('#case-kidney'),d.kidney);radiology(document.querySelector('#case-cervical'),d.cervical);}).catch(e=>{console.error(e);['#section-demo','#case-kidney','#case-cervical'].forEach(s=>error(document.querySelector(s)));});
data('img/interactive/lesson-data.json').then(lessons).catch(e=>{console.error(e);error(document.querySelector('#lesson-demo'));});
})();
