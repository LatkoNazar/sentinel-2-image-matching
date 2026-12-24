const $=id=>document.getElementById(id),scope=$('scope'),c=scope.getContext('2d');
const media=location.pathname.includes('/web/')?'../results/':'media/';
$('player').poster=media+'poster.jpg?v=2x2';
$('download').href=$('player').src=media+'seasons.mp4?v=2x2';
const date=id=>({spring:'07 APR 2019',summer:'30 AUG 2016',autumn:'26 OCT 2016',winter:'05 DEC 2016'})[id];
const pair=$('pair'),model=$('model'),home=$('location').innerHTML;
const label=(r,key)=>r.dates?r.dates[r[key]]:date(r[key]);
const all=name=>predictions[name].grid.concat(sites[name]||[]);
let pairs=all(model.value);
const reference=all('outdoor');
reference.forEach((r,i)=>{
 const place=r.country||'Ukraine '+r.region;
 pair.add(new Option(place+' · '+label(r,'a')+' → '+label(r,'b'),i));
});
pair.value='3';
function change(){
 const international=!!reference[pair.value].site;
 for(const opt of model.options)opt.disabled=international&&!sites[opt.value];
 if(model.selectedOptions[0].disabled)model.value='adaptive';
 pairs=all(model.value);
 return load();
}
model.onchange=change;
let row,photos,center,points,seq=0,frame,blend=0.5;
const R=402,Y=490,X=1080;
function ring(x){c.beginPath();c.arc(x,Y,R,0,2*Math.PI)}
function stroke(color,w=2){c.strokeStyle=color;c.lineWidth=w;c.stroke()}
function dot(x,y,r,col){c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=col;c.fill()}
function line(x,y,u,v,color,w){c.beginPath();c.moveTo(x,y);c.lineTo(u,v);stroke(color,w)}
function draw(){
 if(!photos)return;
 const t=Number($('mix').value)/100,gap=458-214*t,shift=458*(1-t),A=X-gap,B=X+gap;

 const [cx,cy,scale]=center;
 const x0=X-cx*scale,y0=Y-cy*scale;
 c.clearRect(0,0,2160,1020);
 const ink='#8194a7',cyan='#79dcd7';
 for(const h of [A,B]){
  for(let k=0;k<120;k++){
   const theta=k*Math.PI/60,r=R+10,w=k%10?6:21;
   const dx=Math.cos(theta),dy=Math.sin(theta);
   if((h===A?dx:-dx)*r>gap)continue;
   line(h+dx*r,Y+dy*r,h+dx*(r+w),Y+dy*(r+w),ink,k%10?1:2);
  }
 }
 function paint(right,alpha=1){
  c.save();ring(right?B:A);c.clip();
  c.fillStyle='#19342e';c.fillRect(0,0,2160,1020);
  c.globalAlpha=alpha;

  if(right)c.setTransform(scale,0,0,scale,x0+shift,y0);
  else c.setTransform(scale,0,0,scale,x0-shift,y0);
  c.drawImage(photos[right?1:0],0,0);c.restore();
 }
 paint(false);paint(true);
 // Draw the common region twice, once for each acquisition, on the reference grid.
 c.save();ring(A);c.clip();ring(B);c.clip();
 paint(false);c.globalAlpha=blend;

 c.setTransform(scale,0,0,scale,x0+shift,y0);
 c.drawImage(photos[1],0,0);c.restore();
 if(blend===.5){
  c.save();ring(A);c.clip();ring(B);c.fillStyle='#79dcd711';c.fill();c.restore();
 }
 let count=0;
 for(const [x,y,j,k] of points){
  const px=x*scale+x0-shift,py=y*scale+y0,qx=j*scale+x0+shift,qy=k*scale+y0;
  if(Math.hypot(px-A,py-Y)>R-7||Math.hypot(qx-B,qy-Y)>R-7)continue;
  const both=Math.hypot(px-B,py-Y)<R&&Math.hypot(qx-A,qy-Y)<R;
  if(both)count++;
  if(!$('dots').checked)continue;
  if(t<.99)line(px,py,qx,qy,'#79dcd7cd',1.7);
  dot(px,py,9,'#0d1117');dot(px,py,5,both?cyan:'#fffde9');
  if(t<.99){dot(qx,qy,9,'#0d1117');dot(qx,qy,5,'#ffab52')}
 }
 for(const h of [A,B]){ring(h);stroke(ink,4)}
 $('shared').textContent=count+' pairs in the intersection';
 $('status').textContent=(!row.count?'No match':t===1?'Aligned':t===0?'Separated':'Aligning')+'  /  '+row.count+' matches'+(row.threshold===.05?' · retry 0.05':'');
}
function stop(){cancelAnimationFrame(frame);$('run').textContent='↻  Run test'}
function play(){
 stop();let start=performance.now();
 $('run').textContent='Ⅱ  Pause';
 function step(now){
  const p=Math.max(0,Math.min(1,(now-start-500)/3400));
  $('mix').value=100*(p*p*(3-2*p));draw();
  if(p<1)frame=requestAnimationFrame(step);else stop();
 }
 step(start);
}
async function load(){
 stop();const n=++seq,r=pairs[$('pair').value];
 $('status').textContent='Loading imagery';$('run').disabled=true;
 const ims=await Promise.all([r.a,r.b].map(async name=>{const im=new Image();im.src=r.site?'chips/'+r.site+'-'+name+'.jpg':'chips/test'+r.region+'-'+name+'-TCI.png';await im.decode();return im}));
 if(n!==seq)return;
 photos=ims.map(im=>{
  const tile=document.createElement('canvas');
  tile.width=im.naturalWidth;tile.height=im.naturalHeight;
  const ctx=tile.getContext('2d');
  ctx.filter=r.site?'none':'brightness(1.48) contrast(1.14) saturate(1.18)';
  ctx.drawImage(im,0,0);
  return tile;
 });row=r;
 $('location').innerHTML=home;
 if(r.site)$('location').textContent=(r.site+' / '+r.country+' · 10 m per pixel').toUpperCase();
 // Keep both views within the 512 px crops throughout the slide.
 let best=-1;
 for(let y=76;y<=436;y+=5)for(let x=136;x<=376;x+=5){
  const z=Math.max(656/Math.min(x,512-x),412/Math.min(y,512-y));
  let score=0;
  for(const [u,v] of reference[pair.value].points){
   const distance=Math.hypot(Math.abs(u-x)*z+244,(v-y)*z);
   if(distance<R-10)score+=1+(R-distance)/R;
  }
  score/=Math.sqrt(z);
  if(score>best){center=[x,y,z];best=score}
 }
 if(!reference[pair.value].count)center=[256,256,2.6];
 points=r.points.filter(([x,y,j,k])=>Math.max(Math.hypot((x-center[0])*center[2]+244,(y-center[1])*center[2]),Math.hypot((j-center[0])*center[2]-244,(k-center[1])*center[2]))<R-7);
 $('dateA').textContent=label(r,'a');$('dateB').textContent=label(r,'b');
 $('run').disabled=false;$('mix').value=100;draw();
}
$('run').onclick=()=>$('run').textContent.includes('Pause')?stop():play();
pair.onchange=change;$('dots').onchange=draw;
$('mix').oninput=()=>{stop();draw()};
$('blink').onclick=()=>{blend=blend===.5?0:blend===0?1:.5;$('blink').textContent=blend===.5?'Blend 50%':blend===0?'A only':'B only';draw()};
function drag(ev){stop();$('mix').value=100*(ev.clientX-scope.getBoundingClientRect().left)/scope.clientWidth;draw()}
scope.onpointerdown=ev=>{scope.setPointerCapture(ev.pointerId);drag(ev)};
scope.onpointermove=ev=>{if(scope.hasPointerCapture(ev.pointerId))drag(ev)};
load().then(()=>{if(seq!==1||location.hash||matchMedia('(prefers-reduced-motion: reduce)').matches)return;play()});
