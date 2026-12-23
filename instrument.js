const $=id=>document.getElementById(id),scope=$('scope'),c=scope.getContext('2d');
const date=id=>({'20160830':'30 AUG 2016','20161026':'26 OCT 2016','20190407':'07 APR 2019'})[id.split('-')[1]];
gallery.forEach((r,i)=>$('pair').add(new Option(String(i+1).padStart(2,'0')+' · '+(i<3?'Central':'South')+' / '+date(r.a).slice(3)+' → '+date(r.b).slice(3),i)));
let row,photos,center,points,seq=0,frame,blend=0.5;
const R=402,Y=490,X=1080;
function ring(x){c.beginPath();c.arc(x,Y,R,0,2*Math.PI)}
function stroke(color,w=2){c.strokeStyle=color;c.lineWidth=w;c.stroke()}
function dot(x,y,r,col){c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=col;c.fill()}
function line(x,y,u,v,color,w){c.beginPath();c.moveTo(x,y);c.lineTo(u,v);stroke(color,w)}
function draw(){
 if(!photos)return;
 const t=Number($('mix').value)/100,gap=458-214*t,shift=458*(1-t),A=X-gap,B=X+gap;
 const [[a,b,u],[d,e,v]]=row.matrix,det=a*e-b*d;
 const [cx,cy,scale]=center;
 const x0=X-cx*scale,y0=Y-cy*scale;
 c.clearRect(0,0,2160,1020);
 const ink='#162722',yellow='#dbff54';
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

  if(right)c.transform(e*scale/det,-d*scale/det,-b*scale/det,a*scale/det,x0+shift+(b*v-e*u)*scale/det,y0+(d*u-a*v)*scale/det);
  else c.setTransform(scale,0,0,scale,x0-shift,y0);
  c.drawImage(photos[right?1:0],0,0);c.restore();
 }
 paint(false);paint(true);
 // Draw the common region twice, once for each acquisition, on the reference grid.
 c.save();ring(A);c.clip();ring(B);c.clip();
 paint(false);c.globalAlpha=blend;

 c.transform(e*scale/det,-d*scale/det,-b*scale/det,a*scale/det,x0+shift+(b*v-e*u)*scale/det,y0+(d*u-a*v)*scale/det);
 c.drawImage(photos[1],0,0);c.restore();
 if(blend===.5){
  c.save();ring(A);c.clip();ring(B);c.fillStyle='#e4ff6819';c.fill();c.restore();
 }
 let count=0;
 for(const [x,y,j,k] of points){
  const px=x*scale+x0-shift,py=y*scale+y0,qx=(e*(j-u)-b*(k-v))*scale/det+x0+shift,qy=(a*(k-v)-d*(j-u))*scale/det+y0;
  if(Math.hypot(px-A,py-Y)>R-7||Math.hypot(qx-B,qy-Y)>R-7)continue;
  const both=Math.hypot(px-B,py-Y)<R&&Math.hypot(qx-A,qy-Y)<R;
  if(both)count++;
  if(!$('dots').checked)continue;
  if(t<.99)line(px,py,qx,qy,'#e1ff6990',1.7);
  dot(px,py,8,ink);dot(px,py,5,both?yellow:'#fffde9');
  if(t<.99){dot(qx,qy,8,ink);dot(qx,qy,5,'#fcaa6b')}
 }
 for(const h of [A,B]){ring(h);stroke(ink,4)}
 $('shared').textContent=count+' pairs in the intersection';
 $('status').textContent=(t===1?'Aligned':t===0?'Separated':'Aligning')+'  /  '+row.pairs.length+' inliers';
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
 stop();const n=++seq,r=gallery[$('pair').value];
 $('status').textContent='Loading imagery';$('run').disabled=true;
 const ims=await Promise.all([r.a,r.b].map(async name=>{const im=new Image();im.src=name+'.jpg';await im.decode();return im}));
 if(n!==seq)return;
 photos=ims.map(im=>{
  const tile=document.createElement('canvas');
  tile.width=im.naturalWidth;tile.height=im.naturalHeight;
  const ctx=tile.getContext('2d');
  ctx.filter='brightness(1.48) contrast(1.14) saturate(1.18)';
  ctx.drawImage(im,0,0);
  return tile;
 });row=r;
 // Fit both circular apertures inside the source tiles, allowing for the
 // small affine offsets. Prefer wider views when match densities are similar.
 let best=-1;
 for(let y=152;y<=872;y+=10)for(let x=272;x<=752;x+=10){
  const z=Math.max(656/Math.min(x,1024-x),412/Math.min(y,1024-y));
  let score=0;
  for(const [u,v] of r.pairs){
   const distance=Math.hypot(Math.abs(u-x)*z+244,(v-y)*z);
   if(distance<R-10)score+=1+(R-distance)/R;
  }
  score/=Math.sqrt(z);
  if(score>best){center=[x,y,z];best=score}
 }
 points=r.pairs;
 $('dateA').textContent=date(r.a);$('dateB').textContent=date(r.b);
 $('run').disabled=false;$('mix').value=100;draw();
}
$('run').onclick=()=>$('run').textContent.includes('Pause')?stop():play();
$('pair').onchange=load;$('dots').onchange=draw;
$('mix').oninput=()=>{stop();draw()};
$('blink').onclick=()=>{blend=blend===.5?0:blend===0?1:.5;$('blink').textContent=blend===.5?'Blend 50%':blend===0?'A only':'B only';draw()};
function drag(ev){stop();$('mix').value=100*(ev.clientX-scope.getBoundingClientRect().left)/scope.clientWidth;draw()}
scope.onpointerdown=ev=>{scope.setPointerCapture(ev.pointerId);drag(ev)};
scope.onpointermove=ev=>{if(scope.hasPointerCapture(ev.pointerId))drag(ev)};
load();
