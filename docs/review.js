const $=id=>document.getElementById(id),film=$('film'),canvas=$('chart');
let samples, scores, selected=0, cuts=[], videoURL, end=null;
const time=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t%60)).padStart(2,'0');
const edge=t=>time(t)+(Number.isInteger(t)?'':'.5');
function draw(){
  if(!scores)return;
  const ratio=devicePixelRatio||1, w=canvas.clientWidth,h=canvas.clientHeight;
  canvas.width=w*ratio;canvas.height=h*ratio;
  const c=canvas.getContext('2d');c.scale(ratio,ratio);
  const low=Math.min(...scores),high=Math.max(...scores);
  const X=t=>t*w/scores.length,Y=s=>h-6-(h-30)*(s-low)/(high-low||1);
  c.strokeStyle='#32414e';c.lineWidth=1;
  for(let i=0;i<=6;i++){c.beginPath();c.moveTo(w*i/6,15);c.lineTo(w*i/6,h);c.stroke()}
  for(let i=1;i<=4;i++){c.beginPath();c.moveTo(0,h*i/4);c.lineTo(w,h*i/4);c.stroke()}
  const fill=c.createLinearGradient(0,0,0,h);fill.addColorStop(0,'#7ed2dd88');fill.addColorStop(1,'#7ed2dd04');
  c.beginPath();c.moveTo(0,h);
  for(let i=0;i<scores.length;i++)c.lineTo(X(i),Y(scores[i]));
  c.strokeStyle='#7dbbc7';c.lineWidth=1.15;c.stroke();c.lineTo(w,h);c.fillStyle=fill;c.fill();
  cuts.forEach(({peak,start,stop},i)=>{
    const x=X(peak),y=Y(scores[peak]),active=i===selected;
    c.fillStyle=active?'#c7fa6944':'#c7fa691e';
    c.fillRect(x-Math.max(3,X(stop-start)/2),y,Math.max(6,X(stop-start)),h-y);
    c.strokeStyle=active?'#fff':'#c7fa69';c.lineWidth=1.8;c.beginPath();c.moveTo(x,h);c.lineTo(x,y);c.stroke();
    c.beginPath();c.arc(x,y,active?7:5,0,Math.PI*2);c.fillStyle='#19212b';c.fill();c.stroke();
    if(active){c.fillStyle='#fff';c.font='bold 12px monospace';c.textAlign='center';c.fillText(time(peak),Math.max(22,Math.min(w-22,x)),y-12)}
  });
}
function choose(i,play=false){
  selected=i;
  const cut=cuts[i];
  $('focus').textContent='PEAK '+time(cut.peak)+'   /   SCORE '+scores[cut.peak].toFixed(2);
  Array.from($('cards').children).forEach((el,j)=>{el.classList.toggle('active',j===i);el.setAttribute('aria-pressed',String(i===j))});
  draw();
  if(videoURL && play){
    if(cut.start>=film.duration){$('notice').textContent='This cut is beyond the attached video. Choose the matching half.';return}
    end=cut.stop;film.currentTime=cut.start;film.play().catch(()=>{$('notice').textContent='This browser cannot play the selected video.'});
  }
}
function update(){
  if(!scores)return;
  const count=+$('count').value,width=+$('width').value;
  const strict=$('strict').checked;
  const cutoff=samples[+$('fixture').value].cut;
  if(videoURL){film.pause();end=null}
  $('seconds').textContent=width+'s';
  const order=scores.map((s,i)=>i).sort((a,b)=>scores[b]-scores[a]);
  cuts=[];
  for(const peak of order){
    if(strict && scores[peak]<cutoff)break;
    if(cuts.every(c=>Math.abs(c.peak-peak)>=12))cuts.push({peak,start:Math.max(0,peak-width/2),stop:Math.min(scores.length,peak+width/2),rank:cuts.length+1});
    if(cuts.length===count)break;
  }
  cuts.sort((a,b)=>a.peak-b.peak);
  $('n').textContent=strict?cuts.length+'/'+count:count;
  $('tradeoff').textContent=count===5?
    (strict?'12 test matches · 28 hits and 50 false alarms. Lower recall.':'12 test matches · 40 hits and 80 false alarms at five cuts per half.'):
    'The evaluation used a limit of five candidates per half.';
  $('export').disabled=!cuts.length;
  $('duration').textContent=time(cuts.reduce((a,c)=>a+c.stop-c.start,0));
  $('cards').replaceChildren();
  cuts.forEach(({start,stop,rank,peak},i)=>{
    const el=document.createElement('button');el.className='pick';
    el.innerHTML='<span>CUT '+String(i+1).padStart(2,'0')+' · RANK '+rank+'</span><strong>'+edge(start)+' – '+edge(stop)+'</strong><div class="bar" style="--v:'+(100-(rank-1)*9)+'%"></div><span>Score '+scores[peak].toFixed(2)+'</span>';
    el.onclick=()=>choose(i,true);$('cards').append(el)
  });
  if(cuts.length)choose(cuts.findIndex(c=>c.rank===1));
  else{
    selected=-1;$('focus').textContent='NO PEAK ABOVE CUTOFF';
    $('cards').textContent='No cuts passed the filter. Turn it off to review weaker candidates.';
    draw();
  }
}
function load(){
  const item=samples[+$('fixture').value];scores=item.scores;
  if(videoURL){film.pause();film.removeAttribute('src');film.load();URL.revokeObjectURL(videoURL);film.hidden=true;videoURL=null}
  $('match').textContent=item.name.slice(19);
  $('context').textContent=item.name.slice(0,10)+'   ·   Half '+item.half+'   ·   '+time(scores.length)+'   ·   One model score per second';
  $('ticks').innerHTML=Array.from({length:7},(_,i)=>'<span>'+time(scores.length*i/6)+'</span>').join('');
  $('notice').textContent='Predictions from a held-out match. Attach your matching half to preview the selected cuts. No footage is uploaded or included.';
  update()
}
$('count').oninput=$('width').oninput=update;
$('strict').onchange=update;
$('fixture').onchange=load;
window.addEventListener('resize',draw);
canvas.onclick=e=>{
  if(!scores||!cuts.length)return;
  const t=e.offsetX/canvas.clientWidth*scores.length;
  choose(cuts.reduce((best,c,i)=>Math.abs(c.peak-t)<Math.abs(cuts[best].peak-t)?i:best,0),true)
};
$('video').onchange=e=>{
  const file=e.target.files[0];if(!file)return;
  if(videoURL)URL.revokeObjectURL(videoURL);
  videoURL=URL.createObjectURL(file);film.src=videoURL;film.hidden=false;e.target.value='';
  film.onloadedmetadata=()=>{$('notice').textContent=Math.abs(film.duration-scores.length)>5?'Duration mismatch. Use the exact half with the same starting timestamp.':'Local preview ready. Click a cut to play it.'};
  film.onerror=()=>{$('notice').textContent='Unsupported video. Try an H.264 MP4 file.'}
};
film.ontimeupdate=()=>{if(end!==null&&film.currentTime>=end){film.pause();end=null}};
$('export').onclick=()=>{
  if(!scores||!cuts.length)return;
  const lines=cuts.map(c=>[c.start,c.stop,c.peak,c.rank,scores[c.peak]].join(','));
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['start_s,end_s,peak_s,rank,logit\n'+lines.join('\n')+'\n'],{type:'text/csv'}));a.download='matchcut-'+$('fixture').value+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
};
fetch('scores.json').then(r=>r.json()).then(data=>{
  samples=data;samples.forEach((s,i)=>$('fixture').add(new Option(s.name.slice(19).split(' ').slice(0,2).join(' ')+' · Half '+s.half,i)));load()
}).catch(()=>$('match').textContent='Could not load the match. Please refresh.');
