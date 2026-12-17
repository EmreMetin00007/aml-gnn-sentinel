// Layout uses only observed edges. Placing satellites never adds a link to the graph.
const PI = Math.PI;
const fmt = (v, n = 4) => v.toFixed(n).replace(".", ",");
const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
const integer = v => v.toLocaleString("tr-TR");
const icons = {
  network: '<circle cx="5" cy="13" r="3"/><circle cx="15" cy="5" r="3"/><circle cx="18" cy="19" r="3"/><path d="m7 11 6-4m-5 7 7 4M16 8l1 8"/>',
  flow: '<rect x="2" y="9" width="6" height="6" rx="1"/><rect x="16" y="3" width="6" height="6" rx="1"/><rect x="16" y="15" width="6" height="6" rx="1"/><path d="M8 12h4V6h4m-4 6v6h4"/>',
  expand: '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/>',
  less: '<path d="M3 8h5V3m13 5h-5V3M3 16h5v5m13-5h-5v5"/>',
  fit: '<path d="M12 2v4m0 12v4M2 12h4m12 0h4"/><circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="1.5"/>',
  plus: '<path d="M5 12h14M12 5v14"/>', minus:'<path d="M5 12h14"/>',
  arrow:'<path d="M3 12h17m-6-6 6 6-6 6"/>', back:'<path d="M20 12H4m6-6-6 6 6 6"/>',
  right:'<path d="m9 6 6 6-6 6"/>', in:'<path d="M18 6 6 18m0-9v9h9"/>', out:'<path d="M6 18 18 6m-9 0h9v9"/>',
  copy:'<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M15 5V4a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v11h2"/>',
  check:'<path d="m4 13 5 5L20 6"/>', warning:'<path d="M10.5 4a1.7 1.7 0 0 1 3 0l8 14a1.7 1.7 0 0 1-1.5 2.5H4A1.7 1.7 0 0 1 2.5 18Z"/><path d="M12 9v4m0 3v.1"/>',
  tx:'<path d="M3 8h17l-4-4M21 16H4l4 4"/>',
  branch:'<path d="M4 12h8m0-7v14m0-14h7m-7 7h7m-7 7h7"/>',
};
const icon = (name,size=17) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
const control = (name, title, picture=name) =>
  `<button type="button" data-act="${name}" aria-label="${title}" title="${title}">${icon(picture,18)}</button>`;

function radial(nodes, center, W, H) {
  const portrait = W < H * .94;
  const [w,h] = portrait ? [H,W] : [W,H];
  const first = nodes.filter(n => n.hop===1).sort((a,b) => b.adj.size-a.adj.size || a.id-b.id);
  first.forEach(n=>n.leaves=[]);
  for(const leaf of nodes.filter(n => n.hop===2)){
    const parent = first.find(n => leaf.adj.has(n));
    if (parent) parent.leaves.push(leaf);
  }
  const hubs = first.filter(n=>n.leaves.length>=5);
  const split = hubs.length>0 && hubs.length<=2 && first.length < 15;
  const rest = split ? first.filter(n=>!hubs.includes(n)) : first;
  const cx = w*(split && hubs.length===1 ? .35 : .5), cy = h*.5;
  Object.assign(center,{x:cx,y:cy});
  if (split) {
    hubs.forEach((n,i) => {
      const right = i===0;
      const span = Math.min(w*.21,h*.39);
      n.x = right ? w-span-7 : span+7;
      n.y = h * (right ? .56 : .44);
      const start = Math.atan2(cy-n.y,cx-n.x);
      const total = n.leaves.length;
      n.leaves.sort((a,b)=>(a.id%277)-(b.id%277)).forEach((leaf,j) => {
        const t = (j+.5)/total;
        const a = start + .29 + (2*PI-.58)*t;
        const r = .96 - (j%2)*.27 - .105*Math.sin(5*a);
        leaf.x = n.x + Math.cos(a)*span*r;
        leaf.y = n.y + Math.sin(a)*Math.min(h*.419,span*1.32)*r;
      });
    });
  }
  const count = rest.length;
  rest.forEach((n,i) => {
    let a = -PI/2 + 2*PI*i/count + .18;
    if (count===1) a = split ? PI : 0;
    if (count===2 && !split) a = PI*i+.21;
    let rx = w*(nodes.length>count+1 ? .272 : .355), ry = h*.303;
    if (split && hubs.length===2) {
      const top = i%2===0;
      const f = (Math.floor(i/2)+.5) / (top?Math.ceil(count/2):Math.floor(count/2));
      a = (top ? -PI/2 : PI/2) + (f-.5)*1.9;
      rx=w*.197; ry=h*.335;
    } else if (split) {
      a = PI/2 + (i+.5)*PI/count;
      rx = w*.269;
    }
    if(count>15) {rx*=i%2 ? 1.12 : .75; ry*=i%2 ? 1.21 : .78;}
    n.x=cx+rx*Math.cos(a); n.y=cy+ry*Math.sin(a);
    n.leaves.forEach((leaf,j)=>{
      const b=a+((j+.5)/n.leaves.length-.5)*4.8;
      leaf.x=n.x+w*.156*Math.cos(b); leaf.y=n.y+h*.166*Math.sin(b);
    });
  });
  if (portrait) nodes.forEach(n=>{ [n.x,n.y]=[n.y,n.x]; });
}

// Rank from sources to sinks. For cycles, fall back to the non-directional layout.
function flow(nodes, center, W, H) {
  const vertical=W<H;
  const [w,h]=vertical?[H,W]:[W,H];
  const waiting = new Map(nodes.map(n=>[n,n.prev.size]));
  const layers=[];
  let ready=nodes.filter(n=>!n.prev.size);
  while(ready.length){
    layers.push(ready);
    const next=[];
    for(const n of ready) for(const child of n.next){
      waiting.set(child,waiting.get(child)-1);
      if(!waiting.get(child)) next.push(child);
    }
    ready=next;
  }
  if(layers.flat().length!==nodes.length) return radial(nodes,center,W,H);
  const columns=layers.map(row=>Math.ceil(row.length/Math.max(6,Math.floor((h-46)/34))));
  const gap=(w-104)/(columns.reduce((a,b)=>a+b,0)+layers.length-2 || 1);
  // Arrange the busiest two sinks on opposite sides of their column.
  for (const row of layers) {
    row.sort((a,b)=>b.prev.size-a.prev.size || a.id-b.id);
    if(row.length>2) row.push(row.splice(1,1)[0]);
    row.forEach((n,i)=>n.order=(i+.5)/row.length);
  }
  for (const row of [...layers].reverse()) {
    for (const n of row) if(n.next.size) n.order=[...n.next].reduce((v,m)=>v+m.order,0)/n.next.size;
    row.sort((a,b)=>a.order-b.order);
  }
  let start=52;
  layers.forEach((row,k)=>{
    const cols=columns[k], rows=Math.ceil(row.length/cols);
    row.forEach((n,i)=>{
      n.x = layers.length===1 ? w/2 : start+(i%cols)*gap;
      n.y = h/2+(Math.floor(i/cols)-(rows-1)/2)*Math.min(103,(h-78)/Math.max(1,rows-1));
      if(n===center && row.length<6) n.y=h*.50;
      if (vertical) [n.x,n.y]=[n.y,n.x];
    });
    start+=(cols+1)*gap;
  });
}

function separate(nodes, W, H) {
  // Deterministic collision relaxation, keeping the central transaction anchored.
  for(let t=0;t<45;t++){
    for(let i=0;i<nodes.length;i++){
      const n=nodes[i];
      for(let j=0;j<i;j++){
        const m=nodes[j], dx=n.x-m.x || .1, dy=n.y-m.y || .1;
        const d=Math.hypot(dx,dy), space=n.r+m.r+(n.hop && m.hop ? (W<500?11:20) : 42);
        if (d>=space) continue;
        const delta=(space-d)/d*.52;
        if (n.hop) {n.x+=dx*delta;n.y+=dy*delta;}
        if (m.hop) {m.x-=dx*delta;m.y-=dy*delta;}
      }
      const gutter = W>600 && n.y>H-140 ? 68 : 18;
      n.x=clamp(n.x,18+n.r,W-gutter-n.r);
      n.y=clamp(n.y,14+n.r,H-14-n.r);
    }
  }
}

// Show identifiers for structurally important transactions where a label fits.
function labels(nodes, center, W, H) {
  const taken = nodes.map(n=>[n.x-n.r-4,n.y-n.r-4,n.x+n.r+4,n.y+n.r+4]);
  if(W>600) taken.push([W-60,H-132,W,H]);
  const output = [];
  const priorities = [...nodes].sort((a,b) => a.hop-b.hop || Number(!!b.marked)-Number(!!a.marked) || b.adj.size-a.adj.size || b.score-a.score);
  for(const n of priorities){
    if (output.length >= (W<500 ? 4 : 9)) break;
    if (!n.marked && n.hop===2 && nodes.length>12 && n.adj.size<=1) continue;
    const tx = n===center ? "TX "+n.id : String(n.id);
    const w=tx.length*(n===center?7.8:7.2)+14, h=n===center?25:21;
    const dy = n.y<center.y ? -1:1;
    const r=n.r+(n===center?12:5);
    for(const [x,y] of [[0,dy],[0,-dy],[1,0],[-1,0],[1,dy],[-1,dy]]){
      const a=n.x + x*(r+w/2), b=n.y+y*(r+h/2);
      if(a-w/2<3 || a+w/2>W-3 || b-h/2<2 || b+h/2>H-2) continue;
      if(taken.some(([l,t,u,v])=>a+w/2>l && a-w/2<u && b+h/2>t && b-h/2<v)) continue;
      taken.push([a-w/2-2,b-h/2-2,a+w/2+2,b+h/2+2]);
      output.push(`<g class="label ${n===center?'root-label':''}" data-for="${n.id}" transform="translate(${a} ${b})">
        <rect x="${-w/2}" y="${-h/2}" width="${w}" height="${h}" rx="5"/>
        <text text-anchor="middle" y="4">${tx}</text></g>`);
      break;
    }
  }
  return output.join("");
}

function drawEdge(e, mode) {
  const {a,b,marked}=e;
  const dx=b.x-a.x, dy=b.y-a.y, d=Math.hypot(dx,dy)||1;
  const angle=Math.atan2(dy,dx)*180/PI;
  const direct=!a.hop||!b.hop;
  const bend=Math.min(d*.115,mode==='flow'?25:15);
  const mx=(a.x+b.x)/2-dy/d*bend, my=(a.y+b.y)/2+dx/d*bend;
  const path=`M${a.x} ${a.y} Q${mx} ${my} ${b.x} ${b.y}`;
  const size=marked?1.35:direct?1.2:.91;
  return `<g class="edge ${direct?'direct':''} ${marked?'marked':''}">
    <path class="wire" d="${path}"/>
    <path class="tip" d="M-4 -4 5 0-4 4-2 0Z"
      transform="translate(${(mx+(a.x+b.x)/2)/2} ${(my+(a.y+b.y)/2)/2}) rotate(${angle}) scale(${size})"/>
    </g>`;
}

function drawNode(n) {
  const root = !n.hop;
  const r=n.r;
  const title=`İşlem ${n.id} · Skor ${fmt(n.score)} · ${n.hot?"Eşik üstü":"Eşik altında veya eşit"}`;
  const mark=root ? `<g transform="translate(-12 -12)" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${icons.tx}</g>` :
    n.hot ? `<path d="M0 -3.5 3.5 0 0 3.5-3.5 0Z" fill="#fff"/>` :
    r>=11 ? `<circle r="4.5" fill="none" stroke="#e2f4ff" stroke-width="1.5"/>` : "";
  return `<g data-id="${n.id}" class="node ${root?'root':''} ${n.hot?'hot':'cool'}" role="button" tabindex="0"
    aria-label="${title}" aria-pressed="${root}" transform="translate(${n.x} ${n.y})">
    <circle class="target" r="${Math.max(14,r+4)}" fill="transparent"/>
    <circle class="aura" r="${r+5}"/>
    ${root?`<circle class="orbit" r="${r+10}"/>`:""}
    <circle class="body" r="${r}"/>${mark}</g>`;
}

export default function ({parentElement,data,setTriggerValue}) {
  const root=parentElement.querySelector(".workspace");
  if(!root || !data) return;
  const $=s=>root.querySelector(s);
  const nodes=data.nodes.map(n=>({...n,hot:n.score>data.threshold,adj:new Set(),next:new Set(),prev:new Set()}));
  const byId=new Map(nodes.map(n=>[n.id,n]));
  const center=byId.get(data.focus);
  const edges=data.edges.map(e=>{
    const a=byId.get(e.source), b=byId.get(e.target);
    if(e.marked) {a.marked=true;b.marked=true;}
    a.adj.add(b); b.adj.add(a); a.next.add(b); b.prev.add(a);
    return {a,b,marked:e.marked};
  });
  let selected=center, mode=root.dataset.mode||'radial', z=1, x=0, y=0, W=0, H=0;
  root.innerHTML=`
    <section class="map" aria-label="Etkileşimli işlem haritası">
      <div class="bar">
        <div class="summary"><h2>Bağlantı haritası</h2>
          <span title="Haritada gösterilen işlemler / iki adımdaki tüm işlemler">${nodes.length} / ${integer(data.total)} işlem  ·  ${edges.length} bağlantı</span>
        </div>
        <div class="modes">
          <button type="button" data-act="radial" title="Ağ görünümü">${icon("network")}Ağ</button>
          <button type="button" data-act="flow" title="Akış görünümü">${icon("flow")}Akış</button>
        </div>
        ${control("expand","Tam ekran")}
      </div>
      <div class="stage">
        <svg class="canvas" aria-label="Bitcoin işlem ağı" role="group" tabindex="0">
          <g class="scene"></g>
        </svg>
        <div class="tooltip" hidden></div>
        <div class="pinned" aria-live="polite"></div>
        <div class="tools">${control("plus","Yakınlaştır")}${control("minus","Uzaklaştır")}${control("fit","Haritayı sığdır")}</div>
      </div>
      <footer><span><i class="dot red"></i>Eşik üstü</span><span><i class="dot blue"></i>Eşik altı veya eşit</span>
        <span>${icon("arrow")}BTC akışı</span>
        ${edges.some(e=>e.marked)?'<span class="gold">↗ GNNExplainer</span>':''}
        <span class="pct">100%</span>
      </footer>
    </section>
    <aside aria-label="İşlem profili"></aside>`;
  const stage=$(".stage"), canvas=$(".canvas"), scene=$(".scene"), tip=$(".tooltip"), side=$("aside");
  let nodeEls=[],edgeEls=[],labelEls=[];
  function transform(){
    scene.setAttribute("transform",`translate(${x} ${y}) scale(${z})`);
    $(".pct").textContent="%"+Math.round(z*100);
  }
  function fit(){x=0;y=0;z=1;transform();}
  function zoom(amount,cx=W/2,cy=H/2){
    const scale=clamp(z*amount,.5,4);
    x=cx-(cx-x)*scale/z; y=cy-(cy-y)*scale/z; z=scale; transform();
  }
  function draw(){
    W=stage.clientWidth; H=stage.clientHeight-(W<=600 ? 53:0);
    if(W<=0 || H<=0) return;
    const small=W<550;
    for(const n of nodes){
      const radius=n.hop===0?22:n.hop===1?Math.min(17,10+Math.sqrt(n.adj.size)*1.3):7.4;
      n.r=radius*(small ? .8:1);
    }
    (mode==="flow"?flow:radial)(nodes,center,W,H);
    separate(nodes,W,H);
    scene.innerHTML=edges.map(e=>drawEdge(e,mode)).join("")+
      nodes.map(drawNode).join("")+labels(nodes,center,W,H);
    nodeEls=[...scene.querySelectorAll(".node")];
    edgeEls=[...scene.querySelectorAll(".edge")];
    labelEls=[...scene.querySelectorAll(".label")];
    for(const name of ["radial","flow"]) $(`[data-act="${name}"]`).setAttribute("aria-pressed",String(mode===name));
    tip.hidden=true;fit();highlight();
  }
  function highlight(hovered){
    const active=hovered || (selected===center?null:selected);
    const path=new Set([center, active]);
    if(active?.hop===2) for(const n of active.adj) if(center.adj.has(n)) path.add(n);
    const dim=n=>!!active && !path.has(n) && !active.adj.has(n);
    nodeEls.forEach((el,i)=>{
      const n=nodes[i];
      el.classList.toggle("dim",dim(n));el.classList.toggle("inspect",n===hovered || n===selected && n!==center);
      el.setAttribute("aria-pressed",String(n===selected));
    });
    labelEls.forEach(el=>el.classList.toggle("dim",dim(byId.get(+el.dataset.for))));
    edgeEls.forEach((el,i)=>{
      const {a,b}=edges[i];
      const lit=active && (a===active || b===active || path.has(a)&&path.has(b));
      el.classList.toggle("lit",Boolean(lit));el.classList.toggle("dim",!!active&&!lit);
    });
  }
  function profile(){
    const n=selected, primary=n===center;
    const neighbors=[...n.adj].sort((a,b)=>b.score-a.score);
    const color=n.hot?"red":"blue";
    $(".pinned").innerHTML = primary ? "" :
      `<b>TX ${n.id}</b><span>Skor ${fmt(n.score)}</span><button data-act="back" aria-label="Seçimi kaldır">${icon("back")}</button>`;
    side.innerHTML=`
      <div class="profile-heading"><h2>İşlem profili</h2><span>Dönem ${data.period}</span></div>
      <div class="txid" aria-live="polite"><b>TX ${n.id}</b>${control("copy","İşlem kimliğini kopyala")}
        <span class="type">${primary?"Merkez":n.hop+" adım"}</span></div>
      <div class="risk ${color}">
        <div><span>Risk skoru</span><strong>${fmt(n.score)}</strong></div>
        <div class="flag">${n.hot?icon('warning',15):icon('check',15)}${n.hot?"Eşik üstü":"Eşik aşılmadı"}</div>
      </div>
      <div class="meter"><div style="width:${100*n.score}%;" class="${color}"></div><i style="left:${data.threshold*100}%"></i></div>
      <div class="scale"><span>0</span><span>Eşik ${fmt(data.threshold,2)}</span><span>1</span></div>
      <div class="facts">
        <div><span>${icon("in")}Gelen</span><b>${integer(n.inbound)}</b></div>
        <div><span>${icon("out")}Giden</span><b>${integer(n.outbound)}</b></div>
      </div>
      <div class="pattern">${icon("branch")} ${n.pattern}</div>
      ${primary?`<div class="totals">İki adımda <b>${integer(data.total)}</b> işlem · <b>${integer(data.alerts)}</b> eşik üstü</div>`:
        `<div class="actions"><button data-act="back">${icon("back")}Merkeze dön</button>
        ${n.hot?`<button data-act="refocus" title="İşlem, açıklama ve rapor odağını değiştir">${icon('fit')}Merkeze al</button>`:""}</div>`}
      <div class="neighbors"><h3>Haritadaki komşular</h3><span>${neighbors.length}</span></div>
      <div class="list">${neighbors.map(m=>`
        <button class="row ${m.hot?'red':'blue'}" data-tx="${m.id}" aria-label="${m.id} numaralı işlemi incele">
          <i class="dot"></i><span>${m.id}</span><em><i style="width:${100*m.score}%"></i></em>
          <b>${fmt(m.score)}</b>${icon("right",15)}</button>`).join("")||'<small>Görünür komşu yok.</small>'}</div>`;
  }
  function choose(n){
    selected=n; tip.hidden=true; profile();highlight();
    // Keep a transaction selected from the list within the panned viewport.
    if (n.x*z+x<24 || n.x*z+x>W-24 || n.y*z+y<24 || n.y*z+y>H-24) fit();
  }
  function preview(el){
    if(!el){tip.hidden=true;highlight();return;}
    const n=byId.get(Number(el.dataset.id||el.dataset.tx));
    highlight(n);
    if(!el.dataset.id) return;
    tip.innerHTML=`<b>TX ${n.id}</b><span>Skor ${fmt(n.score)} · ${n.hop} adım</span><span>${n.inbound} gelen · ${n.outbound} giden</span>`;
    tip.hidden=false;
    const sx=n.x*z+x,sy=n.y*z+y;
    tip.style.left=clamp(sx-76,6,W-tip.offsetWidth-6)+"px";
    tip.style.top=(sy<125?sy+n.r*z+10:sy-n.r*z-tip.offsetHeight-10)+"px";
  }
  let dragging=null, moved=false;
  const signals=new AbortController();
  const listen=(target,event,handler,options={})=>target.addEventListener(event,handler,{...options,signal:signals.signal});
  const target=e=>e.target.closest("[data-id],[data-tx]");
  listen(root,"pointerover",e=>{ if(!dragging && e.pointerType!=="touch" && target(e)) preview(target(e)); });
  listen(root,"pointerout",e=>{ if(target(e) && !target(e).contains(e.relatedTarget)) preview(null); });
  listen(root,"focusin",e=>{ if(target(e)?.matches(":focus-visible")) preview(target(e)); });
  listen(root,"focusout",()=>preview(null));
  listen(canvas,"pointerdown",e=>{
    if(e.button!==0 || !e.isPrimary) return;
    dragging={id:e.pointerId,sx:e.clientX,sy:e.clientY,x,y};moved=false;
  });
  listen(canvas,"pointermove",e=>{
    if(dragging?.id!==e.pointerId) return;
    const dx=e.clientX-dragging.sx, dy=e.clientY-dragging.sy;
    if(!moved && Math.hypot(dx,dy)<5) return;
    if(!moved) {canvas.setPointerCapture(e.pointerId);preview(null);}
    moved=true;x=dragging.x+dx;y=dragging.y+dy;transform();
  });
  for(const name of ["pointerup","pointercancel"]) listen(window,name,e=>{
    if(dragging?.id===e.pointerId) dragging=null;
  });
  listen(canvas,"wheel",e=>{
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const bounds=canvas.getBoundingClientRect();
    zoom(Math.exp(-e.deltaY*.004),e.clientX-bounds.left,e.clientY-bounds.top);
    preview(null);
  },{passive:false});
  listen(canvas,"keydown",e=>{
    const el=target(e);
    if((e.key==="Enter" || e.key===" ") && el){e.preventDefault();choose(byId.get(+el.dataset.id));return;}
    if(e.key==="Escape") {choose(center);return;}
    if(!["ArrowUp","ArrowRight","ArrowLeft","ArrowDown","+","-","0"].includes(e.key)) return;
    e.preventDefault();
    if(e.key==="+") zoom(1.25);
    if(e.key==="-") zoom(.8);
    if(e.key==="0") fit();
    if(e.key==="ArrowUp") y+=40;
    if(e.key==="ArrowDown") y-=40;
    if(e.key==="ArrowLeft") x+=40;
    if(e.key==="ArrowRight") x-=40;
    transform();preview(null);
  });
  listen(root,"click",async e=>{
    if(moved && canvas.contains(e.target)){moved=false;return;}
    const el=target(e);
    if(el){
      choose(byId.get(Number(el.dataset.tx||el.dataset.id)));
      if(el.dataset.tx && e.detail===0) side.querySelector('[data-act="copy"]').focus();
      return;
    }
    const btn=e.target.closest("button");
    if(!btn){if(canvas.contains(e.target)) choose(center);return;}
    switch(btn.dataset.act){
      case "flow": case "radial": mode=btn.dataset.act;root.dataset.mode=mode;draw();break;
      case "plus": zoom(1.25);break;
      case "minus": zoom(.8);break;
      case "fit": fit();break;
      case "back": choose(center);break;
      case "refocus": if(selected.hot) setTriggerValue("refocus",selected.id);break;
      case "expand":
        if(document.fullscreenElement) await document.exitFullscreen();
        else if(root.requestFullscreen && document.fullscreenEnabled) await root.requestFullscreen();
        else {root.classList.toggle("large");syncSize();}
        break;
      case "copy":
        try {await navigator.clipboard.writeText(String(selected.id));btn.innerHTML=icon("check");btn.title="Kopyalandı";}
        catch {btn.title="Kopyalamak için işlem numarasını seçin";btn.textContent="!";}
        break;
    }
  });
  function syncSize(){
    const full=!!document.fullscreenElement || root.classList.contains("large");
    const btn=$('[data-act="expand"]');
    btn.title=full?"Küçült":"Tam ekran";btn.setAttribute('aria-label',btn.title);
    btn.innerHTML=icon(full?"less":"expand");
  }
  listen(document,"fullscreenchange",syncSize);
  profile();draw();
  const observer=new ResizeObserver(()=>{
    if(stage.clientWidth!==W || stage.clientHeight-(stage.clientWidth<=600?53:0)!==H) draw();
  });
  observer.observe(stage);
  return ()=>{observer.disconnect();signals.abort();};
}
