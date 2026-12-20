// Progressive enhancement for the bilingual article. No network calls.
(() => {
  'use strict';
  if(typeof document==='undefined'){
    if(typeof module!=='undefined')module.exports=Object.assign(alignmentRenderer,{familyOverlay,familyDelay});
    return;
  }
  const stories = Array.from(document.querySelectorAll('article.ng-story'));
  const previews = document.querySelectorAll('.home-orbit');
  if (!stories.length && !previews.length) return;
  const offline = stories.length > 1;
  const make = (tag, cls, label) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (label !== undefined) el.textContent = label;
    return el;
  };
  const button = (label, hint, fn) => {
    const b = make('button', '', label);
    b.type = 'button';
    if (hint) b.setAttribute('aria-label', hint);
    b.addEventListener('click', fn);
    return b;
  };
  // Each slot holds the independently replayed scalar followed by the five
  // observed radii. A missing cell has no scalar to draw. Keep its index.
  function orbit(root,t,preview=false) {
    const host=root.querySelector('.ng-orbit');
    if (!host) return;
    let raw;
    try { raw=JSON.parse(host.dataset.slots) } catch { return }
    const names=['E2B','E4B','12B','26B-A4B','31B'];
    const counts=[175,210,192,150,240];
    const lens=[175,210,192,210,240];
    if (!Array.isArray(raw) || raw.length!==240) return;
    const view=make('div','ng-motion');
    const surface=make('canvas','ng-sky');
    const ctx=surface.getContext('2d');
    if (!ctx) return;
    surface.setAttribute('aria-hidden','true');
    const top=make('div','ng-orbit-head');
    const legend=make('span','',t('距单位球面不超过 0.05%','Within 0.05% of unit radius'));
    const target=make('span','ng-band','|r − 1| ≤ 0.0005');
    top.append(legend,target);
    const tabs=make('div','ng-models');
    tabs.setAttribute('role','group');
    tabs.setAttribute('aria-label',t('切换图中模型','Model shown in the plot'));
    const ctl=make('div','ng-orbit-controls');
    const slider=make('input','ng-sweep');
    slider.type='range'; slider.min='0'; slider.max=String(raw.length); slider.step='1';
    slider.setAttribute('aria-label',t('已应用多少个随机序号','Number of sequence positions applied'));
    const note=make('span','ng-sr');
    note.setAttribute('role','status');
    note.setAttribute('aria-live','polite');
    const reduced=matchMedia('(prefers-reduced-motion: reduce)');
    const tau=2*Math.PI;
    const data=names.map((name,j)=>{
      const pts=[];
      const inside=[0];
      for (const [i,r] of raw.entries()) {
        const a=r[j+1];
        if (a!==null) {
          const b=a/r[0], q=1-2*(pts.length+.5)/counts[j];
          pts.push({i,a,b,q,dist:Math.sqrt(1-q*q),lon:pts.length*Math.PI*(3-Math.sqrt(5))});
        }
      }
      inside[0]=pts.filter(p=>Math.abs(p.a-1)<=.0005).length;
      for (const r of raw) {
        const a=r[j+1];
        const add=a===null?0:Number(Math.abs(a/r[0]-1)<=.0005)-Number(Math.abs(a-1)<=.0005);
        inside.push(inside[inside.length-1]+add);
      }
      return {name,pts,inside};
    });
    if (data.some((g,j)=>g.pts.length!==counts[j]||g.inside.at(-1)!==counts[j])) return;
    const start=1600, sweep=8250, end=start+sweep, period=end+3500;
    let index=4, elapsed=reduced.matches?end:0, running=!reduced.matches;
    let spinning=0, request=0, last=0, seen=false, pixels=1, w=0, h=0, compact=false;
    let current=-1, dirty=true;
    let palette={};
    const labelKey=t('序号','Index');
    const before=t('Gemma 4 发布版','Gemma 4 Release');
    const after='nGemma';
    const pause=button('','',()=>{
      if (!running && elapsed>=end) elapsed=0;
      running=!running; update();
    });
    pause.className='ng-play';
    const scrubTo=n=>{
      elapsed=start+sweep*n/raw.length;
      running=false;
      update();
    };
    const home=button(before,t('查看 Gemma 4 发布版','Show Gemma 4 Release'),()=>scrubTo(0));
    const finish=button(after,t('查看 nGemma','Show nGemma'),()=>scrubTo(raw.length));
    home.className=finish.className='ng-stop';
    slider.addEventListener('input',()=>scrubTo(slider.valueAsNumber));
    slider.addEventListener('change',announce);
    ctl.append(pause,home,slider,finish);
    const buttons=data.map((d,j)=>{
      const b=button('',d.name,()=>{
        index=j;
        update();
      });
      b.className='ng-select';
      const name=make('span','ng-model-name',d.name);
      const state=make('span','ng-model-count');
      const n=make('span','ng-current');
      state.append(n,make('span','ng-total',' / '+counts[j]));
      b.append(name,state);
      tabs.append(b);
      return {b,n};
    });
    const limit=n=>Math.max(0,Math.min(1,n));
    const position=()=>limit((elapsed-start)/sweep)*raw.length;
    function announce(){
      if (root.hidden) return;
      const n=Math.floor(position()+1e-7), d=data[index];
      note.textContent=d.name+' · '+d.inside[n]+' / '+counts[index]+' '+legend.textContent;
    }
    function readColors(){
      const style=getComputedStyle(host);
      const val=n=>style.getPropertyValue('--ng-'+n).trim();
      palette={ink:val('ink'),muted:val('muted'),paper:val('paper'),teal:val('accent'),
        warm:val('warm'),line:val('orbit-line'),tint:val('orbit-tint')};
    }
    function fit() {
      const width=surface.getBoundingClientRect().width;
      if (width<20 || root.hidden) return;
      readColors();
      w=width;compact=!preview&&w<500;
      h=preview?Math.round(w/2.05):compact?Math.round(Math.min(254,w*.8)+137):Math.round(w*.421);
      pixels=Math.min(2.5,window.devicePixelRatio||1);
      surface.style.height=h+'px';
      surface.width=Math.round(w*pixels);surface.height=Math.round(h*pixels);
      dirty=true;draw();
    }
    const line=(x,y,u,v,c,weight=1,a=1)=>{
      ctx.globalAlpha=a;ctx.strokeStyle=c;ctx.lineWidth=weight;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke();
    };
    const dot=(x,y,r,c,a=1)=>{
      ctx.globalAlpha=a;ctx.fillStyle=c;ctx.beginPath();ctx.arc(x,y,r,0,tau);ctx.fill();
    };
    const print=(str,x,y,c,align='left',size=12,weight=450)=>{
      ctx.globalAlpha=1;ctx.font=weight+' '+size+'px -apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,"PingFang SC",sans-serif';
      ctx.fillStyle=c;ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillText(str,x,y);
    };
    function globe(pts) {
      const diameter=compact?h-137:h;
      const R=diameter*(preview ? .318 : .336);
      const cx=preview?w*.24:compact?w/2:w*.228;
      const cy=diameter*.498;
      const angle=spinning+.5;
      const tilt=.32, cs=Math.cos(tilt), sn=Math.sin(tilt);
      const colors=palette;
      // A gently tilted, orthographic sphere. The longitude is a display
      // coordinate only. Every measured point slides along its own radius.
      ctx.save();ctx.translate(cx,cy);ctx.rotate(-.30);
      const sphere=(x,y,z)=>[R*x,R*(y*cs+z*sn),z*cs-y*sn];
      const mesh=(front)=>{
        ctx.globalAlpha=front ? .43:.20;
        ctx.strokeStyle=colors.line;ctx.lineWidth=front ? .85:.7;
        ctx.beginPath();
        const curve=fn=>{
          let move=true;
          for(let i=0;i<=80;i++){
            const [x,y,z]=fn(i/80);
            if ((z>=0)!==front && Math.abs(z)>.04) {move=true;continue}
            if(move)ctx.moveTo(x,y);else ctx.lineTo(x,y);
            move=false;
          }
        };
        for (let k=-3;k<=3;k++){
          const y=Math.sin(k*Math.PI/9),a=Math.sqrt(1-y*y);
          curve(v=>sphere(a*Math.cos(tau*v),y,a*Math.sin(tau*v)));
        }
        for(let i=0;i<6;i++){
          const p=angle+Math.PI*i/6;
          curve(v=>sphere(Math.cos(p)*Math.cos(tau*v),Math.sin(tau*v),Math.sin(p)*Math.cos(tau*v)));
        }
        ctx.stroke();
      };
      const marks=pts.map(v=>{
        const [x,y,z]=sphere(v.dist*Math.cos(v.lon+angle),v.q,v.dist*Math.sin(v.lon+angle));
        return {x,y,z,r:1+7*(v.r-1),c:v.c};
      }).sort((a,b)=>a.z-b.z);
      const layer=front=>{
        for(const m of marks){
          if ((m.z>=0)!==front) continue;
          const {x,y,z,r,c}=m;
          if(Math.abs(r-1)>.005)line(x,y,x*r,y*r,c,front?1.25:1,front ? .58:.29);
          const radius=R*(.025+.009*z)+.38;
          dot(x*r,y*r,radius+(front ? .6:.28),colors.paper,front ? .97:.56);
          dot(x*r,y*r,radius,c,front ? .87+.13*z:.46+.16*z);
        }
      };
      dot(0,0,R,colors.tint,.61);
      mesh(false);layer(false);mesh(true);
      ctx.strokeStyle=colors.line;ctx.lineWidth=1.15;ctx.globalAlpha=.76;
      ctx.beginPath();ctx.arc(0,0,R,0,tau);ctx.stroke();
      layer(true);
      ctx.restore();
    }
    function strip(pts,phase) {
      const small=w<630;
      const left=preview?w*.47+31:compact?43:w*.513+26,right=w-(preview?8:compact?12:18);
      const top=compact?h-110:h*.23,bottom=compact?h-27:h*.80;
      const mid=(top+bottom)/2;
      const tickSize=small?11:12;
      const n=lens[index];
      const x=i=>left+i*(right-left)/(n-1);
      const y=r=>mid-(r-1)*(bottom-top)/.10;
      const c=palette;
      const tip=Math.min(n,Math.floor(phase));
      if(preview){
        print('Gemma 4 31B',left,top-16,c.ink,'left',w<360?10:12,600);
        if(w>=346)print(data[index].inside[tip]+' / '+n,right,top-16,c.teal,'right',w<390?10:12,550);
      }
      const guideY=compact?top-20:top-30;
      if(!preview){
        print(t('矩阵半径','Matrix radius'),left,guideY,c.ink,'left',small?11:13,600);
        const seriesName=names[index]+'  ·  ';
        const stateLabel=tip===0?before:tip===n?after:'#'+(tip-1);
        const fullLabel=seriesName+stateLabel;
        ctx.save();
        ctx.font='500 '+tickSize+'px sans-serif';
        const narrow=ctx.measureText(fullLabel).width+ctx.measureText(t('矩阵半径','Matrix radius')).width+24>right-left;
        ctx.restore();
        print(narrow?stateLabel:fullLabel,right,guideY,c.muted,'right',tickSize,500);
      }
      for (const v of [.95,1,1.05]) {
        if (v!==1)ctx.setLineDash([3,3]);
        line(left,y(v),right,y(v),v===1?c.teal:c.line,v===1?1.2:.8,.64);
        ctx.setLineDash([]);
        print(v.toFixed(2),left-7,y(v),v===1?c.teal:c.muted,'right',tickSize,500);
      }
      if (tip>0 && tip<n) {
        const p=x(tip-.5);
        line(p,top-5,p,bottom+4,c.teal,1,.57);
      }
      const radius=preview?Math.min(1.7,Math.max(1.1,w/296)):small?1.75:2.15;
      for (const v of pts){
        const px=x(v.i);
        if(v.u>0)dot(px,y(v.a),radius*.86,c.muted,.25*v.u);
        if(v.u>0&&v.u<1)line(px,y(v.a),px,y(v.r),c.teal,.9,.38);
        dot(px,y(v.r),v.u===1?radius*.90:radius,v.c,v.u===1?.90:.86);
      }
      if(preview){
        print(tip===0?before:tip===n?after:'Index '+(tip-1), (left+right)/2,bottom+16,c.muted,'center',11,500);
        return;
      }
      print('0',left,bottom+17,c.muted,'center',tickSize);
      print(labelKey,(left+right)/2,bottom+17,c.muted,'center',tickSize);
      print(String(n-1),right,bottom+17,c.muted,'right',tickSize);
    }
    function draw(){
      const pos=position();
      const n=Math.floor(pos+1e-7);
      if(n!==current||dirty){
        current=n;
        slider.value=String(n);
        slider.setAttribute('aria-valuetext',n===0?before:n===raw.length?after:n+' / '+raw.length);
        let count=0;
        buttons.forEach(({b,n:label},j)=>{
          const hits=data[j].inside[n];
          count+=hits;
          const number=String(hits);
          if (label.textContent!==number || dirty) {
            label.textContent=number;
            b.setAttribute('aria-label',data[j].name+' · '+hits+' / '+counts[j]);
          }
          if(dirty)b.setAttribute('aria-pressed',String(j===index));
        });
        host.dataset.within=String(count);
        home.dataset.active=String(n===0);
        finish.dataset.active=String(n===raw.length);
      }
      if (!w||!h||root.hidden) return;
      dirty=false;
      ctx.setTransform(pixels,0,0,pixels,0,0);
      ctx.clearRect(0,0,w,h);
      // The discrete counters always use completed endpoints. Interpolation is
      // display-only. A paused or scrubbed frame is an exact data snapshot.
      const points=data[index].pts.map(p=>{
        const blend=running&&pos!==0&&pos!==raw.length?limit(1-(p.i+1-pos)/Math.min(10,p.i+1)):Number(p.i<n);
        const u=blend*blend*(3-2*blend);
        return {...p,u,r:p.a+(p.b-p.a)*u,c:u>.5?palette.teal:palette.warm};
      });
      globe(points);strip(points,pos);
    }
    function tick(now){
      request=0;
      if(!running||!seen||root.hidden||document.hidden)return;
      if(!last)last=now;
      const ms=now-last;
      if(ms>=32){
        elapsed=(elapsed+Math.min(ms,95))%period;
        spinning+=Math.min(ms,95)*.00013;
        last=now;
        draw();
      }
      request=requestAnimationFrame(tick);
    }
    function sync(){
      if(request)cancelAnimationFrame(request);
      request=0;last=0;
      if(running&&seen&&!root.hidden&&!document.hidden) request=requestAnimationFrame(tick);
    }
    function update(notify=true){
      dirty=true;
      pause.dataset.active=String(running);
      pause.setAttribute('aria-label',running?t('暂停动画','Pause animation'):elapsed>=end?t('重播动画','Replay animation'):t('播放动画','Play animation'));
      pause.title=pause.getAttribute('aria-label');
      draw();sync();
      if(notify)announce();
    }
    if(preview){
      view.append(surface);
      root.append(pause);
    } else view.append(top,tabs,surface,ctl,note);
    host.append(view);host.classList.add('is-live');
    fit();update(false);
    if ('ResizeObserver' in window) new ResizeObserver(entries=>{
      if(Math.abs(entries[0].contentRect.width-w)>.4)fit();
    }).observe(surface);
    window.addEventListener('resize',fit,{passive:true});
    document.addEventListener('visibilitychange',sync);
    const light=new MutationObserver(()=>{if(!root.hidden){readColors();draw()}});
    light.observe(document.documentElement,{attributes:true,attributeFilter:['data-theme','class']});
    new MutationObserver(()=>{if(!root.hidden)fit();sync()}).observe(root,{attributes:true,attributeFilter:['hidden']});
    reduced.addEventListener?.('change',event=>{if(event.matches){running=false;elapsed=end;update(false)}});
    if('IntersectionObserver' in window){
      new IntersectionObserver(entries=>{
        seen=entries[0].isIntersecting&&entries[0].intersectionRatio>=.15;
        if(seen)fit();
        sync();
      },{threshold:[0,.15]}).observe(host);
    } else {seen=true;sync()}
  }

  function citation(root,t) {
    const cite=root.querySelector('.ng-citation');
    if(!cite) return;
    const code=cite.querySelector('pre code');
    const line=cite.querySelector('.ng-copyline');
    if (!line||!code) return;
    const ready=t('复制 BibTeX','Copy BibTeX');
    const status=make('span','ng-copy-status');
    status.setAttribute('role','status');
    let reset;
    const copy=button(ready,'',async()=>{
      clearTimeout(reset);
      const source=code.textContent.trim()+'\n';
      try {
        await navigator.clipboard.writeText(source);
        copy.textContent=t('已复制','Copied');
        status.textContent=t('BibTeX 已复制','BibTeX copied');
        status.classList.add('ng-sr');
      } catch {
        const selection=window.getSelection(), range=document.createRange();
        range.selectNodeContents(code);
        selection.removeAllRanges();selection.addRange(range);
        status.classList.remove('ng-sr');
        status.textContent=t('已选中，按 ⌘C 或 Ctrl+C 复制。','Selected. Press ⌘C or Ctrl+C.');
      }
      reset=setTimeout(()=>{copy.textContent=ready;status.textContent=''},4200);
    });
    copy.className='ng-copy';
    line.append(status,copy);
  }

  // Figure 7 uses discrete, independently seeded draws. Never interpolate u,
  // a layer ID or a weight between two samples. Both exports use this geometry.
  function familyOverlay(row, dark=false) {
    const [slot,u,o,q,d]=row;
    const x=200+27.2*(slot-83), y=r=>105+328*(1-r);
    const ink=dark?'#e9f1f1':'#172a36', paper=dark?'#222c30':'#fbfaf6';
    const teal=dark?'#7bdcc9':'#027468', blue=dark?'#a2c1ff':'#385b99', rust=dark?'#ff9c7f':'#ae4323';
    const out=[];
    const add=(tag,attrs,label)=>out.push({tag,attrs,label});
    const txt=(cx,cy,label,fill,anchor='start',size=17)=>{
      add('text',{x:cx,y:cy,fill,'text-anchor':anchor,'font-weight':650,'font-size':size,
        'font-family':'Helvetica Neue,Arial,PingFang SC,sans-serif'},String(label));
    };
    add('rect',{x:x-12.5,y:95,width:25,height:185,rx:5,fill:teal,opacity:.1});
    add('line',{x1:x,x2:x,y1:97,y2:283,stroke:ink,'stroke-width':1.45,opacity:.56,'stroke-dasharray':'3 4'});
    const lo=y(o[3]), hi=y(d[3]);
    if (lo-hi<18) {
      add('ellipse',{cx:x,cy:(lo+hi)/2,rx:10.2,ry:9.8+(lo-hi)/2,stroke:ink,'stroke-width':1.8,fill:'none'});
    } else {
      for (const [cy,c] of [[lo,teal],[hi,rust]]) {
        add('circle',{cx:x,cy,r:9.2,fill:'none',stroke:paper,'stroke-width':4.6});
        add('circle',{cx:x,cy,r:9.2,fill:'none',stroke:c,'stroke-width':2.35});
      }
    }
    txt(760,41,'t = '+slot+'     u = '+u.toFixed(6),ink,'end',17);
    txt(27,172,'= '+d[1],rust);
    txt(27,256,'= '+o[1],teal);
    for (const [cy,value,color] of [[302,slot,ink],[334,o[0],teal],[369,q[0],blue],[404,d[0],rust]]) {
      add('rect',{x:x-12.55,y:cy-14,width:25.1,height:28,rx:3.5,fill:color});
      txt(x,cy+5.3,value,paper,'middle',cy===302?13.3:15.5);
    }
    return out;
  }
  function familyDelay(slot) {
    return slot===83?2600:slot===103?1800:slot===105?2500:1050;
  }
  // Read the shared sequence by position. The observations are stored separately
  // from the raw BF16 multiplier and the moment-based estimate of the radius.
  function familyReplay(root,t) {
    const fig=root.querySelector('.ng-family');
    const image=fig?.querySelector('img');
    if (!image) return;
    let rows;
    try {rows=JSON.parse(fig.dataset.replay)} catch {return}
    if (!Array.isArray(rows)||rows.length!==23||!rows.every((r,j)=>r[0]===83+j&&r.length===5)) return;
    const frame=make('span','ng-replay-frame');
    const ns='http://www.w3.org/2000/svg';
    const marker=document.createElementNS(ns,'svg');
    marker.classList.add('ng-replay-marker');
    marker.setAttribute('viewBox','0 0 840 448');
    marker.setAttribute('focusable','false');
    marker.setAttribute('aria-hidden','true');
    image.replaceWith(frame);
    frame.append(image,marker);
    const pane=make('div','ng-replay-panel');
    const bar=make('div','ng-replay-bar');
    const slider=make('input');
    slider.type='range'; slider.min='83'; slider.max='105'; slider.step='1'; slider.value='83';
    slider.setAttribute('aria-label',t('随机数序号 t','Draw index t'));
    const tag=make('span','ng-replay-index');
    const draw=make('span','ng-replay-draw');
    const reduced=window.matchMedia('(prefers-reduced-motion: reduce)');
    const dialog=root.querySelector('dialog.ng-lightbox');
    let visible=!('IntersectionObserver' in window), playing=!reduced.matches&&'IntersectionObserver' in window, timer=null;
    const zoomed=()=>dialog?.open;
    const running=()=>playing&&visible&&!root.hidden&&!document.hidden&&!zoomed();
    function schedule(){
      clearTimeout(timer);
      if (!running()) return;
      const slot=Number(slider.value);
      if (slot===105) {playing=false; paintButton();return}
      timer=setTimeout(()=>{
        if (!running()) return;
        slider.value=String(slot+1);
        if (slot+1===105) playing=false;
        render(); schedule();
      },familyDelay(slot));
    }
    const go=pos=>{playing=false;slider.value=String(pos);render();schedule()};
    const play=button('','',()=>{
      if (!playing && Number(slider.value)===105) slider.value='83';
      playing=!playing;
      render();schedule();
    });
    play.className='ng-replay-play';
    function paintButton(){
      const end=Number(slider.value)===105;
      const title=playing?t('暂停','Pause'):end?t('重播','Replay'):t('播放','Play');
      play.title=title;
      play.textContent=(playing?'Ⅱ ':end?'↻ ':'▶ ')+title;
      play.setAttribute('aria-label',title+t('逐列动画',' column animation'));
      play.dataset.playing=String(playing);
    }
    const edge=button('→',t('下一个序号','Next draw'),()=>go(Number(slider.value)===105?83:Number(slider.value)+1));
    const first=button('←',t('上一个序号','Previous draw'),()=>go(Number(slider.value)===83?105:Number(slider.value)-1));
    bar.append(play,tag,draw,slider,first,edge);
    const grid=make('div','ng-replay-grid');
    grid.setAttribute('role','table');
    grid.setAttribute('aria-label',t('三个模块的序号、倍率和实测半径','Index, multiplier and measured radius for each projection'));
    const makeRow=(labels,heading=false)=>{
      const line=make('div','ng-replay-row');
      line.setAttribute('role','row');
      const cells=labels.map((s,i)=>{
        const cell=make('span','',s);
        cell.setAttribute('role',heading?'columnheader':i?'cell':'rowheader');
        line.append(cell);
        return cell;
      });
      grid.append(line);
      return cells;
    };
    makeRow([t('模型与投影','Projection'),t('起点 + 偏移','Start + offset'),t('倍率 s','Multiplier'),t('实测半径','Measured r')],true);
    const items=['1B O','4B Q','E4B D'].map(()=>makeRow(['','','','']));
    function render(){
      const j=Number(slider.value)-83, [slot,u,...values]=rows[j];
      tag.textContent='t = '+slot;
      draw.textContent='u = '+u.toFixed(6);
      paintButton();
      const dark=document.documentElement.dataset.theme==='dark';
      marker.replaceChildren(...familyOverlay(rows[j],dark).map(({tag,attrs,label})=>{
        const el=document.createElementNS(ns,tag);
        for (const [name,value] of Object.entries(attrs))el.setAttribute(name,value);
        if(label!==undefined)el.textContent=label;
        return el;
      }));
      frame.dataset.slot=slot;
      slider.setAttribute('aria-valuetext',tag.textContent+', '+draw.textContent);
      values.forEach(([layer,s,r,y],i)=>{
        const name=['1B O','4B Q','3n E4B D'][i];
        const start=[80,83,72][i];
        const values=[name+' · L'+layer,start+' + '+(slot-start),String(s),y.toFixed(6)];
        items[i].forEach((c,col)=>{c.textContent=values[col]});
      });
    }
    slider.addEventListener('input',()=>go(slider.value));
    slider.addEventListener('pointerdown',()=>go(slider.value));
    slider.addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight','Home','End','PageUp','PageDown'].includes(e.key))go(slider.value)});
    pane.append(bar,grid);
    fig.querySelector('figcaption').before(pane);
    render();
    document.addEventListener('visibilitychange',schedule);
    new MutationObserver(schedule).observe(root,{attributes:true,attributeFilter:['hidden']});
    new MutationObserver(render).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
    if(dialog)new MutationObserver(schedule).observe(dialog,{attributes:true,attributeFilter:['open']});
    reduced.addEventListener?.('change',e=>{if(e.matches)go(slider.value)});
    if('IntersectionObserver' in window) new IntersectionObserver(entries=>{
      const e=entries[entries.length-1];
      visible=e.isIntersecting&&e.intersectionRatio>=.42;
      schedule();
    },{threshold:[0,.42]}).observe(frame);
  }
  function zoom(root, t) {
    if (!('HTMLDialogElement' in window)) return;
    const dialog = make('dialog','ng-lightbox');
    dialog.setAttribute('aria-label',t('放大图表','Enlarged figure'));
    const close = button(t('关闭 ×','Close ×'),'',() => dialog.close());
    close.className = 'ng-close';
    const viewport = make('div','ng-enlarged');
    dialog.append(close,viewport);
    dialog.addEventListener('click',e => {if (e.target === dialog) dialog.close()});
    root.append(dialog);
    root.querySelectorAll('.ng-fig img').forEach(img => {
      const open = button('', t('放大图表。','Enlarge figure. ') + img.alt, () => {
        const large = img.cloneNode(false);
        large.removeAttribute('loading');
        const selected=img.closest('.ng-replay-frame');
        const snapshot=selected?.cloneNode(true);
        if(snapshot)snapshot.querySelector('img').replaceWith(large);
        viewport.replaceChildren(snapshot||large);
        dialog.showModal();
        viewport.scrollLeft=selected?(200+27.2*(Number(selected.dataset.slot)-83))*snapshot.offsetWidth/840-viewport.clientWidth/2:0;
        dialog.scrollTop = 0;
      });
      open.className = 'ng-zoom';
      img.replaceWith(open);
      open.append(img);
      const mobile = make('span','ng-enlarge-label',t('放大查看 ↗','Enlarge ↗'));
      mobile.setAttribute('aria-hidden','true');
      open.append(mobile);
    });
  }
  // The canvas, data and palette are passed in so the offline animation
  // export and the responsive page always draw the same paths.
  function alignmentRenderer(raw,ctx,t) {
    const stageLabels=[t('同层同名','By name'),t('全局序号','By index'),t('叠在一起','Overlay')];
    const notes=[
      t('先按模块名对齐。圈里的 6 在 E4B 和 31B 落在不同列，在 26B 甚至还在第 0 层。','Match by name. The circled 6 lands in different columns in E4B and 31B, and in layer 0 in 26B.'),
      t('逐层连续编号。第 6 号在 E4B 是 O，在 31B 是 G/U，五款模型的低谷对齐了。','Count across layers. Index 6 is O in E4B and G/U in 31B. All five dips line up.'),
      t('前 36 个位置中有 26 列能同时读到五个数，每列相差都不到 0.0005。','All 26 complete columns in the first 36 positions span less than 0.0005.'),
    ];
    const stride=[5,5,4,7,4];
    const names=['E2B','E4B','12B','26B-A4B','31B'];
    // Slots for name matching are QKV/O/FFN gate-up/FFN down/PLE/
    // expert gate-up/router vector/expert down vector. In 26B the named
    // dense projections are the shared FFN, in reverse release order.
    const order=[[0,1,2,3,4],[0,1,2,3,4],[0,1,2,3],[0,1,5,6,7,3,2],[0,1,2,3]];
    // Only the four shared roles have namesakes in every architecture.
    // Extra slots appear between them as we switch to the true stream order.
    const letters=['QKV','O','G/U','D','PLE','G/U','◇R','◇D'];
    const rows=names.map((label,j)=>raw.map((v,i)=>{
      const block=Math.floor(i/stride[j]), role=order[j][i%stride[j]];
      return {i,block,role,mark:letters[role],slot:4*block+(role<4?role:3.5),value:v[j],ring:i>=5&&i<=7};
    }));
    const diffs=raw.map(col=>col.some(v=>v===null)?null:1e6*(Math.max(...col)-Math.min(...col)));
    const full=diffs.filter(Number.isFinite);
    const within=full.filter(v=>v<500).length;
    const phase=[0,4950,11000];
    const timing=[3100,4950,9200,11000,15400,17200];
    const ease=x=>{x=Math.min(1,Math.max(0,x));return x*x*(3-2*x)};
    const mix=(a,b,f)=>a+f*(b-a);
    const state=elapsed=>{
      const [a,b,c,d,e,f]=timing;
      if(elapsed<=b)return [ease((elapsed-a)/(b-a)),0];
      if(elapsed<=d)return [1,ease((elapsed-c)/(d-c))];
      if(elapsed<=e)return [1,1];
      // Reverse the two transforms in the original order. No made-up values
      // are introduced on the way back to layer order.
      const u=(elapsed-e)/(f-e);
      return [1-ease((u-.5)*2),1-ease(2*u)];
    };
    const paint=(v,x,y,c,sz=12,weight=500,align='center',alpha=1)=>{
      if(alpha<.01)return;
      ctx.textAlign=align;ctx.textBaseline='middle';
      ctx.fillStyle=c;ctx.globalAlpha=alpha;
      ctx.font=weight+' '+sz+'px -apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,"PingFang SC",sans-serif';
      ctx.fillText(v,x,y);
    };
    const line=(x,y,u,v,c,weight=1,a=1)=>{
      if(a<.01)return;
      ctx.globalAlpha=a;ctx.strokeStyle=c;ctx.lineWidth=weight;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke();
    };
    const dot=(x,y,r,c,a=1)=>{
      if(a<.01)return;
      ctx.globalAlpha=a;ctx.fillStyle=c;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();
    };
    const band=(l,top,width,height,c,opacity=1)=>{
      if(opacity<.01)return;
      ctx.globalAlpha=opacity;ctx.fillStyle=c;ctx.fillRect(l,top,width,height);
    };
    const heightFor=w=>w<520?373:440;
    function draw(elapsed,w,density,get){
      const small=w<520,h=heightFor(w);
      const [ink,muted,accent,red,paper,lineColor,washed,headband]=
        ['ink','muted','accent','warm','paper','orbit-line','quiet','orbit-tint'].map(get);
      const colors=[accent,get('secondary'),get('violet'),red,ink];
      const [shift,merge]=state(elapsed);
      const stage=merge>.48?2:shift>.45?1:0;
      ctx.setTransform(density,0,0,density,0,0);
      ctx.clearRect(0,0,w,h);
      const height=small?62:74;
      const left=small?57:101;
      const extra=small?19:21;
      const yRow=j=>top+j*height+(j===4?extra:0);
      const columns=w<402?8:w<633?12:16;
      const dx=(w-left-(small?3:10))/columns;
      const x=i=>left+dx*(i+.5);
      const top=small?30:35;
      const offset=small?19:23;
      const dy=small?16.5:21;
      const xi=i=>mix(small?37:65,w-(small?9:20),i/35);
      const cy=small?124:141, half=small?68:84;
      const tiny=small?11:12;
      const fade=1-ease(merge*1.9);
      const tickAlpha=ease((shift-.61)/.39)*fade;
      const nameAlpha=(1-ease(shift/.39))*fade;
      const fillAlpha=ease((merge-.72)/.28);
      const axisAlpha=ease((merge-.4)/.6);
      ctx.lineCap='round';ctx.lineJoin='round';
      const nameTick=small?11:12.5;
      // The light bands mark the extent of one physical transformer layer.
      for(let j=0;j<5;j++){
        const y0=yRow(j),rowHeight=height+(j===3?extra:0);
        for(const [n,a] of [[4,nameAlpha],[stride[j],tickAlpha]]){
          for(let col=0;col<columns;col+=n){
            if((col/n)%2===0)band(left+dx*col,y0,dx*Math.min(n,columns-col),rowHeight-4,washed,a);
            line(left+dx*col,y0,left+dx*col,y0+rowHeight-4,lineColor,.85,.59*a);
          }
        }
        line(left,y0+offset,x(columns-.5),y0+offset,lineColor,.8,.42*fade);
        paint(names[j],small?0:5,y0+offset-1+(1-shift)*(small?8:10),colors[j],small?(j===3?10.7:12):15,650,'left',fade);
        paint(t(stride[j]+' 个 / 层',stride[j]+' / layer'),small?0:5,y0+offset+(small?16:20),muted,small?10.75:12,450,'left',tickAlpha);
      }
      paint(t('层号','Layer'),small?1:5,15,muted,tiny,500,'left',nameAlpha);
      for(let i=0;i<columns/4;i++)paint('L'+i,x(i*4+1.5),15,ink,nameTick,600,'center',nameAlpha);
      paint(t('序号','Index'),small?1:5,15,muted,tiny,500,'left',tickAlpha);
      for(let i=0;i<columns;i++){
        const mark=i===6;
        if(mark)band(x(i)-.46*dx,top-3,.92*dx,5*height+extra-1,headband,.96*tickAlpha);
        paint(i,x(i),15,mark?accent:muted,small?10.8:12.6,mark?700:500,'center',tickAlpha);
      }
      // After the merge switch to a common vertical scale. Every series
      // keeps its raw measured radii, including the small residual offsets.
      if(axisAlpha>0) {
        const ty=small?19:23;
        const positions=small?[.08,.25,.41,.65,.90]:[.09,.27,.45,.65,.885];
        for(let j=0;j<5;j++){
          const x0=w*positions[j];
          dot(x0-(small?(j===3?25:17):(j===3?35:25)),ty,3,colors[j],fillAlpha);
          paint(names[j],x0+1,ty,colors[j],small?11:13,600,'center',fillAlpha);
        }
        for(const r of [-1,0,1]){
          const y=cy-half*r;
          line(xi(0),y,xi(35),y,lineColor,r===0?1.1:.75,axisAlpha*(r===0?.71:.45));
          paint((1+r*.05).toFixed(2),xi(0)-6,y,muted,tiny,500,'right',axisAlpha);
        }
        band(xi(5.55),cy-half,.90*(xi(1)-xi(0)),2*half,headband,.95*axisAlpha);
        for(const k of [0,6,10,15,20,25,30,35])paint(k,xi(k),cy+half+16,k===6?accent:muted,tiny,k===6?700:500,'center',axisAlpha);
      }
      for(const [j,record] of rows.entries()){
        const base=yRow(j);
        const middle=mix(base+offset,cy,merge);
        const scale=mix(dy,half,merge);
        const pts=record.filter(p=>p.role<4||shift>.38).map(p=>({...p,
          alpha:p.role<4?1:ease((shift-.38)/.55),
          x:mix(x(mix(p.slot,p.i,shift)),xi(p.i),merge),
          y:p.value===null?null:middle-scale*(p.value-1)/.05
        })).sort((a,b)=>a.x-b.x);
        const color=colors[j];
        const a=1-.42*merge;
        const reordering=4*shift*(1-shift);
        const edge=z=>1-ease((z-mix(x(columns-1),xi(35),merge))/(.52*dx));
        ctx.save();
        ctx.beginPath();ctx.rect(mix(left-2,xi(0)-5,merge),0,w, h);ctx.clip();
        for(let k=1;k<pts.length;k++){
          const u=pts[k-1],v=pts[k];
          if(v.x<0||u.x>w||v.value===null||u.value===null)continue;
          if (u.block!==v.block && shift<.99)ctx.setLineDash([3,4]);
          const broken=(u.block!==v.block)?1-(1-shift)*.61:1;
          line(u.x,u.y,v.x,v.y,color,small?1.35:1.8,a*edge(v.x)*broken*Math.min(v.alpha,u.alpha)*(stride[j]===4?1:1-reordering*.75));
          ctx.setLineDash([]);
        }
        for(const v of pts) {
          if(v.x<0||v.x>w-1||edge(v.x)<.01)continue;
          const letterOpacity=fade*edge(v.x)*v.alpha*(stride[j]===4?1:1-reordering);
          if(v.value!==null) {
            const radius=small?2.1:2.7;
            const number=1-ease((shift-.80)/.20);
            if(v.ring&&fade>.001) {
              const r=mix(radius+(small?2.15:3.25),small?6.35:8.05,number)+(v.i===6?(small?.6:1.2):0);
              dot(v.x,v.y,r,color,fade);
              dot(v.x,v.y,r-(small?1.1:1.45),paper,fade);
              paint(v.i,v.x,v.y+.45,color,small?9.4:11.5,700,'center',fade*number);
            }
            const opacity=a*edge(v.x)*v.alpha*(v.ring?1-number:1);
            if(v.role===4 && fade>.001){
              const r=radius+(small ? .95 : 1.25);
              band(v.x-r,v.y-r,2*r,2*r,color,opacity*fade);
              if(fade<1)dot(v.x,v.y,radius*(1-merge*.25),color,opacity*(1-fade));
            }else dot(v.x,v.y,radius*(1-merge*.25),color,opacity);
          }
          const smallText=dx<34;
          paint(v.mark,v.x,base+height-13,(v.ring||v.role===4)?color:muted,smallText?10.9:12,(v.ring||v.role===4)?750:500,'center',letterOpacity);
          if(j===3&&v.role>=2&&letterOpacity>.02) {
            const y=base+height+(small?2:3);
            if (v.role===2||v.role===3) {
              // The shared pair changes order. Label the two projections once.
              const next=pts.find(u=>u.block===v.block&&u.role===5-v.role);
              if(next&&v.x<next.x&&edge(next.x)>.02) {
                const center=(v.x+next.x)/2;
                const pad=t(14,21);
                const reach=Math.min(dx-2,(next.x-v.x)/2+.37*dx);
                const tint=v.ring?color:muted;
                paint(t('共享','Shared'),center,y,tint,smallText?10.4:11,550,'center',letterOpacity);
                if(reach>pad+2) {
                  line(center-reach,y,center-pad,y,tint,1,.65*letterOpacity);
                  line(center+pad,y,center+reach,y,tint,1,.65*letterOpacity);
                }
              }
            } else {
              const tag=v.role===6?t('路由',dx<42?'Rtr.':'Router'):t('专家',dx<37?'Exp.':'Expert');
              paint(tag,v.x,y,muted,smallText?10.4:10.9,500,'center',letterOpacity);
            }
          }
        }
        ctx.restore();
      }
      if (fillAlpha>0) {
        const bottom=h-19;
        const cap=small?59:73;
        const label=bottom-cap-21;
        paint(t('五款的极差','Five-model range')+'  ·  ppm',small?0:7,label,ink,small?11.5:13.5,600,'left',fillAlpha);
        paint(within+' / '+full.length+t(' 列 < 500',' < 500'),w-(small?2:11),label,accent,small?11.5:13.5,600,'right',fillAlpha);
        line(xi(0),bottom,xi(35),bottom,lineColor,.95,fillAlpha*.6);
        ctx.setLineDash([4,4]);
        line(xi(0),bottom-cap,xi(35),bottom-cap,red,1,fillAlpha*.86);
        ctx.setLineDash([]);
        paint(500,xi(0)-(small?7:11),bottom-cap,red,tiny,500,'right',fillAlpha);
        paint(0,xi(0)-(small?7:11),bottom,muted,tiny,500,'right',fillAlpha);
        const bw=(xi(1)-xi(0))*.56;
        for(const [i,v] of diffs.entries()){
          if(v===null){
            line(xi(i)-bw/2,bottom-6,xi(i)+bw/2,bottom-6,lineColor,1.1,fillAlpha*.88);
            continue;
          }
          const bar=cap*v/500;
          band(xi(i)-bw/2,bottom-bar,bw,bar,accent,fillAlpha*(i>=5&&i<=7?1:.71));
        }
      }
      return stage;
    }
    return {stageLabels,notes,phase,timing,draw,heightFor};
  }

  function sequence(root,t) {
    const figure=root.querySelector('.ng-sequence');
    const source=root.querySelector('.ng-orbit');
    if(!figure||!source)return;
    // The animation reads the 5 measured CSV columns. Column zero is the
    // predictor used by the opening sphere. This comparison never uses it.
    let raw;
    try { raw=JSON.parse(source.dataset.slots).slice(0,36).map(row=>row.slice(1)) } catch { return }
    if (raw.length!==36 || raw.some(row=>row.length!==5))return;
    const frame=make('div','ng-trace');
    const toolbar=make('div','ng-trace-tools');
    const stages=make('div','ng-trace-stages');
    stages.setAttribute('role','group');
    stages.setAttribute('aria-label',t('比较投影的排列方式','How to arrange projections'));
    const board=make('canvas','ng-board'),ctx=board.getContext('2d');
    if(!ctx)return;
    board.setAttribute('aria-hidden','true');
    const plot=alignmentRenderer(raw,ctx,t);
    const {stageLabels,notes,phase,timing}=plot;
    const message=make('div','ng-trace-note',notes[0]);
    const status=make('span','ng-sr');
    status.setAttribute('role','status');
    const reduced=matchMedia('(prefers-reduced-motion: reduce)');
    let elapsed=reduced.matches?phase[1]:0;
    let auto=!reduced.matches, visible=false, handle=0, last=0, oldStage=-1;
    let w=0,density=1,get;
    const pause=button('','',()=>{
      auto=!auto;
      update(false);
    });
    pause.className='ng-play';
    const steps=stageLabels.map((name,i)=>{
      const btn=button(name,name,()=>{
        elapsed=phase[i];auto=false;update(true);
      });
      btn.className='ng-trace-tab';
      stages.append(btn);
      return btn;
    });
    toolbar.append(stages,pause);
    frame.append(toolbar,board,message,status);
    function fit(){
      if(root.hidden)return;
      const width=board.getBoundingClientRect().width;
      if(width<30)return;
      w=width;
      const h=plot.heightFor(w);
      density=Math.min(2.5,window.devicePixelRatio||1);
      board.width=Math.round(w*density);board.height=Math.round(h*density);
      board.style.height=h+'px';
      const style=getComputedStyle(root);
      get=n=>style.getPropertyValue('--ng-'+n).trim();
      draw();
    }
    function setStage(stage){
      if(stage===oldStage)return;
      steps.forEach((b,i)=>b.setAttribute('aria-pressed',String(stage===i)));
      message.textContent=notes[stage];
      oldStage=stage;
    }
    function draw(){
      if(!w||root.hidden)return;
      setStage(plot.draw(elapsed,w,density,get));
    }
    function tick(now){
      handle=0;
      if (!visible||root.hidden||document.hidden||!auto||root.querySelector('dialog[open]'))return;
      if (!last)last=now;
      const ms=now-last;
      if(ms>=32){
        const prev=elapsed;
        last=now;
        elapsed=(elapsed+Math.min(ms,95))%timing[5];
        const transit=p=>(p>timing[0]&&p<timing[1])||(p>timing[2]&&p<timing[3])||p>timing[4];
        if(transit(prev)||transit(elapsed)||prev>elapsed)draw();
      }
      handle=requestAnimationFrame(tick);
    }
    function resume(){
      if(handle)cancelAnimationFrame(handle);
      handle=0;last=0;
      if(visible&&!root.hidden&&!document.hidden&&auto)handle=requestAnimationFrame(tick);
    }
    function update(speak=false){
      const name=auto?t('暂停对齐动画','Pause the alignment animation'):t('播放对齐动画','Play the alignment animation');
      pause.setAttribute('aria-label',name);
      pause.title=name;
      pause.dataset.active=String(auto);
      draw();resume();
      if(speak)status.textContent=notes[oldStage];
    }
    figure.prepend(frame);
    // Keep the annotated 36-position SVG available in one click and on paper.
    const zoomButton=figure.querySelector('.ng-zoom');
    if(zoomButton){
      const label=t('查看前 36 个位置的静态图 ↗','Open the first 36 positions as a still ↗');
      zoomButton.setAttribute('aria-label',label);
      zoomButton.querySelector('.ng-enlarge-label').textContent=label;
    }
    figure.classList.add('has-trace');
    fit();update();
    if('ResizeObserver' in window)new ResizeObserver(e=>{
      if(Math.abs(e[0].contentRect.width-w)>.4)fit();
    }).observe(board);
    window.addEventListener('resize',fit,{passive:true});
    document.addEventListener('visibilitychange',resume);
    const observer=new MutationObserver(()=>{if(!root.hidden)fit();resume()});
    observer.observe(root,{attributes:true,attributeFilter:['hidden']});
    observer.observe(document.documentElement,{attributes:true,attributeFilter:['data-theme','class']});
    const dialog=root.querySelector('dialog');
    if(dialog)observer.observe(dialog,{attributes:true,attributeFilter:['open']});
    reduced.addEventListener?.('change',e=>{if(e.matches){elapsed=phase[1];auto=false;update()}});
    if('IntersectionObserver' in window)new IntersectionObserver(
      e=>{visible=e[0].isIntersecting&&e[0].intersectionRatio>=.25;if(visible)fit();resume()},
      {threshold:[0,.25]}).observe(frame);
    else {visible=true;resume()}
  }

  function section(root) {
    const items = root.querySelectorAll('.ng-body h2,.ng-body p[id],.ng-body h3[id],.ng-fig,.ng-hero,.ng-matrix,.ng-aligned,.ng-endmatter li[id]');
    const bar = root.querySelector('.ng-nav').getBoundingClientRect().bottom;
    const top = bar + 60;
    // Preserve a deep link if the figure or heading is still in the reading area.
    // Focusing a sticky language link can scroll the target below the top line.
    const anchor = document.getElementById(root.dataset.readingTarget || location.hash.slice(1));
    if (anchor && root.contains(anchor) && !anchor.closest('details:not([open])') && anchor.matches('h2,h3,figure,li,p[id],sup,.ng-matrix,.ng-aligned')) {
      const pos = anchor.getBoundingClientRect();
      const visibleEdge = anchor.matches('li,sup') || anchor.closest('.ng-citation') ? innerHeight : innerHeight * .68;
      if (pos.bottom > bar && pos.top < visibleEdge)
        return anchor.id.replace(/^(en|zh)-/,'');
    }
    let id = '';
    for (const item of items) {
      // A closed disclosure may retain cached boxes for its hidden figures.
      if (item.closest('details:not([open])')) continue;
      const pos = item.getBoundingClientRect();
      if (!pos.height) continue;
      if (pos.top > top) break;
      if (item.matches('h2,h3') || pos.bottom > top) id = item.id;
    }
    if (window.innerHeight + window.scrollY + 10 >= document.documentElement.scrollHeight)
      id = root.querySelector('.ng-citation h2')?.id || id;
    return id.replace(/^(en|zh)-/,'');
  }
  for(const preview of previews) orbit(preview,(_,english)=>english,true);
  for (const root of stories) {
    const en = root.lang === 'en';
    const t = (zh,eng) => en ? eng : zh;
    const menu = root.querySelector('.ng-menu');
    document.addEventListener('click',e => {if (!menu.contains(e.target) || e.target.closest('a')) menu.open = false});
    document.addEventListener('keydown',e => {
      if (e.key === 'Escape' && menu.open) {
        menu.open = false;
        menu.querySelector('summary').focus();
      }
    });
    const link = root.querySelector('.ng-langs a');
    const destination = link.getAttribute('href').split('#')[0];
    function updateLink() {
      if (root.hidden) return;
      const id = section(root);
      link.setAttribute('href', offline
        ? '#' + (en ? 'zh' : 'en') + '-' + (id || 'ng-top')
        : destination + (id ? '#' + id : ''));
    }
    for (const name of ['focus','click','pointerenter','contextmenu']) link.addEventListener(name,updateLink);
    // Keep copy-link, keyboard and pointer navigation in sync with the page.
    let pending = false;
    function scheduleUpdate() {
      if (pending || root.hidden) return;
      pending = true;
      requestAnimationFrame(() => {pending = false; updateLink()});
    }
    window.addEventListener('scroll',scheduleUpdate,{passive:true});
    window.addEventListener('resize',scheduleUpdate);
    window.addEventListener('hashchange',() => requestAnimationFrame(updateLink));
    window.addEventListener('load',scheduleUpdate);
    root.addEventListener('toggle',scheduleUpdate,true);
    const revealProof=()=>{
      const target=document.getElementById(location.hash.slice(1));
      if(!target||!root.contains(target))return;
      const detail=target.closest('details.ng-proof');
      if(detail&&!detail.open){
        detail.open=true;
        requestAnimationFrame(()=>{if(!root.hidden)target.scrollIntoView({block:'start'})});
      }
    };
    window.addEventListener('hashchange',revealProof);
    revealProof();
    zoom(root,t);
    familyReplay(root,t);
    const dist=root.querySelector('.ng-radii .ng-zoom');
    if(dist){
      const label=t('放大查看 967 个点的分布 ↗','Enlarge the distribution of all 967 radii ↗');
      dist.setAttribute('aria-label',label);
      dist.querySelector('.ng-enlarge-label').textContent=label;
    }
    citation(root,t);
    orbit(root,t);
    sequence(root,t);
    scheduleUpdate();
  }
  if (offline) {
    const route = () => {
      const id = location.hash.slice(1);
      const target = document.getElementById(id);
      const active = target?.closest('article.ng-story') || stories[0];
      for (const root of stories) {
        if (root !== active) root.querySelector('dialog[open]')?.close();
        root.hidden = root !== active;
      }
      document.documentElement.lang = active.lang;
      document.title = active.querySelector('h1').textContent + ' | Zhiteng Li';
      if (target) target.scrollIntoView({block:'start'});
      else window.scrollTo(0,0);
    };
    window.addEventListener('hashchange',route);
    route();
  }
})();
