// Shared by single posts, the offline bilingual reader and the local theme preview.
(() => {
  'use strict';
  for (const article of document.querySelectorAll('article.blog-reading')) {
    const rail = article.querySelector('.blog-outline');
    const compact = article.querySelector('.ng-menu, .blog-toc');
    if (!rail) continue;
    const pane = rail.querySelector('.blog-outline-body');
    const nav = article.querySelector('.ng-nav');
    // Markdown posts without a manual outline keep their original Jekyll ids.
    // Supply a stable fallback in renderers that leave headings unnumbered.
    if (rail.hidden) {
      const sections = [...article.querySelectorAll('.blog-prose h2')];
      if (sections.length < 2) continue;
      const list = rail.querySelector('ol');
      sections.forEach((heading, i) => {
        if (!heading.id) {
          let id = 'section-' + (i+1);
          while (document.getElementById(id)) id += '-article';
          heading.id = id;
        }
        const item = document.createElement('li');
        const link = document.createElement('a');
        link.setAttribute('href', '#' + heading.id);
        link.textContent = heading.textContent.trim();
        item.append(link);
        list.append(item);
      });
      rail.hidden = false;
      if (compact) {
        compact.querySelector('ol').replaceWith(list.cloneNode(true));
        compact.hidden = false;
      }
    }
    const compactLinks = new Map([...compact?.querySelectorAll('a') || []].map(a=>[a.getAttribute('href'),a]));
    const entries = [...rail.querySelectorAll('a')].map(link => {
      const href = link.getAttribute('href');
      return {link, small: compactLinks.get(href), heading: document.getElementById(href.slice(1))};
    }).filter(item => item.heading && article.contains(item.heading));
    if (!entries.length) continue;
    let active, pending = false;
    const setCurrent = (entry, on) => {
      if (!entry) return;
      for (const el of [entry.link, entry.small]) {
        if (el && on) el.setAttribute('aria-current','location');
        else el?.removeAttribute('aria-current');
      }
    };
    function refresh() {
      pending = false;
      if (article.hidden || !article.getClientRects().length) return;
      const top = nav ? nav.getBoundingClientRect().bottom+55 : 115;
      let next;
      for (const item of entries) {
        if (item.heading.getBoundingClientRect().top > top) break;
        next = item;
      }
      // Tabbing to the sticky controls can scroll the last deep link toward
      // the middle of the viewport. Keep that heading selected while visible.
      if (nav?.matches(':focus-within')) {
        const id = article.dataset.readingTarget || location.hash.slice(1);
        const target = entries.find(e => e.heading.id === id);
        const rect = target?.heading.getBoundingClientRect();
        if (rect && rect.bottom > nav.getBoundingClientRect().bottom && rect.top < innerHeight * .68)
          next = target;
      }
      // A short last section may never reach the upper reading line.
      if (scrollY > 0 && scrollY + innerHeight >= document.documentElement.scrollHeight-3)
        next = entries.at(-1);
      if (next === active) return;
      setCurrent(active, false);
      active = next;
      setCurrent(active, true);
      if (!active || pane.clientHeight >= pane.scrollHeight || rail.matches(':focus-within')) return;
      const a = active.link.getBoundingClientRect(), b = pane.getBoundingClientRect();
      if (a.bottom > b.bottom) pane.scrollTop += a.bottom-b.bottom+5;
      else if (a.top < b.top) pane.scrollTop -= b.top-a.top+5;
    }
    const schedule = () => {
      if (pending) return;
      pending = true;
      requestAnimationFrame(refresh);
    };
    if (compact) compact.addEventListener('click',event=>{
      if (event.target.closest('a')) compact.open=false;
    });
    for (const type of ['scroll','resize','hashchange','pageshow','load'])
      window.addEventListener(type,schedule,{passive:true});
    article.addEventListener('toggle',schedule,true);
    nav?.addEventListener('focusin',schedule);
    nav?.addEventListener('focusout',schedule);
    if ('ResizeObserver' in window) new ResizeObserver(schedule).observe(article);
    schedule();
  }
})();
