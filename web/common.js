(() => {
  const R = document.documentElement;
  const g = (k, f) => {
    try { const v = localStorage.getItem(k); return v == null ? f : JSON.parse(v); }
    catch (_) { return f; }
  };
  const st = () => g('scrSettings', {});

  function resolvedTheme() {
    const t = st().theme || 'auto';
    if (t === 'dark' || t === 'light') return t;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  function theme() {
    const t = st().theme || 'auto';
    if (t === 'auto') delete R.dataset.theme;
    else R.dataset.theme = t;
    const lbl = document.getElementById('tThemeLbl');
    if (lbl) lbl.textContent = resolvedTheme() === 'dark' ? 'Light' : 'Dark';
  }
  theme();

  const ready = f => document.addEventListener('DOMContentLoaded', () => { try { f(); } catch (e) { console.error(e); } });
  window.Settings = {
    get: st,
    set(o) {
      try { localStorage.setItem('scrSettings', JSON.stringify({ ...st(), ...o })); } catch (_) {}
      theme();
    }
  };

  window.tgSend = (token, chat, text) =>
    fetch('https://api.telegram.org/bot' + encodeURIComponent(token) + '/sendMessage', {
      method: 'POST',
      body: new URLSearchParams({ chat_id: chat, text })
    }).then(r => r.json());

  window.notifyAll = (title, body) => {
    const s = st();
    if (s.alertsOff) return;
    if (window.Notification && Notification.permission === 'granted') {
      try { new Notification(title, { body }); }
      catch (_) {
        try { navigator.serviceWorker.ready.then(r => r.showNotification(title, { body })); } catch (__) {}
      }
    }
    if (s.tgOn && s.tgToken && s.tgChat) window.tgSend(s.tgToken, s.tgChat, title + '\n' + body).catch(() => {});
  };

  const SRC = document.currentScript && document.currentScript.src;
  const root = SRC ? new URL('../', SRC).href : '../';
  let idx = null;
  const load = () => idx || (idx = fetch(new URL('symbols.json', SRC || location.href).href).then(r => r.json()).catch(() => []));

  function mk(tag, attrs, text) {
    const n = document.createElement(tag);
    if (attrs) Object.entries(attrs).forEach(([k, v]) => {
      if (k === 'className') n.className = v;
      else n.setAttribute(k, v);
    });
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function svgEl(tag, attrs) {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, String(v)));
    return n;
  }

  function matchSymbols(list, q) {
    const res = [];
    for (const e of list) {
      const s = String(e[0] || '').toUpperCase();
      const n = String(e[1] || '').toUpperCase();
      const k = s === q ? 0 : s.startsWith(q) ? 1 : s.includes(q) ? 2 : n.startsWith(q) ? 3 : n.includes(q) ? 4 : 9;
      if (k < 9) res.push([k, e]);
    }
    res.sort((x, y) => x[0] - y[0] || x[1][0].localeCompare(y[1][0]));
    return res.slice(0, 10).map(x => x[1]);
  }

  window.Search = {
    root,
    lookup: async s => (await load()).find(e => e[0] === s) || null,
    attach(input, pick) {
      const box = mk('div', { className: 'sg', role: 'listbox' });
      input.parentNode.style.position = 'relative';
      input.parentNode.appendChild(box);
      let timer, sel = -1;

      const highlight = () => {
        const btns = box.querySelectorAll('button[data-s]');
        btns.forEach((b, i) => b.classList.toggle('sel', i === sel));
      };

      const run = async () => {
        const q = input.value.trim().toUpperCase();
        while (box.firstChild) box.removeChild(box.firstChild);
        sel = -1;
        if (!q) { box.style.display = 'none'; return; }
        const hits = matchSymbols(await load(), q);
        if (!hits.length) {
          box.appendChild(mk('div', { className: 'empty' }, 'No match'));
        } else {
          sel = 0;
          hits.forEach((e, i) => {
            const btn = mk('button', { type: 'button', 'data-s': e[0], className: i === 0 ? 'sel' : '' });
            btn.appendChild(mk('b', null, e[0]));
            btn.appendChild(mk('span', null, e[1] || ''));
            box.appendChild(btn);
          });
        }
        box.style.display = 'block';
      };

      input.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(run, 100); });
      input.addEventListener('focus', () => { load(); if (input.value) run(); });
      box.addEventListener('mousedown', e => {
        const b = e.target.closest('[data-s]');
        if (b) { e.preventDefault(); box.style.display = 'none'; input.value = ''; pick(b.dataset.s); }
      });
      input.addEventListener('keydown', e => {
        const btns = box.querySelectorAll('button[data-s]');
        if (e.key === 'Escape') { box.style.display = 'none'; return; }
        if (!btns.length) return;
        if (e.key === 'ArrowDown') { e.preventDefault(); sel = (sel + 1) % btns.length; highlight(); }
        else if (e.key === 'ArrowUp') { e.preventDefault(); sel = (sel - 1 + btns.length) % btns.length; highlight(); }
        else if (e.key === 'Enter') {
          e.preventDefault();
          const chosen = btns[Math.max(0, sel)];
          if (chosen) { box.style.display = 'none'; input.value = ''; pick(chosen.dataset.s); }
        }
      });
      input.addEventListener('blur', () => setTimeout(() => { box.style.display = 'none'; }, 150));
    }
  };

  ready(() => {
    const gEl = document.getElementById('gs');
    if (gEl) {
      gEl.className = 'gs';
      while (gEl.firstChild) gEl.removeChild(gEl.firstChild);
      const inp = mk('input', {
        className: 'field',
        type: 'search',
        placeholder: 'Search any NSE stock (e.g. RELIANCE, HDFCBANK, LUPIN)…',
        autocomplete: 'off',
        'aria-label': 'Search stocks'
      });
      gEl.appendChild(inp);
      Search.attach(inp, s => { location.href = root + 'stock/?s=' + encodeURIComponent(s); });
    }
  });

  window.Panes = el => {
    const ps = [...el.querySelectorAll(':scope>.pane')];
    const bar = mk('div', { className: 'tabs', role: 'tablist' });
    ps.forEach(p => {
      const b = mk('button', { type: 'button', role: 'tab' }, p.dataset.t || '');
      b.addEventListener('click', () => {
        ps.forEach(x => { x.style.display = x === p ? '' : 'none'; });
        [...bar.children].forEach(c => {
          const on = c === b;
          c.classList.toggle('on', on);
          c.setAttribute('aria-selected', String(on));
        });
      });
      bar.appendChild(b);
    });
    el.insertBefore(bar, el.firstChild);
    if (bar.firstChild) bar.firstChild.click();
  };

  // Institutional Top Navigation Bar + Native <dialog> Command Palette (⌘K / /)
  ready(() => {
    if (document.querySelector('.topbar')) return;
    const links = [
      ['Home', ''],
      ['Technical', 'technical/'],
      ['Fundamental', 'fundamental/'],
      ['Trade Bot', 'bot/'],
      ['Calculator', 'calculator/'],
      ['Trades', 'trades/'],
      ['Reports', 'reports/'],
      ['Compare', 'compare/'],
      ['How it works', 'guide/']
    ];

    const header = mk('header', { className: 'topbar' });
    const inner = mk('div', { className: 'topbar-in' });

    const brand = mk('a', { className: 't-brand', href: root });
    const mark = mk('span', { className: 't-mark', 'aria-hidden': 'true' });
    const bSvg = svgEl('svg', { width: 14, height: 14, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': 2.3, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
    bSvg.appendChild(svgEl('polyline', { points: '22 7 13.5 15.5 8.5 10.5 2 17' }));
    mark.appendChild(bSvg);
    brand.appendChild(mark);
    brand.appendChild(mk('span', { className: 't-title' }, 'India Equity Screener'));
    brand.appendChild(mk('span', { className: 't-nse' }, 'NSE'));
    inner.appendChild(brand);

    const nav = mk('nav', { className: 't-nav', 'aria-label': 'Workspaces' });
    const isHome = Boolean(document.querySelector('.hero'));
    links.forEach(([label, path]) => {
      const active = path ? location.pathname.includes('/' + path) : isHome;
      const a = mk('a', { href: root + path }, label);
      if (active) { a.className = 'on'; a.setAttribute('aria-current', 'page'); }
      nav.appendChild(a);
    });
    inner.appendChild(nav);

    const right = mk('div', { className: 't-right' });

    const searchBtn = mk('button', { type: 'button', className: 't-search', 'aria-label': 'Search NSE stocks (Command K or Slash)' });
    const sSvg = svgEl('svg', { width: 14, height: 14, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': 2, 'stroke-linecap': 'round', 'aria-hidden': 'true' });
    sSvg.appendChild(svgEl('circle', { cx: 11, cy: 11, r: 7 }));
    sSvg.appendChild(svgEl('path', { d: 'm20 20-3.5-3.5' }));
    searchBtn.appendChild(sSvg);
    searchBtn.appendChild(mk('span', null, 'Search NSE…'));
    searchBtn.appendChild(mk('kbd', null, '/'));
    right.appendChild(searchBtn);

    const themeBtn = mk('button', { type: 'button', className: 't-btn', 'aria-label': 'Toggle light or dark theme' });
    const themeLbl = mk('span', { id: 'tThemeLbl' }, resolvedTheme() === 'dark' ? 'Light' : 'Dark');
    themeBtn.appendChild(themeLbl);
    themeBtn.addEventListener('click', () => {
      const next = resolvedTheme() === 'dark' ? 'light' : 'dark';
      window.Settings.set({ theme: next });
    });
    right.appendChild(themeBtn);

    const setLink = mk('a', { className: 't-btn', href: root + 'settings/', 'aria-label': 'Settings' });
    const gSvg = svgEl('svg', { width: 14, height: 14, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': 1.8, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true' });
    gSvg.appendChild(svgEl('circle', { cx: 12, cy: 12, r: 3 }));
    gSvg.appendChild(svgEl('path', { d: 'M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z' }));
    setLink.appendChild(gSvg);
    right.appendChild(setLink);

    inner.appendChild(right);
    header.appendChild(inner);
    document.body.insertBefore(header, document.body.firstChild);

    // Command Palette <dialog>
    const dlg = mk('dialog', { className: 'cmd-dlg', 'aria-label': 'Jump to NSE stock' });
    const hd = mk('div', { className: 'cmd-hd' });
    const cIn = mk('input', {
      className: 'cmd-in',
      type: 'text',
      role: 'combobox',
      'aria-expanded': 'true',
      'aria-controls': 'scrCmdList',
      'aria-autocomplete': 'list',
      placeholder: 'Type NSE symbol or company name…'
    });
    const cClose = mk('button', { type: 'button', className: 't-btn', 'aria-label': 'Close search' }, 'Esc');
    cClose.addEventListener('click', () => dlg.close());
    hd.appendChild(cIn);
    hd.appendChild(cClose);
    const cList = mk('ul', { id: 'scrCmdList', className: 'cmd-ls', role: 'listbox' });
    dlg.appendChild(hd);
    dlg.appendChild(cList);
    document.body.appendChild(dlg);

    let sel = 0;
    const renderCmd = async () => {
      const q = cIn.value.trim().toUpperCase();
      const all = await load();
      const hits = q ? matchSymbols(all, q) : all.slice(0, 10);
      while (cList.firstChild) cList.removeChild(cList.firstChild);
      sel = 0;
      if (!hits.length) {
        cList.appendChild(mk('li', { className: 'cmd-opt', role: 'option', 'aria-selected': 'false' }, 'No matching NSE stock'));
        return;
      }
      hits.forEach((h, i) => {
        const li = mk('li', { className: 'cmd-opt', role: 'option', 'aria-selected': String(i === 0), 'data-sym': h[0] });
        li.appendChild(mk('b', null, h[0]));
        li.appendChild(mk('span', null, h[1] || ''));
        li.addEventListener('click', () => { dlg.close(); location.href = root + 'stock/?s=' + encodeURIComponent(h[0]); });
        cList.appendChild(li);
      });
    };

    const openCmd = () => {
      cIn.value = '';
      renderCmd();
      if (typeof dlg.showModal === 'function') dlg.showModal();
      cIn.focus();
    };
    searchBtn.addEventListener('click', openCmd);
    cIn.addEventListener('input', renderCmd);
    cIn.addEventListener('keydown', e => {
      const opts = cList.querySelectorAll('li[data-sym]');
      if (!opts.length) return;
      if (e.key === 'ArrowDown') { e.preventDefault(); sel = (sel + 1) % opts.length; }
      else if (e.key === 'ArrowUp') { e.preventDefault(); sel = (sel - 1 + opts.length) % opts.length; }
      else if (e.key === 'Enter') {
        e.preventDefault();
        const sym = opts[sel] && opts[sel].dataset.sym;
        if (sym) { dlg.close(); location.href = root + 'stock/?s=' + encodeURIComponent(sym); }
        return;
      }
      opts.forEach((o, i) => o.setAttribute('aria-selected', String(i === sel)));
    });

    document.addEventListener('keydown', e => {
      const tag = document.activeElement && document.activeElement.tagName;
      if ((e.key.toLowerCase() === 'k' && (e.metaKey || e.ctrlKey)) || (e.key === '/' && tag !== 'INPUT' && tag !== 'TEXTAREA' && tag !== 'SELECT')) {
        e.preventDefault();
        openCmd();
      }
    });
  });
})();
