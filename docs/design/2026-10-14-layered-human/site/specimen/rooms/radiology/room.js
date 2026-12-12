/* Film room: choose a film, study its numbered labels, spot one marker at a time, or set it beside the atlas.
   Case data is the JSON block in the page (#fr-data), generated from the app's radiology case files. */
(() => {
  'use strict';
  const root = document.getElementById('film-room');
  const dataEl = document.getElementById('fr-data');
  if (!root || !dataEl) return;
  const cases = JSON.parse(dataEl.textContent).cases;

  const $ = (s, el = root) => el.querySelector(s);
  const $$ = (s, el = root) => [...el.querySelectorAll(s)];
  const h = (tag, props = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (v == null || v === false) continue;
      if (k === 'class') n.className = v;
      else if (k === 'text') n.textContent = v;
      else if (k === 'html') n.innerHTML = v;
      else if (k === 'style') n.style.cssText = v;
      else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? '' : v);
    }
    n.append(...kids.flat().filter(c => c != null && c !== false));
    return n;
  };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const ARROW = '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>';
  const SIZES = {
    one: '(min-width: 1180px) 640px, (min-width: 860px) 56vw, 92vw',
    two: '(min-width: 1180px) 340px, (min-width: 860px) 30vw, 92vw',
  };

  const railList = $('.fr-rail');
  const rail = $$('.fr-case');
  const stage = $('.fr-stage');
  const work = $('.fr-work');
  const credit = $('.fr-credit');
  const live = $('.fr-live');
  const count = $('.fr-count');
  const modes = $$('input[name="fr-mode"]');
  const compareInput = modes.find(m => m.value === 'compare');

  const st = { i: 0, mode: 'study', pinned: null, hover: null, quiz: null };
  const cur = () => cases[st.i];
  const label = n => cur().labels.find(l => l.n === n);

  /* ---------- Stage ---------- */
  function film(kind, img, alt, labels, tag, sizes) {
    const pic = h('img', { src: img.src, srcset: img.srcset, sizes, width: img.w, height: img.h, alt, decoding: 'async' });
    if (!pic.complete) {
      pic.classList.add('is-loading');
      const done = () => pic.classList.remove('is-loading');
      pic.addEventListener('load', done, { once: true });
      pic.addEventListener('error', done, { once: true });
    }
    const pins = h('div', { class: 'fr-pins', 'aria-hidden': 'true' },
      labels.map(l => h('span', { class: 'fr-pin', 'data-n': l.n, style: `left:${l.x * 100}%;top:${l.y * 100}%`, text: String(l.n) })));
    const cap = h('span', { class: 'fr-cap', hidden: true });
    const frame = h('div', { class: 'fr-frame', style: `--ar:${img.w}/${img.h};--nw:${img.w}` }, pic, pins, cap);
    return h('figure', { class: 'fr-film', 'data-kind': kind }, frame, h('figcaption', { class: 'fr-tag', html: tag }));
  }

  function renderStage() {
    const c = cur();
    const kind = [c.modality, c.plane].filter(b => b && b !== 'Projection' && b !== 'Unspecified').join(', ');
    const two = st.mode === 'compare';
    const quiz = st.mode === 'spot' && st.quiz;
    const pins = quiz ? c.labels.filter(l => l.n === quiz.order[quiz.k]) : c.labels;
    const kids = [film('patient', c.img, `Patient image: ${c.title}`, pins,
      `<span class="fr-sw" aria-hidden="true"></span><span><strong>Patient image</strong> · ${esc(kind)}</span>`, two ? SIZES.two : SIZES.one)];
    if (two) {
      const a = c.compare;
      kids.push(film('atlas', a, a.alt, a.labels || [],
        '<span class="fr-sw" aria-hidden="true"></span><span><strong>Atlas illustration</strong> · not this patient</span>', SIZES.two));
    }
    stage.dataset.mode = st.mode;
    stage.replaceChildren(...kids);
    if (quiz) $('.fr-pin', stage).classList.add('is-quiz');

    const cr = c.credit;
    const lic = cr.licenceUrl ? `<a href="${esc(cr.licenceUrl)}">${esc(cr.licence)}</a>` : esc(cr.licence);
    const extra = cr.extra ? ` · <a href="${esc(cr.extra[1])}">${esc(cr.extra[0])}</a>` : '';
    credit.innerHTML = `<span>Patient image: ${esc(cr.author)} · ${lic} · <a href="${esc(cr.page)}">Wikimedia Commons</a>${extra}</span>` +
      (two ? `<span>Atlas illustration: ${esc(c.compare.credit)}.</span>` : '');
  }

  /* ---------- Highlight ---------- */
  function paint() {
    const c = cur();
    const quiz = st.mode === 'spot' ? st.quiz : null;
    const n = quiz ? (quiz.shown ? quiz.order[quiz.k] : null) : (st.hover ?? st.pinned);
    $$('.fr-pin', stage).forEach(p => { if (!p.classList.contains('is-quiz')) p.classList.toggle('is-active', Number(p.dataset.n) === n); });
    $$('.fr-labels button', work).forEach(b => {
      const on = Number(b.dataset.n) === n;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-pressed', String(on && st.pinned === n));
    });
    $$('.fr-film', stage).forEach(f => {
      const cap = $('.fr-cap', f), pin = n == null ? null : $(`.fr-pin[data-n="${n}"]`, f);
      if (!pin) { cap.hidden = true; return; }
      const atlas = f.dataset.kind === 'atlas';
      const l = (atlas ? c.compare.labels : c.labels).find(x => x.n === n);
      cap.textContent = label(n).t;
      cap.style.left = `${l.x * 100}%`;
      cap.style.top = `${Math.min(Math.max(l.y, .04), .96) * 100}%`;
      cap.classList.toggle('is-left', l.x > .58);
      cap.hidden = false;
    });
    const detail = $('.fr-detail', work);
    if (detail) {
      const l = n == null ? null : label(n);
      detail.replaceChildren(...(l
        ? [h('p', { class: 'fr-detail-t', text: `${l.n}. ${l.t}` }), l.note ? h('p', { class: 'fr-detail-n', text: l.note }) : null]
        : [h('p', { class: 'fr-detail-hint', text: 'Point at a marker, or choose a label, to read its note. Select it to keep it lit.' })]));
    }
  }
  const hover = n => { st.hover = n; paint(); };
  const pin = n => { st.pinned = st.pinned === n ? null : n; st.hover = null; paint(); };

  /* ---------- Panel ---------- */
  function labelList() {
    return h('ol', { class: 'fr-labels', 'aria-label': 'Numbered labels on this film' },
      cur().labels.map(l => h('li', {}, h('button', {
        type: 'button', 'data-n': l.n, 'aria-pressed': 'false',
        onclick: () => pin(l.n),
        onpointerenter: e => { if (e.pointerType !== 'touch') hover(l.n); },
        onpointerleave: () => hover(null),
        onfocus: () => hover(l.n),
        onblur: () => hover(null),
      }, h('span', { class: 'fr-n', 'aria-hidden': 'true', text: String(l.n) }), l.t))));
  }

  function studyPanel() {
    return [h('div', { class: 'fr-detail' }), labelList()];
  }

  function comparePanel() {
    const a = cur().compare;
    return [h('div', { class: 'fr-compare' },
      h('h3', { text: 'The patient beside the atlas' }),
      h('p', { text: a.caption + (a.labels ? ' The numbers match on both images.' : '') }),
      h('p', { class: 'fr-cmp-note', text: a.note || cur().note || 'The atlas illustrates normal anatomy. It is not registered to this image.' })),
      h('div', { class: 'fr-detail' }), labelList()];
  }

  function newQuiz() {
    const order = cur().labels.map(l => l.n);
    for (let k = order.length - 1; k > 0; k--) { const j = Math.floor(Math.random() * (k + 1)); [order[k], order[j]] = [order[j], order[k]]; }
    st.quiz = { order, k: 0, shown: false };
  }

  function spotPanel() {
    const q = st.quiz, n = q.order[q.k], l = label(n), last = q.k === q.order.length - 1;
    const reveal = h('button', { type: 'button', class: 'btn btn-primary', text: 'Reveal', onclick: () => {
      q.shown = true; render({ stage: false }); paint(); announce(`Marker ${n}: ${l.t}`);
      $('.fr-next', work)?.focus();
    } });
    const next = h('button', { type: 'button', class: `fr-next btn ${q.shown ? 'btn-primary' : 'btn-quiet'}`,
      text: last ? (q.shown ? 'Start again' : 'Skip to the end') : (q.shown ? 'Next marker' : 'Skip'),
      onclick: () => {
        if (last && q.shown) newQuiz(); else if (last) { q.shown = true; } else { q.k += 1; q.shown = false; }
        render(); paint();
        ($('.fr-quiz .btn-primary', work) || $('.fr-next', work))?.focus();
        announce(q.shown ? `Marker ${q.order[q.k]}: ${label(q.order[q.k]).t}` : `Marker ${q.order[q.k]}. What is it?`);
      } });
    return [h('div', { class: 'fr-quiz' },
      h('p', { class: 'fr-quiz-k' }, h('span', { text: 'Spot the marker' }), h('span', { class: 'tnum', text: `${q.k + 1} of ${q.order.length}` })),
      h('ol', { class: 'fr-quiz-dots', 'aria-hidden': 'true' },
        q.order.map((_, k) => h('li', { class: k < q.k || (k === q.k && q.shown) ? 'is-done' : k === q.k ? 'is-now' : null }))),
      h('p', { class: 'fr-quiz-q', text: `What is at marker ${n}?` }),
      q.shown ? h('div', { class: 'fr-answer' }, h('p', { class: 'fr-answer-t', text: l.t }), l.note ? h('p', { class: 'fr-answer-n', text: l.note }) : null)
        : h('p', { class: 'fr-detail-hint', text: 'Name it to yourself first, then reveal the label and its note from the case.' }),
      h('div', { class: 'fr-quiz-actions' }, q.shown ? null : reveal, next))];
  }

  /* ---------- Reading notes ---------- */
  function renderReading() {
    const c = cur();
    $('.fr-read-case').textContent = c.title;
    $('.fr-text').innerHTML = c.paras.map(p => `<p>${p}</p>`).join('');
    $('.fr-howto').hidden = !c.reading.length;
    $('.fr-steps').innerHTML = c.reading.map(s => `<li>${s}</li>`).join('');
    const check = $('.fr-check');
    check.hidden = !c.questions.length;
    check.replaceChildren(h('h3', { text: 'Check yourself' }), ...c.questions.map(q =>
      h('details', { class: 'fr-q' }, h('summary', { text: q.q }), h('p', {}, h('strong', { text: q.a }), q.why))));
    $('.fr-links').innerHTML = `<li><a class="more" href="/atlas/">Find these structures in the atlas ${ARROW}</a></li>` +
      c.links.map(l => `<li><a class="more" href="${esc(l.href)}">${esc(l.t)} ${ARROW}</a></li>`).join('');
    const refs = $('.fr-refs');
    refs.hidden = !c.refs.length;
    refs.innerHTML = c.refs.map(r => `<li><a href="${esc(r.u)}">${esc(r.t)}</a></li>`).join('');
  }

  /* ---------- Whole view ---------- */
  function render({ stage: withStage = true } = {}) {
    const c = cur();
    if (withStage) renderStage();
    $('.fr-title').textContent = c.title;
    $('.fr-meta').textContent = [c.modality, c.plane, c.region, c.finding].filter(b => b && b !== 'Projection' && b !== 'Unspecified').join(' · ');
    $('.fr-sum').textContent = c.summary;
    work.replaceChildren(...(st.mode === 'spot' ? spotPanel() : st.mode === 'compare' ? comparePanel() : studyPanel()));
    if (withStage && st.mode === 'spot') paint();
  }

  function announce(text) { live.textContent = ''; requestAnimationFrame(() => { live.textContent = text; }); }

  function setMode(mode) {
    if (mode === 'compare' && !cur().compare) mode = 'study';
    st.mode = mode; st.pinned = null; st.hover = null;
    if (mode === 'spot') newQuiz();
    modes.forEach(m => { m.checked = m.value === mode; });
    render(); paint();
  }

  function show(i, { focus = false, initial = false } = {}) {
    st.i = (i + cases.length) % cases.length;
    const c = cur();
    rail.forEach((b, k) => {
      const on = k === st.i;
      b.setAttribute('aria-pressed', String(on));
      b.tabIndex = on ? 0 : -1;
    });
    const btn = rail[st.i];
    if (focus) btn.focus({ preventScroll: true });
    keepInView(btn);
    compareInput.disabled = !c.compare;
    count.textContent = `${st.i + 1} / ${cases.length}`;
    if (st.mode === 'compare' && !c.compare) st.mode = 'study';
    setMode(st.mode);
    renderReading();
    if (!initial && history.replaceState) history.replaceState(null, '', `#${c.id}`);
    if (!initial) announce(`${c.title}. ${c.modality}. ${c.labels.length} labels.`);
  }

  function keepInView(btn) {
    const li = btn.parentElement, horizontal = getComputedStyle(railList).flexDirection === 'row';
    const behavior = reduced.matches ? 'auto' : 'smooth';
    if (horizontal) {
      const pad = parseFloat(getComputedStyle(railList).paddingLeft) || 0;
      const left = li.offsetLeft - railList.offsetLeft, right = left + li.offsetWidth;
      if (left - pad < railList.scrollLeft) railList.scrollTo({ left: left - pad, behavior });
      else if (right + pad > railList.scrollLeft + railList.clientWidth) railList.scrollTo({ left: right + pad - railList.clientWidth, behavior });
    } else {
      const top = li.offsetTop - railList.offsetTop, bottom = top + li.offsetHeight;
      if (top < railList.scrollTop) railList.scrollTo({ top, behavior });
      else if (bottom > railList.scrollTop + railList.clientHeight) railList.scrollTo({ top: bottom - railList.clientHeight, behavior });
    }
  }

  /* ---------- Events ---------- */
  rail.forEach((b, k) => b.addEventListener('click', () => show(k)));
  railList.addEventListener('keydown', e => {
    const k = rail.indexOf(document.activeElement);
    if (k < 0) return;
    const to = { ArrowDown: k + 1, ArrowRight: k + 1, ArrowUp: k - 1, ArrowLeft: k - 1, Home: 0, End: rail.length - 1 }[e.key];
    if (to == null) return;
    e.preventDefault();
    show(Math.max(0, Math.min(rail.length - 1, to)), { focus: true });
  });
  $$('.fr-step [data-step]').forEach(b => b.addEventListener('click', () => show(st.i + Number(b.dataset.step))));
  modes.forEach(m => m.addEventListener('change', () => { if (m.checked) setMode(m.value); }));

  stage.addEventListener('pointerover', e => {
    const p = e.target.closest('.fr-pin');
    if (p && e.pointerType !== 'touch' && st.mode !== 'spot') hover(Number(p.dataset.n));
  });
  stage.addEventListener('pointerout', e => { if (e.target.closest('.fr-pin') && st.mode !== 'spot') hover(null); });
  stage.addEventListener('click', e => {
    const p = e.target.closest('.fr-pin');
    if (p && st.mode !== 'spot') pin(Number(p.dataset.n));
  });
  root.addEventListener('keydown', e => {
    if (e.key === 'Escape' && st.pinned != null) { st.pinned = null; st.hover = null; paint(); }
  });
  addEventListener('hashchange', () => {
    const k = cases.findIndex(c => `#${c.id}` === location.hash);
    if (k >= 0 && k !== st.i) show(k);
  });

  const start = cases.findIndex(c => `#${c.id}` === location.hash);
  root.classList.add('is-live');
  show(start >= 0 ? start : 0, { initial: true });
})();
