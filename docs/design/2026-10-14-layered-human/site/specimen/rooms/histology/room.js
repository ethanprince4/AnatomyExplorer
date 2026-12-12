/* /histology/: the slide bench (choose, magnify, name, test), the look-alike tabs and the name-the-tissue quiz.
   Slide data comes from #hx-data, generated from the app's histology catalog. */
(function () {
  'use strict';

  var root = document.querySelector('[data-hx]');
  var dataEl = document.getElementById('hx-data');
  if (!root || !dataEl) return;
  var D = JSON.parse(dataEl.textContent);
  var slides = D.slides, byId = {};
  slides.forEach(function (sl, i) { sl.index = i; byId[sl.id] = sl; });
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  var MAX = 3;

  function $(sel, el) { return (el || root).querySelector(sel); }
  function $$(sel, el) { return Array.prototype.slice.call((el || root).querySelectorAll(sel)); }
  function esc(t) { return String(t).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function shuffle(a) { for (var i = a.length - 1; i > 0; i--) { var j = Math.floor(Math.random() * (i + 1)), t = a[i]; a[i] = a[j]; a[j] = t; } return a; }
  function lc(t) { return /^Purkinje/.test(t) ? t : t.charAt(0).toLowerCase() + t.slice(1); }
  function creditHtml(c) {
    var lic = c.licenseUrl ? '<a href="' + esc(c.licenseUrl) + '">' + esc(c.license) + '</a>' : esc(c.license);
    return esc(c.author) + ' · ' + lic + ' · <a href="' + esc(c.source) + '">Wikimedia Commons</a>';
  }
  var CHECK = '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';
  var CROSS = '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7L7 17"/></svg>';

  var bench = $('.hx-bench'), frame = $('.hx-frame'), viewport = $('.hx-viewport'), plane = $('.hx-plane'),
    img = $('.hx-img'), pinsBox = $('.hx-pins'), tag = $('.hx-tag'), zoom = $('#hx-zoom'), zval = $('.hx-zval'),
    resetBtn = $('[data-hx-reset]'), statusEl = $('[data-hx-status]'), nameEl = $('.hx-name'), titleEl = $('.hx-title'),
    keyEl = $('.hx-key'), exploreBox = $('.hx-explore'), testBox = $('.hx-test'), askName = $('.hx-ask-name'),
    askLead = $('.hx-ask-lead'), feedback = $('.hx-feedback'), showBtn = $('.hx-skip'), nextBtn = $('.hx-next'),
    creditEl = $('.hx-label .hx-credit'), descEl = $('.hx-desc'), sumEl = $('.hx-summary'), featsEl = $('.hx-feats'),
    modelLink = $('.hx-model'), posEl = $('[data-hx-pos]'), groupsEl = $('.hx-groups');
  var trayLinks = $$('.hx-slide');

  var cur = slides[0], mode = 'explore', test = null;
  var vw = 0, vh = 0, s = 1, tx = 0, ty = 0, anim = 0;
  var active = -1, hover = -1;

  function say(text) {
    statusEl.textContent = '';
    window.setTimeout(function () { statusEl.textContent = text; }, 40);
  }

  /* ---------- Geometry: the viewport is fitted to the slide; the plane zooms inside it ---------- */
  function layout() {
    var ar = cur.w / cur.h, fw = frame.clientWidth, w, h;
    if (getComputedStyle(frame).getPropertyValue('--hx-fit').trim() === 'width') {
      w = fw; h = w / ar;
      var cap = window.innerHeight * 0.62;
      if (h > cap) { h = cap; w = h * ar; }
      frame.style.height = Math.round(h) + 'px';
    } else {
      frame.style.height = '';
      w = Math.min(fw, frame.clientHeight * ar); h = w / ar;
    }
    var k = vw ? w / vw : 1;
    vw = Math.max(1, Math.round(w)); vh = Math.max(1, Math.round(h));
    viewport.style.width = vw + 'px';
    viewport.style.height = vh + 'px';
    tx *= k; ty *= k;
    clampPan(); apply();
  }
  function clampPan() {
    tx = Math.min(0, Math.max(vw - vw * s, tx));
    ty = Math.min(0, Math.max(vh - vh * s, ty));
  }
  function pinXY(i) { var l = cur.labels[i]; return [l.x * vw * s + tx, l.y * vh * s + ty]; }
  function apply() {
    plane.style.transform = 'translate(' + tx.toFixed(2) + 'px,' + ty.toFixed(2) + 'px) scale(' + s.toFixed(4) + ')';
    var pins = pinsBox.children;
    for (var i = 0; i < pins.length; i++) {
      var p = pinXY(i), out = p[0] < -2 || p[1] < -2 || p[0] > vw + 2 || p[1] > vh + 2;
      pins[i].style.transform = 'translate(' + p[0].toFixed(1) + 'px,' + p[1].toFixed(1) + 'px)';
      pins[i].classList.toggle('is-off', out);
      pins[i].tabIndex = out ? -1 : 0;
    }
    zoom.value = Math.round(s * 100);
    zval.textContent = s.toFixed(1) + '×';
    zoom.setAttribute('aria-valuetext', s.toFixed(1) + ' times');
    resetBtn.disabled = s <= 1.001;
    viewport.classList.toggle('is-zoomed', s > 1.001);
    placeTag();
  }
  function go(ns, ntx, nty, animate) {
    ns = Math.max(1, Math.min(MAX, ns));
    var ex = Math.min(0, Math.max(vw - vw * ns, ntx)), ey = Math.min(0, Math.max(vh - vh * ns, nty));
    window.cancelAnimationFrame(anim);
    if (!animate || reduce.matches) { s = ns; tx = ex; ty = ey; apply(); return; }
    var s0 = s, x0 = tx, y0 = ty, t0 = performance.now(), dur = 720;
    function step(now) {
      var p = Math.min(1, (now - t0) / dur), e = p === 1 ? 1 : 1 - Math.pow(2, -10 * p);
      s = s0 * Math.pow(ns / s0, e); tx = x0 + (ex - x0) * e; ty = y0 + (ey - y0) * e;
      apply();
      if (p < 1) anim = window.requestAnimationFrame(step);
    }
    anim = window.requestAnimationFrame(step);
  }
  function zoomAt(ns, cx, cy, animate) {
    ns = Math.max(1, Math.min(MAX, ns));
    if (cx == null) { cx = vw / 2; cy = vh / 2; }
    var px = (cx - tx) / s, py = (cy - ty) / s;
    go(ns, cx - px * ns, cy - py * ns, animate);
  }
  function centerOn(i) {
    var l = cur.labels[i], ns = Math.max(s, 2);
    go(ns, vw / 2 - l.x * vw * ns, vh / 2 - l.y * vh * ns, true);
  }

  /* ---------- The name tag beside a marker; in Test mode a missed marker keeps a crossed tag with its real name ---------- */
  function named(i) { return mode !== 'test' || (test && (test.found[cur.labels[i].t] || test.miss === i)); }
  function placeTag() {
    var miss = mode === 'test' && test ? test.miss : -1;
    var i = hover >= 0 ? hover : active >= 0 ? active : miss;
    var pin = i >= 0 ? pinsBox.children[i] : null;
    if (!pin || pin.classList.contains('is-off') || !named(i)) { tag.hidden = true; return; }
    tag.classList.toggle('is-miss', i === miss);
    tag.innerHTML = (i === miss ? CROSS : '') + esc(cur.labels[i].t);
    tag.hidden = false;
    var p = pinXY(i), tw = tag.offsetWidth, th = tag.offsetHeight;
    var left = p[0] < vw * 0.6 ? p[0] + 18 : p[0] - 18 - tw;
    left = Math.max(6, Math.min(vw - tw - 6, left));
    var top = Math.max(6, Math.min(vh - th - 6, p[1] - th / 2));
    tag.style.transform = 'translate(' + Math.round(left) + 'px,' + Math.round(top) + 'px)';
  }
  function setActive(i, announce) {
    active = i;
    $$('.hx-pin', pinsBox).forEach(function (p, k) { p.classList.toggle('is-active', k === i); });
    $$('.hx-key-btn', keyEl).forEach(function (b, k) {
      b.classList.toggle('is-active', k === i);
      b.setAttribute('aria-pressed', k === i ? 'true' : 'false');
    });
    placeTag();
    if (announce && i >= 0 && named(i)) say(cur.labels[i].t);
  }

  /* ---------- Rendering a slide ---------- */
  function pinLabel(i) { return mode === 'test' && !named(i) ? 'Marker ' + (i + 1) : (i + 1) + '. ' + cur.labels[i].t; }
  function buildMarkers() {
    pinsBox.textContent = ''; keyEl.textContent = '';
    cur.labels.forEach(function (l, i) {
      var pin = document.createElement('button');
      pin.type = 'button'; pin.className = 'hx-pin'; pin.dataset.hxFeature = i;
      pin.setAttribute('aria-label', pinLabel(i));
      pin.innerHTML = '<span aria-hidden="true">' + (i + 1) + '</span>';
      pinsBox.appendChild(pin);
      var li = document.createElement('li');
      li.innerHTML = '<button class="hx-key-btn" type="button" data-hx-feature="' + i + '" aria-pressed="false">' +
        '<span class="hx-num" aria-hidden="true">' + (i + 1) + '</span><span class="hx-key-name">' + esc(l.t) + '</span></button>';
      keyEl.appendChild(li);
    });
  }
  function refreshPinLabels() {
    $$('.hx-pin', pinsBox).forEach(function (p, i) {
      p.setAttribute('aria-label', pinLabel(i));
      p.classList.toggle('is-found', mode === 'test' && !!(test && test.found[cur.labels[i].t]));
    });
  }
  function select(id, opts) {
    var sl = byId[id];
    if (!sl) return;
    opts = opts || {};
    window.cancelAnimationFrame(anim);
    var changed = sl !== cur;
    cur = sl; active = hover = -1; s = 1; tx = ty = 0;
    if (img.getAttribute('src') !== sl.src) {
      viewport.classList.add('is-loading');
      img.removeAttribute('srcset');
      img.width = sl.w; img.height = sl.h;
      img.src = sl.src;
    }
    img.alt = sl.title;
    viewport.setAttribute('aria-label', sl.name + ' slide. Arrow keys move, plus and minus magnify.');
    nameEl.textContent = sl.name;
    titleEl.textContent = sl.title;
    buildMarkers();
    descEl.textContent = sl.desc;
    sumEl.textContent = sl.summary;
    featsEl.textContent = '';
    sl.features.forEach(function (f) { var li = document.createElement('li'); li.textContent = f; featsEl.appendChild(li); });
    if (sl.model) {
      modelLink.hidden = false;
      modelLink.href = '/models/#' + sl.model;
      modelLink.querySelector('span').textContent = D.models[sl.model];
    } else modelLink.hidden = true;
    creditEl.innerHTML = creditHtml(sl.credit) + '. Resized for the web; study markers are a separate overlay.';
    trayLinks.forEach(function (a) {
      var on = a.getAttribute('data-hx-slide') === sl.id;
      if (on) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current');
      a.tabIndex = on ? 0 : -1;
    });
    posEl.textContent = sl.index + 1;
    if (mode === 'test') startTest(); else refreshPinLabels();
    layout();
    if (opts.hash) history.replaceState(null, '', '#' + sl.id);
    if (opts.reveal) revealThumb(sl.id);
    if (changed && !opts.quiet) say(sl.name + ', slide ' + (sl.index + 1) + ' of ' + slides.length + '. ' + sl.labels.length + ' features.');
  }
  function loaded() { viewport.classList.remove('is-loading'); }
  img.addEventListener('load', loaded);
  img.addEventListener('error', function () {
    viewport.classList.remove('is-loading');
    say('The slide image could not load.');
  });

  /* ---------- Explore and test ---------- */
  function setMode(m) {
    mode = m;
    $$('[data-hx-mode]').forEach(function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-hx-mode') === m ? 'true' : 'false'); });
    exploreBox.hidden = m !== 'explore';
    testBox.hidden = m !== 'test';
    root.classList.toggle('is-test', m === 'test');
    setActive(-1);
    if (m === 'test') { go(1, 0, 0, true); startTest(); say('Test yourself. Find the ' + lc(test.queue[0]) + '.'); }
    else { if (test) clearMiss(); test = null; refreshPinLabels(); say('Explore. Choose a feature to find it.'); }
  }
  function startTest() {
    var names = [];
    cur.labels.forEach(function (l) { if (names.indexOf(l.t) < 0) names.push(l.t); });
    test = { queue: shuffle(names), i: 0, right: 0, tries: 0, found: {}, miss: -1, done: false };
    feedback.removeAttribute('data-kind');
    feedback.textContent = 'Choose its marker on the slide.';
    nextBtn.hidden = true; showBtn.hidden = false;
    refreshPinLabels(); setActive(-1); ask();
  }
  function ask() {
    if (test.i >= test.queue.length) { finish(); return; }
    test.tries = 0;
    askLead.textContent = test.i ? 'Next, find the' : 'Find the';
    askName.textContent = test.queue[test.i];
  }
  function score() { return test.right + ' of ' + test.queue.length + ' on the first try'; }
  function nextLine() { return test.i < test.queue.length ? ' Next, find the ' + lc(test.queue[test.i]) + '.' : ' All found, ' + score() + '.'; }
  function finish() {
    test.done = true;
    askLead.textContent = 'All ' + test.queue.length + ' found.';
    askName.textContent = score();
    var refocus = document.activeElement === showBtn;
    showBtn.hidden = true; nextBtn.hidden = false;
    if (refocus) nextBtn.focus({ preventScroll: true });
  }
  function markFound(name) {
    test.found[name] = true;
    refreshPinLabels();
  }
  /* One verdict at a time: right (check), miss (cross) or shown by Show me (not scored). Returns the sentence for say(). */
  function tell(kind, head, rest) {
    feedback.setAttribute('data-kind', kind);
    feedback.innerHTML = (kind === 'right' ? CHECK : kind === 'miss' ? CROSS : '') +
      '<span><strong class="hx-fb-h">' + esc(head) + '</strong> ' + esc(rest) + '</span>';
    return head + ' ' + rest;
  }
  function clearMiss() {
    if (test.miss < 0) return;
    var pin = pinsBox.children[test.miss];
    if (pin) pin.classList.remove('is-wrong');
    test.miss = -1;
  }
  /* Keep the slide and the verdict on screen together: scroll the least needed, and never push the slide's top under the header. */
  function keepInView() {
    var top = parseFloat(getComputedStyle(bench).scrollMarginTop) || 0;
    var a = frame.getBoundingClientRect(), b = feedback.getBoundingClientRect();
    var lo = Math.min(a.top, b.top), hi = Math.max(a.bottom, b.bottom), dy = 0;
    if (hi > window.innerHeight) dy = hi - window.innerHeight + 12;
    if (lo - dy < top) dy = lo - top;
    if (Math.abs(dy) > 2) window.scrollBy({ top: dy, behavior: reduce.matches ? 'auto' : 'smooth' });
  }
  function answer(i) {
    var got = cur.labels[i].t;
    if (test.done || test.found[got] && got !== test.queue[test.i]) { setActive(i, true); return; }
    var want = test.queue[test.i];
    clearMiss();
    if (got === want) {
      if (test.tries === 0) test.right++;
      markFound(want);
      setActive(i);
      test.i++;
      var msg = tell('right', 'Right.', 'Marker ' + (i + 1) + ' is the ' + lc(want) + '.');
      ask();
      say(msg + nextLine());
    } else {
      test.tries++;
      test.miss = i;
      var pin = pinsBox.children[i];
      pin.classList.remove('is-wrong'); void pin.offsetWidth; pin.classList.add('is-wrong');
      setActive(-1);
      say(tell('miss', 'Not the ' + lc(want) + '.', 'Marker ' + (i + 1) + ' is the ' + lc(got) + '. Try another marker.'));
    }
    keepInView();
  }
  showBtn.addEventListener('click', function () {
    if (!test || test.done) return;
    var want = test.queue[test.i], i = -1;
    cur.labels.some(function (l, k) { if (l.t === want) { i = k; return true; } return false; });
    clearMiss();
    markFound(want);
    setActive(i);
    centerOn(i);
    test.i++;
    var msg = tell('shown', 'Shown, not scored.', 'Marker ' + (i + 1) + ' is the ' + lc(want) + '.');
    ask();
    say(msg + nextLine());
    keepInView();
  });
  nextBtn.addEventListener('click', function () {
    select(slides[(cur.index + 1) % slides.length].id, { hash: true, reveal: true });
    var first = pinsBox.querySelector('.hx-pin');
    if (first) first.focus({ preventScroll: true });
  });
  $$('[data-hx-mode]').forEach(function (b) {
    b.addEventListener('click', function () { if (b.getAttribute('data-hx-mode') !== mode) setMode(b.getAttribute('data-hx-mode')); });
  });

  /* ---------- Markers and key ---------- */
  pinsBox.addEventListener('click', function (e) {
    var pin = e.target.closest('.hx-pin');
    if (!pin) return;
    var i = +pin.dataset.hxFeature;
    if (mode === 'test') answer(i);
    else setActive(active === i ? -1 : i, true);
  });
  pinsBox.addEventListener('pointerover', function (e) {
    var pin = e.target.closest('.hx-pin');
    if (pin && e.pointerType === 'mouse') { hover = +pin.dataset.hxFeature; placeTag(); }
  });
  pinsBox.addEventListener('pointerout', function (e) {
    if (e.target.closest('.hx-pin')) { hover = -1; placeTag(); }
  });
  pinsBox.addEventListener('focusin', function (e) {
    var pin = e.target.closest('.hx-pin');
    if (pin && pin.matches(':focus-visible')) { hover = +pin.dataset.hxFeature; placeTag(); }
  });
  pinsBox.addEventListener('focusout', function () { hover = -1; placeTag(); });
  keyEl.addEventListener('click', function (e) {
    var b = e.target.closest('.hx-key-btn');
    if (!b) return;
    var i = +b.dataset.hxFeature;
    if (active === i) { setActive(-1); return; }
    setActive(i, true);
    centerOn(i);
  });
  keyEl.addEventListener('pointerover', function (e) {
    var b = e.target.closest('.hx-key-btn');
    if (b && e.pointerType === 'mouse') { hover = +b.dataset.hxFeature; placeTag(); }
  });
  keyEl.addEventListener('pointerout', function () { hover = -1; placeTag(); });

  /* ---------- Zoom controls ---------- */
  zoom.addEventListener('input', function () { zoomAt(zoom.value / 100, null, null, false); });
  $$('[data-hx-zoom]').forEach(function (b) {
    b.addEventListener('click', function () { zoomAt(s + (b.getAttribute('data-hx-zoom') === 'in' ? 0.5 : -0.5), null, null, true); });
  });
  resetBtn.addEventListener('click', function () { go(1, 0, 0, true); viewport.focus({ preventScroll: true }); });

  /* ---------- Drag, pinch, double-tap, ctrl+wheel and keys on the slide ---------- */
  var pts = {}, npts = 0, drag = null, pinch = null, lastTap = { t: 0, x: 0, y: 0 };
  function local(e) { var r = viewport.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  function pinchState() {
    var ids = Object.keys(pts), a = pts[ids[0]], b = pts[ids[1]];
    return { d: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, c: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] };
  }
  viewport.addEventListener('pointerdown', function (e) {
    if (e.target.closest('.hx-pin') || (e.pointerType === 'mouse' && e.button !== 0)) return;
    pts[e.pointerId] = local(e); npts++;
    try { viewport.setPointerCapture(e.pointerId); } catch (err) { /* capture is optional */ }
    window.cancelAnimationFrame(anim);
    if (npts === 2) { var p = pinchState(); pinch = { d: p.d, s: s, c: p.c }; drag = null; }
    else if (npts === 1) drag = { x: pts[e.pointerId][0], y: pts[e.pointerId][1], tx: tx, ty: ty, moved: false };
  });
  viewport.addEventListener('pointermove', function (e) {
    if (!(e.pointerId in pts)) return;
    pts[e.pointerId] = local(e);
    if (pinch && npts >= 2) {
      var p = pinchState();
      zoomAt(pinch.s * p.d / pinch.d, p.c[0], p.c[1], false);
      tx += p.c[0] - pinch.c[0]; ty += p.c[1] - pinch.c[1]; pinch.c = p.c;
      clampPan(); apply();
    } else if (drag) {
      var q = pts[e.pointerId], dx = q[0] - drag.x, dy = q[1] - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
      if (s > 1.001 && drag.moved) {
        tx = drag.tx + dx; ty = drag.ty + dy;
        clampPan(); apply();
        viewport.classList.add('is-dragging');
      }
    }
  });
  function endPointer(e) {
    if (!(e.pointerId in pts)) return;
    var q = pts[e.pointerId];
    delete pts[e.pointerId]; npts--;
    viewport.classList.remove('is-dragging');
    if (npts < 2) pinch = null;
    if (npts === 0) {
      if (drag && !drag.moved && e.type === 'pointerup') {
        var now = performance.now();
        if (now - lastTap.t < 320 && Math.hypot(q[0] - lastTap.x, q[1] - lastTap.y) < 30) {
          zoomAt(s < 1.5 ? 2 : s < 2.5 ? 3 : 1, q[0], q[1], true);
          lastTap.t = 0;
        } else {
          lastTap = { t: now, x: q[0], y: q[1] };
          if (mode === 'explore' && active >= 0) setActive(-1);
        }
      }
      drag = null;
    }
  }
  viewport.addEventListener('pointerup', endPointer);
  viewport.addEventListener('pointercancel', endPointer);
  viewport.addEventListener('wheel', function (e) {
    if (!e.ctrlKey) return;
    e.preventDefault();
    var p = local(e);
    zoomAt(s * Math.exp(-e.deltaY * 0.01), p[0], p[1], false);
  }, { passive: false });
  viewport.addEventListener('keydown', function (e) {
    if (e.target !== viewport) return;
    var step = 64, k = e.key;
    if (k === 'ArrowLeft') go(s, tx + step, ty, false);
    else if (k === 'ArrowRight') go(s, tx - step, ty, false);
    else if (k === 'ArrowUp') go(s, tx, ty + step, false);
    else if (k === 'ArrowDown') go(s, tx, ty - step, false);
    else if (k === '+' || k === '=') zoomAt(s + 0.5, null, null, true);
    else if (k === '-' || k === '_') zoomAt(s - 0.5, null, null, true);
    else if (k === '0') go(1, 0, 0, true);
    else if (k === 'Escape') setActive(-1);
    else return;
    e.preventDefault();
  });
  if (window.ResizeObserver) new ResizeObserver(function () { layout(); }).observe(frame);
  else window.addEventListener('resize', layout, { passive: true });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(placeTag);

  /* ---------- The tray ---------- */
  function revealThumb(id) {
    var a = groupsEl.querySelector('[data-hx-slide="' + id + '"]');
    if (!a) return;
    var g = groupsEl.getBoundingClientRect(), r = a.getBoundingClientRect();
    if (r.left < g.left + 8 || r.right > g.right - 8) {
      groupsEl.scrollTo({ left: groupsEl.scrollLeft + r.left - g.left - (g.width - r.width) / 2, behavior: reduce.matches ? 'auto' : 'smooth' });
    }
  }
  trayLinks.forEach(function (a) {
    a.addEventListener('click', function (e) {
      e.preventDefault();
      select(a.getAttribute('data-hx-slide'), { hash: true, reveal: true });
    });
    a.addEventListener('pointerenter', function () { var sl = byId[a.getAttribute('data-hx-slide')]; (new Image()).src = sl.src; });
  });
  groupsEl.addEventListener('keydown', function (e) {
    var i = trayLinks.indexOf(document.activeElement);
    if (i < 0) return;
    var j = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? i + 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? i - 1 :
      e.key === 'Home' ? 0 : e.key === 'End' ? trayLinks.length - 1 : null;
    if (e.key === ' ') { e.preventDefault(); trayLinks[i].click(); return; }
    if (j === null) return;
    e.preventDefault();
    j = (j + trayLinks.length) % trayLinks.length;
    trayLinks.forEach(function (a, k) { a.tabIndex = k === j ? 0 : -1; });
    trayLinks[j].focus();
    revealThumb(trayLinks[j].getAttribute('data-hx-slide'));
  });
  var scrollBtns = $$('[data-hx-scroll]');
  function trayEnds() {
    var max = groupsEl.scrollWidth - groupsEl.clientWidth;
    scrollBtns[0].disabled = groupsEl.scrollLeft <= 2;
    scrollBtns[1].disabled = groupsEl.scrollLeft >= max - 2;
    root.classList.toggle('hx-tray-fits', max <= 2);
  }
  scrollBtns.forEach(function (b) {
    b.addEventListener('click', function () {
      groupsEl.scrollBy({ left: +b.getAttribute('data-hx-scroll') * groupsEl.clientWidth * 0.8, behavior: reduce.matches ? 'auto' : 'smooth' });
    });
  });
  groupsEl.addEventListener('scroll', trayEnds, { passive: true });
  window.addEventListener('resize', trayEnds, { passive: true });

  /* ---------- Opening a slide from elsewhere on the page ---------- */
  function openOnBench(id) {
    select(id, { hash: true, reveal: true });
    bench.scrollIntoView({ behavior: reduce.matches ? 'auto' : 'smooth', block: 'start' });
    viewport.focus({ preventScroll: true });
  }
  root.addEventListener('click', function (e) {
    var a = e.target.closest('[data-hx-open]');
    if (!a) return;
    e.preventDefault();
    openOnBench(a.getAttribute('data-hx-open'));
  });
  window.addEventListener('hashchange', function () {
    var id = location.hash.slice(1);
    if (byId[id] && id !== cur.id) select(id, { reveal: true });
  });

  /* ---------- Look-alike tabs ---------- */
  var tabs = $$('.hx-tab');
  function showTab(t, focus) {
    tabs.forEach(function (x) {
      var on = x === t;
      x.setAttribute('aria-selected', on ? 'true' : 'false');
      x.tabIndex = on ? 0 : -1;
      document.getElementById(x.getAttribute('aria-controls')).hidden = !on;
    });
    if (focus) t.focus();
  }
  tabs.forEach(function (t, i) {
    t.addEventListener('click', function () { showTab(t); });
    t.addEventListener('keydown', function (e) {
      var j = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : null;
      if (j === null) return;
      e.preventDefault();
      showTab(tabs[(j + tabs.length) % tabs.length], true);
    });
  });
  if (tabs.length) showTab(tabs[0]);

  /* ---------- Name the tissue ---------- */
  var quizEl = $('.hx-quiz');
  var quiz = { order: shuffle(slides.slice()), i: 0, right: 0, total: 0, answered: false };
  var qImg = $('.hx-quiz-img img'), qCredit = $('.hx-quiz-fig .hx-credit'), qOpts = $('.hx-opts'),
    qVerdict = $('.hx-verdict'), qNext = $('.hx-quiz-next'), qOpen = $('.hx-quiz-open');
  function quizShow() {
    var sl = quiz.order[quiz.i % quiz.order.length];
    quiz.answered = false;
    var pool = slides.filter(function (x) { return x !== sl; });
    var same = shuffle(pool.filter(function (x) { return x.group === sl.group; }));
    var picks = same.slice(0, 1);
    shuffle(pool).forEach(function (x) { if (picks.length < 3 && picks.indexOf(x) < 0) picks.push(x); });
    var opts = shuffle([sl].concat(picks));
    quizEl.classList.add('is-loading');
    qImg.onload = function () { quizEl.classList.remove('is-loading'); };
    qImg.src = sl.small;
    qImg.alt = 'Unlabelled micrograph to identify';
    qCredit.innerHTML = creditHtml(sl.credit);
    qOpts.textContent = '';
    opts.forEach(function (o) {
      var b = document.createElement('button');
      b.type = 'button'; b.className = 'hx-opt'; b.dataset.id = o.id;
      b.innerHTML = '<span class="hx-opt-name">' + esc(o.name) + '</span><span class="hx-opt-mark"></span>';
      qOpts.appendChild(b);
    });
    qVerdict.textContent = '';
    qNext.hidden = true; qOpen.hidden = true;
  }
  qOpts.addEventListener('click', function (e) {
    var b = e.target.closest('.hx-opt');
    if (!b || quiz.answered) return;
    var sl = quiz.order[quiz.i % quiz.order.length], ok = b.dataset.id === sl.id;
    quiz.answered = true; quiz.total++; if (ok) quiz.right++;
    $$('.hx-opt', qOpts).forEach(function (x) {
      var right = x.dataset.id === sl.id;
      x.setAttribute('aria-disabled', 'true');
      if (right) { x.classList.add('is-right'); x.querySelector('.hx-opt-mark').innerHTML = CHECK + '<span class="sr-only">Correct answer</span>'; }
      else if (x === b) { x.classList.add('is-wrong'); x.querySelector('.hx-opt-mark').innerHTML = CROSS + '<span class="sr-only">Your answer</span>'; }
    });
    qVerdict.innerHTML = '<p class="hx-verdict-h">' + (ok ? 'Right: ' : 'It is ') + esc(sl.name) + '.</p><p>What gives it away: ' +
      esc(sl.clue) + '.</p>';
    $('[data-hx-score]').textContent = quiz.right;
    $('[data-hx-total]').textContent = quiz.total;
    qOpen.hidden = false; qOpen.href = '#' + sl.id; qOpen.setAttribute('data-hx-open', sl.id);
    qNext.hidden = false; qNext.focus({ preventScroll: true });
  });
  qNext.addEventListener('click', function () {
    quiz.i++;
    if (quiz.i % quiz.order.length === 0) shuffle(quiz.order);
    quizShow();
    var first = qOpts.querySelector('.hx-opt');
    if (first) first.focus({ preventScroll: true });
  });

  /* ---------- Start ---------- */
  root.classList.add('is-ready');
  quizEl.hidden = false;
  var start = location.hash.slice(1);
  select(byId[start] ? start : slides[0].id, { quiet: true, reveal: !!byId[start] });
  if (img.complete && img.naturalWidth) loaded();
  quizShow();
  trayEnds();
}());
