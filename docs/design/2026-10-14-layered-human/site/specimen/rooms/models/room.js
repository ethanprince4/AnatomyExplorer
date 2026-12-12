/* /models/: search, system filter, one model on the stage at a time, shareable #model_key links, heart pins and
   stored-view plates. Without this script every model is listed in full. */
(function () {
  'use strict';
  var root = document.querySelector('[data-models-room]');
  if (!root) return;

  var stage = root.querySelector('[data-stage]');
  var grid = document.getElementById('mr-grid');
  var input = document.getElementById('mr-q');
  var clearBtn = root.querySelector('[data-clear]');
  var countEl = root.querySelector('[data-count]');
  var emptyEl = root.querySelector('[data-empty]');
  var emptyQ = root.querySelector('[data-empty-q]');
  var announce = root.querySelector('[data-announce]');
  var items = Array.prototype.slice.call(grid.children);
  var models = {};
  Array.prototype.forEach.call(stage.querySelectorAll('.mr-model'), function (a) { models[a.id] = a; });
  var DEFAULT = 'whole_heart';
  var ALIAS = {
    heart: 'whole_heart', kidney: 'kidney_nephron', nephron: 'kidney_nephron', eye: 'eyeball',
    lung: 'lung_acinus_review_v2', lung_acinus: 'lung_acinus_review_v2', thyroid: 'thyroid_parathyroid_review_v2',
    thyroid_follicles: 'thyroid_parathyroid_review_v2', esophagus: 'oesophagus_wall', oesophagus: 'oesophagus_wall',
    bone: 'compact_bone', skin: 'thin_skin', blood: 'blood_cells', liver: 'liver_lobule', stomach: 'stomach_wall',
    bladder: 'bladder_wall', trachea: 'trachea_wall', nerve: 'peripheral_nerve', muscle: 'skeletal_muscle'
  };
  var wide = window.matchMedia('(min-width: 1000px)');
  var still = window.matchMedia('(prefers-reduced-motion: reduce)');
  var current = null;
  var system = 'all';

  root.classList.add('is-live');
  root.querySelector('[data-tools]').hidden = false;
  Array.prototype.forEach.call(root.querySelectorAll('[data-views], [data-pinhint]'), function (v) { v.hidden = false; });
  // Figures with pins get a second caption line that names the pinned part right under the plate (see room.css).
  Array.prototype.forEach.call(root.querySelectorAll('[data-fig]'), function (fig) {
    if (!fig.querySelector('[data-pins]')) return;
    var cap = fig.querySelector('[data-cap]');
    var view = document.createElement('span');
    view.className = 'mr-viewcap-v';
    view.textContent = cap.textContent;
    var pinned = document.createElement('span');
    pinned.className = 'mr-viewcap-pin';
    cap.textContent = '';
    cap.appendChild(view);
    cap.appendChild(pinned);
  });

  function keyFromHash(hash) {
    var k = decodeURIComponent((hash || '').replace(/^#/, '')).trim().toLowerCase().replace(/^card-/, '');
    if (models[k]) return k;
    k = k.replace(/[\s-]+/g, '_');
    if (models[k]) return k;
    return ALIAS[k] || null;
  }

  function cardOf(key) { return document.getElementById('card-' + key); }

  function say(text) {
    announce.textContent = '';
    window.setTimeout(function () { announce.textContent = text; }, 30);
  }

  /* ---------- One model on the stage ---------- */
  function show(key, opts) {
    opts = opts || {};
    if (!models[key]) key = DEFAULT;
    if (key !== current) {
      if (current) models[current].classList.remove('is-current');
      models[key].classList.add('is-current');
      items.forEach(function (li) {
        var a = li.firstElementChild;
        if (li.dataset.key === key) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current');
      });
      current = key;
      stage.scrollTop = 0;
    }
    if (opts.announce) say(models[key].querySelector('.mr-title').textContent + ' shown');
    var narrow = opts.reveal && !wide.matches;
    if (narrow) models[key].scrollIntoView({ behavior: still.matches ? 'auto' : 'smooth', block: 'start' });
    // Focus follows a chosen card to the model's name; its "Back to the list" link returns to the card.
    if (opts.focus || narrow) models[key].querySelector('.mr-title').focus({ preventScroll: true });
  }

  function go(key, opts) {
    if (('#' + key) !== location.hash) history.pushState({ model: key }, '', '#' + key);
    show(key, opts);
  }

  root.addEventListener('click', function (e) {
    var a = e.target.closest('a');
    if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    if (a.classList.contains('mr-card') || a.hasAttribute('data-model-link')) {
      var key = keyFromHash(a.getAttribute('href'));
      if (!key) return;
      e.preventDefault();
      go(key, { reveal: true, focus: true });
      if (a.hasAttribute('data-model-link')) {
        var c = cardOf(key);
        if (c && !c.hidden && wide.matches) c.firstElementChild.scrollIntoView({ block: 'center' });
      }
    } else if (a.hasAttribute('data-back')) {
      e.preventDefault();
      var card = cardOf(current);
      var target = card && !card.hidden ? card.firstElementChild : input;
      target.scrollIntoView({ behavior: still.matches ? 'auto' : 'smooth', block: 'center' });
      target.focus({ preventScroll: true });
    }
  });

  // A shared link or a hash typed by hand. The browser scrolls to the article itself, sometimes after this script has
  // run, so settle the page now and once more when it has loaded: the stage already holds the model on wide screens;
  // on narrow ones the model is brought into view.
  function settle(key) {
    if (wide.matches) { window.scrollTo(0, 0); stage.scrollTop = 0; }
    else models[key].scrollIntoView({ block: 'start' });
  }
  // A hash that names no model (the jump to the list, say) leaves the stage as it is.
  function fromLocation(fresh, stateKey) {
    var key = keyFromHash(location.hash);
    show(key || stateKey || current || DEFAULT);
    if (fresh && key) {
      settle(key);
      if (document.readyState !== 'complete') window.addEventListener('load', function () { settle(key); }, { once: true });
    }
  }
  // Entries this page pushed carry their model; an entry without state is a new fragment navigation, whose own scroll
  // to the article can land after popstate, so it is settled again on hashchange.
  var fresh = false;
  window.addEventListener('popstate', function (e) {
    var stateKey = e.state && e.state.model;
    fresh = !stateKey;
    fromLocation(fresh, stateKey);
  });
  window.addEventListener('hashchange', function () {
    if (fresh && keyFromHash(location.hash)) settle(current);
    fresh = false;
  });

  /* ---------- Views and heart pins ---------- */
  root.addEventListener('click', function (e) {
    var view = e.target.closest('.mr-view');
    if (view) return pickView(view);
    var pin = e.target.closest('.mr-pin, .mr-key-btn');
    if (pin) return pickPin(pin.closest('.mr-model'), pin.dataset.pin);
  });

  function pickView(btn) {
    var fig = btn.closest('[data-fig]');
    var plate = fig.querySelector('.mr-plate');
    var img = plate.querySelector('img');
    var pins = fig.querySelector('[data-pins]');
    var labels = btn.closest('.mr-model').querySelector('[data-labels]');
    Array.prototype.forEach.call(fig.querySelectorAll('.mr-view'), function (b) {
      b.setAttribute('aria-pressed', b === btn ? 'true' : 'false');
    });
    var w = +btn.dataset.w, h = +btn.dataset.h;
    plate.style.setProperty('--ar', (w / h).toFixed(4));
    plate.classList.add('is-loading');
    img.onload = function () { plate.classList.remove('is-loading'); };
    img.width = w; img.height = h;
    img.alt = btn.dataset.alt;
    img.src = btn.dataset.src;
    if (img.complete) plate.classList.remove('is-loading');
    var cap = fig.querySelector('[data-cap]');
    (cap.querySelector('.mr-viewcap-v') || cap).textContent = btn.dataset.cap;
    var withPins = btn.hasAttribute('data-has-pins');
    if (pins) pins.hidden = !withPins;
    if (labels) labels.hidden = !withPins;
    namePinned(fig);
  }

  function pickPin(article, n) {
    var cap = article.querySelector('[data-pincap]');
    var already = article.querySelector('.mr-key-btn[data-pin="' + n + '"]').getAttribute('aria-pressed') === 'true';
    Array.prototype.forEach.call(article.querySelectorAll('.mr-pin, .mr-key-btn'), function (b) {
      b.setAttribute('aria-pressed', !already && b.dataset.pin === n ? 'true' : 'false');
    });
    cap.textContent = '';
    article.querySelector('[data-pinhint]').hidden = !already;
    if (!already) {
      var key = article.querySelector('.mr-key-btn[data-pin="' + n + '"]');
      var strong = document.createElement('strong');
      strong.textContent = key.dataset.name + '. ';
      cap.appendChild(strong);
      cap.appendChild(document.createTextNode(key.dataset.text));
    }
    namePinned(article.querySelector('[data-fig]'));
  }

  // The figure caption names the pinned part while its pins are shown; a view without pins, or no pin, shows the
  // view's own caption. A pin kept through another view is named again on the way back.
  function namePinned(fig) {
    var out = fig.querySelector('.mr-viewcap-pin');
    if (!out) return;
    var pins = fig.querySelector('[data-pins]');
    var on = !pins.hidden && pins.querySelector('.mr-pin[aria-pressed="true"]');
    fig.classList.toggle('is-pinned', !!on);
    out.textContent = '';
    if (!on) return;
    var num = document.createElement('span');
    num.className = 'mr-key-n';
    num.setAttribute('aria-hidden', 'true');
    num.textContent = on.dataset.pin;
    var name = document.createElement('span');
    name.textContent = fig.closest('.mr-model').querySelector('.mr-key-btn[data-pin="' + on.dataset.pin + '"]').dataset.name;
    out.appendChild(num);
    out.appendChild(name);
  }

  root.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && e.target.closest && e.target.closest('.mr-pin, .mr-key-btn')) {
      var art = e.target.closest('.mr-model');
      var on = art.querySelector('.mr-key-btn[aria-pressed="true"]');
      if (on) pickPin(art, on.dataset.pin);
    }
  });

  /* ---------- Search and system filter ---------- */
  function fold(s) {
    return s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/oe/g, 'e').replace(/ae/g, 'e');
  }
  items.forEach(function (li) {
    li._terms = fold(li.dataset.name + ' ' + li.dataset.terms + ' ' + li.dataset.views.replace(/\|/g, ' '));
    li._name = fold(li.dataset.name);
    li._views = li.dataset.views ? li.dataset.views.split('|') : [];
    li._hint = li.querySelector('.mr-hint');
  });

  function hintFor(li, words) {
    if (words.every(function (w) { return li._name.indexOf(w) >= 0; })) return null;
    for (var i = 0; i < li._views.length; i++) {
      var v = fold(li._views[i]);
      if (words.every(function (w) { return v.indexOf(w) >= 0; })) return ['View', li._views[i]];
    }
    // Otherwise the longest search word as it is spelled in the label, so the reader sees why the model matched.
    var w = words.slice().sort(function (a, b) { return b.length - a.length; })[0];
    var pattern = w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/e/g, '(?:[ao]e|e)');
    var m = new RegExp('[\\p{L}\\p{N}-]*' + pattern + '[\\p{L}\\p{N}-]*', 'iu').exec(li.dataset.terms);
    return m ? ['Mentions', m[0]] : null;
  }

  function apply() {
    var raw = input.value.trim();
    var words = fold(raw).split(/\s+/).filter(Boolean);
    clearBtn.hidden = !raw;
    var shown = 0;
    var perSystem = {};
    items.forEach(function (li) {
      var textOk = words.every(function (w) { return li._terms.indexOf(w) >= 0; });
      var systems = li.dataset.sys.split(' ');
      if (textOk) systems.forEach(function (s) { perSystem[s] = (perSystem[s] || 0) + 1; });
      var ok = textOk && (system === 'all' || systems.indexOf(system) >= 0);
      li.hidden = !ok;
      if (ok) shown++;
      var h = ok && words.length ? hintFor(li, words) : null;
      li._hint.hidden = !h;
      li._hint.textContent = '';
      if (h) {
        li._hint.appendChild(document.createTextNode(h[0] + ': '));
        var m = document.createElement('mark');
        m.textContent = h[1];
        li._hint.appendChild(m);
      }
    });
    var textTotal = 0;
    items.forEach(function (li) { if (words.every(function (w) { return li._terms.indexOf(w) >= 0; })) textTotal++; });
    Array.prototype.forEach.call(root.querySelectorAll('.mr-chip'), function (chip) {
      var v = chip.querySelector('input').value;
      var n = v === 'all' ? textTotal : (perSystem[v] || 0);
      chip.querySelector('.mr-n').textContent = n;
      chip.classList.toggle('is-empty', n === 0);
    });
    var noun = shown === 1 ? ' model' : ' models';
    var sysLabel = system === 'all' ? '' : ' in ' + root.querySelector('.mr-chip input[value="' + system + '"] + span').firstChild.textContent.trim().toLowerCase();
    countEl.textContent = (raw || system !== 'all')
      ? shown + noun + (raw ? ' matching \u201c' + raw + '\u201d' : '') + sysLabel
      : items.length + ' models';
    emptyEl.hidden = shown > 0;
    emptyQ.textContent = raw ? '\u201c' + raw + '\u201d' : 'this filter';
  }

  input.addEventListener('input', apply);
  input.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && input.value) { input.value = ''; apply(); }
    if (e.key === 'Enter') {
      var first = items.filter(function (li) { return !li.hidden; })[0];
      if (first) { e.preventDefault(); go(first.dataset.key, { announce: true, reveal: true }); }
    }
  });
  clearBtn.addEventListener('click', function () { input.value = ''; apply(); input.focus(); });
  root.querySelector('.mr-systems').addEventListener('change', function (e) { system = e.target.value; apply(); });
  root.querySelector('[data-reset]').addEventListener('click', function () {
    input.value = ''; system = 'all';
    root.querySelector('.mr-chip input[value="all"]').checked = true;
    apply(); input.focus();
  });
  document.addEventListener('keydown', function (e) {
    if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey) return;
    var t = e.target;
    if (t.isContentEditable || /^(input|textarea|select)$/i.test(t.tagName)) return;
    e.preventDefault();
    input.focus();
  });

  input.value = '';
  apply();
  fromLocation(true);
  history.replaceState({ model: current }, '', location.href);
})();
