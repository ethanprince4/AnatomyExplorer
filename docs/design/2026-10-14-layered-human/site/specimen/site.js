(function () {
  'use strict';
  var root = document.documentElement;
  var $ = function (s, c) { return (c || document).querySelector(s); };
  var $$ = function (s, c) { return Array.from((c || document).querySelectorAll(s)); };
  var SCHEMES = window.LH_SCHEMES.specimen.schemes;

  // Notify the home dissection when a saved wall changes its selection colour.
  function notifyWall(k) {
    document.dispatchEvent(new CustomEvent('wallchange', {detail: k}));
  }
  /* ---------- Scheme switcher ---------- */
  var schemeBtn = $('.scheme-btn'), schemePanel = $('#scheme-panel'), schemeList = $('.scheme-list');
  Object.keys(SCHEMES).forEach(function (k) {
    var s = SCHEMES[k];
    var lab = document.createElement('label');
    lab.className = 'scheme-opt';
    lab.innerHTML = '<input type="radio" name="scheme" value="' + k + '">' +
      '<span class="swatch" aria-hidden="true"></span><span class="nm"></span>' +
      '<svg class="i tick" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.2 4.2L19 7"/></svg>';
    var sw = lab.querySelector('.swatch');
    sw.style.setProperty('--sw-wall', s.stage_top);
    sw.style.setProperty('--sw-accent', s.accent);
    lab.querySelector('.nm').textContent = s.name;
    schemeList.appendChild(lab);
  });

  function applyScheme(k, save) {
    var s = SCHEMES[k];
    if (!s) return;
    root.setAttribute('data-scheme', k);
    root.setAttribute('data-mode', s.mode);
    var tc = $('meta[name="theme-color"]');
    if (tc) tc.setAttribute('content', s.stage_top);
    $('.scheme-name').textContent = s.name;
    schemeBtn.setAttribute('aria-label', 'Wall colour: ' + s.name);
    $$('input[name="scheme"]').forEach(function (r) { r.checked = r.value === k; });
    if (save) { try { localStorage.setItem('lh-specimen-scheme', k); } catch (e) {} }
    notifyWall(k);
  }
  function openPanel(open) {
    schemePanel.hidden = !open;
    schemeBtn.setAttribute('aria-expanded', String(open));
    if (open) { var c = $('input[name="scheme"]:checked', schemePanel) || $('input', schemePanel); if (c) c.focus(); }
  }
  schemeBtn.addEventListener('click', function () { openPanel(schemePanel.hidden); });
  schemeList.addEventListener('change', function (e) { if (e.target.name === 'scheme') applyScheme(e.target.value, true); });
  schemeList.addEventListener('click', function (e) { if (e.target.name === 'scheme' && e.detail > 0) openPanel(false); });
  schemePanel.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') { openPanel(false); schemeBtn.focus(); }
    if (e.key === 'Enter') { e.preventDefault(); openPanel(false); schemeBtn.focus(); }
  });
  document.addEventListener('click', function (e) {
    if (!schemePanel.hidden && !e.target.closest('.scheme')) openPanel(false);
  });

  /* ---------- Mobile sheet ---------- */
  var sheet = $('#sheet'), menuBtn = $('.head-right .menu-btn'), closeBtn = $('.sheet-close');
  function openSheet(open) {
    sheet.hidden = !open;
    menuBtn.setAttribute('aria-expanded', String(open));
    document.body.style.overflow = open ? 'hidden' : '';
    if (open) { $('a', sheet).focus(); } else { menuBtn.focus({ preventScroll: true }); }
  }
  menuBtn.addEventListener('click', function () { openSheet(true); });
  closeBtn.addEventListener('click', function () { openSheet(false); });
  $$('a', sheet).forEach(function (a) { a.addEventListener('click', function () { openSheet(false); }); });
  sheet.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') { openSheet(false); return; }
    if (e.key !== 'Tab') return;
    var f = $$('a, button', sheet), first = f[0], last = f[f.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });

  /* ---------- Header state and current room ---------- */
  var head = $('.site-head');
  function onScroll() { head.classList.toggle('is-scrolled', window.scrollY > 24); }
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  applyScheme(root.dataset.scheme, false);
  window.matchMedia('(max-width: 1030px)').addEventListener('change', function (e) {
    if (!e.matches && !sheet.hidden) openSheet(false);
  });
})();
