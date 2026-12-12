/* Study room: the lesson's steps, then its practice, graded and scheduled as the app does it.
   Steps, questions and practice items are the app's own (lab03-08-surface-coronary-vessels). The schedule follows
   app/srs.py: a miss comes back in a day; right answers come back after 1, 4, then interval x ease days. Progress is
   kept in this browser only (localStorage). */
(() => {
'use strict';
const root = document.getElementById('st-room');
if (!root) return;
const base = document.currentScript && document.currentScript.src || location.href;
const KEY = 'lh-study-lab03-08';
const $ = (s, el = root) => el.querySelector(s);
const $$ = (s, el = root) => [...el.querySelectorAll(s)];
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const svgIcon = d => '<svg class="i" viewBox="0 0 24 24" aria-hidden="true">' + d + '</svg>';
const IC = {
  tick: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  cross: '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>',
  next: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  back: '<path d="M19 12H5M11 6l-6 6 6 6"/>',
  up: '<path d="M6 15l6-6 6 6"/>',
  down: '<path d="M6 9l6 6 6-6"/>',
  eye: '<path d="M2.5 12s3.5-6.5 9.5-6.5 9.5 6.5 9.5 6.5-3.5 6.5-9.5 6.5S2.5 12 2.5 12z"/><circle cx="12" cy="12" r="2.6"/>',
  redo: '<path d="M4.5 12a7.5 7.5 0 1 0 2.2-5.3"/><path d="M4.5 4.5v4h4"/>',
  book: '<path d="M4 5.5c2.7-1 5.3-1 8 .8 2.7-1.8 5.3-1.8 8-.8v13c-2.7-1-5.3-1-8 .8-2.7-1.8-5.3-1.8-8-.8z"/><path d="M12 6.3v13"/>'
};
function button(label, cls, icon, after) {
  const b = el('button', 'st-btn' + (cls ? ' ' + cls : ''));
  b.type = 'button';
  b.innerHTML = (icon && !after ? svgIcon(icon) : '') + '<span></span>' + (icon && after ? svgIcon(icon) : '');
  b.querySelector('span').textContent = label;
  return b;
}
const shuffle = a => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };

/* ---------- Saved progress ---------- */
let store = {};
try { store = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { store = {}; }
if (!Array.isArray(store.seen)) store.seen = [];
if (!store.srs || typeof store.srs !== 'object') store.srs = {};
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) { /* private mode: progress lasts the visit */ } };

/* app/srs.py, update(): SM-2 with the app's grades (wrong 1, helped 3, good 4) */
const today = () => { const d = new Date(); d.setHours(0, 0, 0, 0); return d; };
const iso = d => d.getFullYear() + '-' + String(d.getMonth() + 1).padStart(2, '0') + '-' + String(d.getDate()).padStart(2, '0');
const pyRound = x => { const f = Math.floor(x), r = x - f; return r > .5 ? f + 1 : r < .5 ? f : (f % 2 === 0 ? f : f + 1); };
function schedule(key, grade) {
  const s = store.srs[key] || {};
  let ease = Number(s.ease) || 2.5, reps = s.reps | 0, interval = s.interval | 0;
  if (grade < 3) { reps = 0; interval = 1; s.lapses = (s.lapses | 0) + 1; }
  else {
    reps += 1;
    interval = reps === 1 ? 1 : reps === 2 ? 4 : Math.max(1, pyRound(interval * ease));
    ease = Math.max(1.3, ease + (0.1 - (5 - grade) * (0.08 + (5 - grade) * 0.02)));
  }
  const due = today(); due.setDate(due.getDate() + interval);
  Object.assign(s, { ease: Math.round(ease * 1000) / 1000, reps, interval, due: iso(due), last: iso(today()) });
  store.srs[key] = s;
  return interval;
}
const backIn = n => n <= 1 ? 'Comes back tomorrow' : 'Comes back in ' + n + ' days';

/* ---------- Screen-reader announcements ---------- */
const live = el('p', 'sr-only');
live.setAttribute('aria-live', 'polite');
live.setAttribute('aria-atomic', 'true');
root.append(live);
const say = t => { live.textContent = ''; setTimeout(() => { live.textContent = t; }, 30); };

/* ---------- Pins and keys: point at one, the other lights ---------- */
function linkFigure(fig) {
  const pins = $$('.st-pin', fig), keys = $$('.st-key button', fig);
  let held = null;
  const light = k => { pins.forEach(p => p.classList.toggle('is-hot', p.dataset.k === k)); keys.forEach(b => b.classList.toggle('is-hot', b.dataset.k === k)); };
  const rest = () => light(held);
  keys.forEach(b => {
    b.setAttribute('aria-pressed', 'false');
    b.addEventListener('pointerenter', () => light(b.dataset.k));
    b.addEventListener('pointerleave', rest);
    b.addEventListener('focus', () => light(b.dataset.k));
    b.addEventListener('blur', rest);
    b.addEventListener('click', () => {
      held = held === b.dataset.k ? null : b.dataset.k;
      keys.forEach(x => x.setAttribute('aria-pressed', String(x.dataset.k === held)));
      light(held);
    });
  });
  pins.forEach(p => { p.addEventListener('pointerenter', () => light(p.dataset.k)); p.addEventListener('pointerleave', rest); });
}
$$('.st-learn .st-fig').forEach(linkFigure);

/* ---------- Modes ---------- */
const learnPanel = $('#st-learn'), practicePanel = $('#st-practice'), progress = $('#st-progress');
const modes = $$('.st-mode');
let mode = 'learn';
function setMode(m, focus) {
  mode = m;
  modes.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === m)));
  learnPanel.hidden = m !== 'learn';
  practicePanel.hidden = m !== 'practice';
  if (m === 'practice') practice.enter(focus); else { updateProgress(); if (focus) focusStep(); }
}
modes.forEach(b => b.addEventListener('click', () => { if (b.dataset.mode !== mode) setMode(b.dataset.mode, true); }));

function bestText() {
  const b = store.best;
  return b ? 'Best practice score <strong>' + b.right + ' of ' + b.total + '</strong>' : 'No practice score yet';
}
function updateProgress() {
  if (mode !== 'learn') return;
  const n = store.seen.length;
  progress.innerHTML = 'Steps read <strong>' + n + ' of 5</strong> · ' + bestText();
}

/* ---------- Learn ---------- */
const steps = $$('.st-step'), railItems = $$('.st-rail li'), railButtons = $$('.st-rail button');
const back = $('.st-nav [data-nav="back"]'), next = $('.st-nav [data-nav="next"]');
const nextLabel = next.querySelector('svg').previousSibling;
let cur = Math.min(Math.max(store.last | 0, 0), steps.length - 1);
function focusStep() { const h = steps[cur].querySelector('h3'); h.tabIndex = -1; h.focus({ preventScroll: true }); }
function showStep(i, focus) {
  cur = i;
  steps.forEach((s, n) => s.classList.toggle('is-current', n === i));
  if (!store.seen.includes(i)) store.seen.push(i);
  store.last = i;
  save();
  railButtons.forEach((b, n) => {
    if (n === i) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
    const seen = store.seen.includes(n);
    railItems[n].classList.toggle('is-seen', seen);
    b.setAttribute('aria-label', 'Step ' + (n + 1) + ': ' + steps[n].querySelector('h3').textContent + (seen ? ', read' : ''));
  });
  back.disabled = i === 0;
  nextLabel.textContent = i === steps.length - 1 ? ' Practise this lesson ' : ' Next step ';
  updateProgress();
  if (focus) {
    focusStep();
    const top = root.querySelector('.st-lesson').getBoundingClientRect().top;
    if (top < 0) root.querySelector('.st-lesson').scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  }
}
railButtons.forEach((b, n) => b.addEventListener('click', () => showStep(n, true)));
back.addEventListener('click', () => { if (cur > 0) showStep(cur - 1, true); });
next.addEventListener('click', () => { if (cur < steps.length - 1) showStep(cur + 1, true); else setMode('practice', true); });
showStep(cur, false);

/* ---------- Practice ---------- */
const ITEMS = [
  { id: 'find-lad', type: 'find', kind: 'Find in the model', part: 'lad', plate: 'plain',
    prompt: 'Find the anterior interventricular artery (LAD).', answer: 'Anterior interventricular artery (LAD)' },
  { id: 'find-gcv', type: 'find', kind: 'Find in the model', part: 'gcv', plate: 'plain',
    prompt: 'Find the great cardiac vein.', answer: 'Great cardiac vein' },
  { id: 'name-rca', type: 'name', kind: 'Name', part: 'rca', plate: 'plain',
    prompt: 'Name the highlighted structure.', answer: 'Right coronary artery',
    choices: ['Right coronary artery', 'Anterior interventricular artery (LAD)', 'Circumflex artery (LCx)', 'Great cardiac vein'] },
  { id: 'name-lca', type: 'name', kind: 'Name', pin: [57.2, 49.6], plate: 'xray',
    prompt: 'Name the vessel at the pin.', answer: 'Left coronary artery',
    choices: ['Left coronary artery', 'Right coronary artery', 'Great cardiac vein', 'Coronary sinus'] },
  { id: 'mcq-sinus', type: 'mcq', kind: 'Multiple choice', prompt: 'The coronary sinus lies in the:',
    choices: ['Anterior interventricular sulcus', 'Posterior part of the coronary sulcus', 'Interatrial septum', 'Posterior interventricular sulcus'],
    correct: 1, why: 'It runs in the back of the atrioventricular (coronary) groove and opens into the right atrium.' },
  { id: 'mcq-pda', type: 'mcq', kind: 'Multiple choice', prompt: 'The posterior interventricular artery usually arises from the:',
    choices: ['Left coronary artery', 'Circumflex artery', 'Right coronary artery', 'Anterior interventricular artery'],
    correct: 2, why: 'It is normally a branch of the right coronary artery.' },
  { id: 'mcq-gcv', type: 'mcq', kind: 'Multiple choice', prompt: 'Which vein accompanies the anterior interventricular artery?',
    choices: ['Middle cardiac vein', 'Small cardiac vein', 'Great cardiac vein', 'Posterior vein of left ventricle'],
    correct: 2, why: 'The great cardiac vein runs in the anterior interventricular sulcus.' },
  { id: 'recall-origin', type: 'recall', kind: 'Recall', prompt: 'Where do the coronary arteries arise?',
    answer: 'From the ascending aorta just above the aortic valve - the first branches of the aorta.' },
  { id: 'recall-diastole', type: 'recall', kind: 'Recall', prompt: 'Why is coronary flow greatest during diastole?',
    answer: 'In systole the contracting myocardium compresses the vessels within it.' },
  { id: 'order-veins', type: 'order', kind: 'Order', prompt: 'Trace venous blood from the front of the left ventricle to the right atrium',
    items: ['Great cardiac vein (anterior interventricular sulcus)', 'Great cardiac vein (coronary sulcus)', 'Coronary sinus', 'Right atrium'] }
];
const KIND_ORDER = ['Find in the model', 'Name', 'Multiple choice', 'Recall', 'Order'];

const ptext = $('#st-ptext'), pnav = $('#st-pnav'), target = $('#st-target'), marks = $('.st-marks', target), reticle = $('.st-reticle', target);
const plates = { plain: $('img[data-plate="plain"]', target), xray: $('img[data-plate="xray"]', target) };
const NS = 'http://www.w3.org/2000/svg';
const W = 1101, H = 1551;
let hits = null;
const hitCtx = document.createElement('canvas').getContext('2d');
const hitsReady = fetch(new URL('heart-hits.json', base)).then(r => { if (!r.ok) throw Error(r.status); return r.json(); })
  .then(d => { hits = d.parts; }).catch(() => { hits = null; });

const practice = (() => {
  let session = null;   // { items, i, results, full }
  let cleanup = null;

  const plateCredit = $('#st-pfig .st-credit-t');
  function setPlate(name) {
    Object.entries(plates).forEach(([k, img]) => { img.hidden = k !== name; });
    plateCredit.textContent = name === 'xray' ? 'Whole-heart model, x-rayed.' : 'Whole-heart model, front view.';
  }
  function clearStage() {
    marks.replaceChildren();
    $$('.st-target-pin', target).forEach(n => n.remove());
    reticle.hidden = true;
    target.classList.remove('is-live');
    target.removeAttribute('tabindex');
    target.removeAttribute('role');
    target.removeAttribute('aria-label');
    if (cleanup) { cleanup(); cleanup = null; }
  }
  function drawShape(part, flash) {
    if (!hits || !hits[part]) return;
    const p = document.createElementNS(NS, 'path');
    p.setAttribute('d', hits[part].shape);
    p.setAttribute('class', 'st-shape' + (flash && !matchMedia('(prefers-reduced-motion: reduce)').matches ? ' is-flash' : ''));
    marks.append(p);
  }
  function mark(x, y, ok) {
    const g = document.createElementNS(NS, 'g');
    g.setAttribute('class', ok ? 'st-hit' : 'st-miss');
    const scale = W / target.getBoundingClientRect().width;   // marks stay about 18 px across at any size
    const r = 9 * scale, a = 4 * scale;
    g.innerHTML = '<circle cx="' + x + '" cy="' + y + '" r="' + r + '"/>' +
      (ok ? '' : '<path d="M' + (x - a) + ' ' + (y - a) + 'L' + (x + a) + ' ' + (y + a) + 'M' + (x + a) + ' ' + (y - a) + 'L' + (x - a) + ' ' + (y + a) + '"/>');
    marks.append(g);
  }
  function setProgress() {
    if (!session) { progress.innerHTML = bestText(); return; }
    const right = session.results.filter(r => r.correct).length;
    progress.innerHTML = session.i < session.items.length
      ? 'Item <strong>' + (session.i + 1) + ' of ' + session.items.length + '</strong> · ' + right + ' right so far'
      : 'Session finished · ' + bestText();
  }
  function heading(text) {
    const h = el('h3', 'st-prompt', text);
    h.id = 'st-prompt';
    h.tabIndex = -1;
    return h;
  }

  /* cover: what the session is, and the button to start it */
  function cover(focus) {
    clearStage();
    setPlate('plain');
    practicePanel.classList.remove('is-text');
    session = null;
    const h = heading('Practise this lesson');
    const p = el('p', null, 'Ten of the lesson’s own practice items: find two vessels on the heart, name two, then multiple choice, recall and order. Each answer says whether you were right and why.');
    const dl = el('dl', 'st-facts');
    const best = store.best;
    const facts = [['In the app', 'A session draws 12 of the lesson’s 24 items: its 19 practice items and the five step questions.'],
      ['Keys', '1 to 4 pick a choice. Arrow keys and Enter aim on the picture.']];
    if (best) facts.push(['Best here', best.right + ' of ' + best.total + ' (' + best.date + ')']);
    facts.forEach(([t, d]) => {
      const div = el('div'); div.append(el('dt', null, t), el('dd', null, d)); dl.append(div);
    });
    ptext.replaceChildren(h, p, dl);
    const start = button('Start practice', 'st-btn-strong', IC.next, true);
    start.addEventListener('click', () => begin(ITEMS, true));
    const learn = button('Back to the lesson', null, IC.book);
    learn.addEventListener('click', () => setMode('learn', true));
    pnav.replaceChildren(start, learn);
    setProgress();
    if (focus) h.focus({ preventScroll: true });
  }

  async function begin(items, full) {
    await hitsReady;
    let pool = items;
    if (!hits) pool = items.filter(it => !(it.type === 'find' || it.part));
    session = { items: shuffle(pool), i: 0, results: [], full };
    show();
  }

  function finish(result) {
    const it = session.items[session.i];
    result.item = it;
    const grade = !result.correct ? 1 : result.helped ? 3 : 4;
    result.days = schedule('card:' + it.id, grade);
    session.results.push(result);
    save();
    setProgress();
  }

  function nextButton(answered) {
    const b = button(answered ? (session.i === session.items.length - 1 ? 'See your score' : 'Next') : 'Skip', answered ? 'st-btn-strong' : null, IC.next, true);
    b.addEventListener('click', () => {
      if (!answered) finish({ correct: false, skipped: true });
      session.i += 1;
      show();
    });
    return b;
  }

  function show() {
    clearStage();
    if (session.i >= session.items.length) return summary();
    const it = session.items[session.i];
    setPlate(it.plate || 'plain');
    practicePanel.classList.toggle('is-text', !it.plate);   // on a phone the picture steps aside for text-only items
    const h = heading(it.prompt), kind = el('p', 'st-kind', it.kind);
    const feedback = el('div', 'st-feedback');
    ptext.replaceChildren(h, kind);
    setProgress();
    ({ find, name: choice, mcq: choice, recall, order })[it.type](it, feedback);
    ptext.append(feedback);
    h.focus({ preventScroll: true });
    bringIn();
  }

  /* keep the question and the picture in view as items change: on a phone the picture leads (or the progress line when
     the item has no picture), on a desk the lesson's top */
  function bringIn() {
    const headH = parseFloat(getComputedStyle(root).getPropertyValue('--head-h')) || 72;
    const phone = matchMedia('(max-width: 899px)').matches;
    const anchor = !phone ? $('#st-lesson') : practicePanel.classList.contains('is-text') ? progress : $('#st-pfig');
    const top = anchor.getBoundingClientRect().top;
    if (top < headH || (phone && top > innerHeight * .6)) scrollBy({ top: top - headH - 12, behavior: 'auto' });
  }

  function verdict(ok, text) {
    const p = el('p', 'st-verdict' + (ok ? '' : ' is-miss'));
    p.innerHTML = svgIcon(ok ? IC.tick : IC.cross);
    p.append(document.createTextNode(text));
    return p;
  }

  /* find: three tries; a wrong click is marked but not named */
  function find(it, feedback) {
    const ask = el('p', 'st-ask', 'Click it on the heart. You have three tries; a wrong click is marked but not named.');
    const tries = el('p', 'st-tries');
    tries.innerHTML = '<b>3 tries</b> left';
    ptext.append(ask, tries);
    const path = new Path2D(hits[it.part].hit);
    let wrong = 0, done = false, rx = 50, ry = 50;
    target.classList.add('is-live');
    target.tabIndex = 0;
    target.setAttribute('role', 'button');
    target.setAttribute('aria-label', 'The heart, nothing labelled. Click where you think it is. With the keyboard, move the ring with the arrow keys and press Enter to choose that spot.');
    const reveal = button('Show it', null, IC.eye);
    pnav.replaceChildren(reveal, nextButton(false));
    function end(correct) {
      done = true;
      target.classList.remove('is-live');
      target.removeAttribute('tabindex');
      target.removeAttribute('role');
      target.removeAttribute('aria-label');
      reticle.hidden = true;
      drawShape(it.part, true);
      tries.remove();
      ask.remove();
      let text;
      if (correct) text = wrong ? 'Found, after ' + wrong + (wrong === 1 ? ' miss.' : ' misses.') : 'Found it.';
      else text = wrong >= 3 ? 'Not found in three tries. Here it is.' : 'Here it is.';
      feedback.replaceChildren(verdict(correct, text), el('p', 'st-why', it.answer + (it.part === 'gcv' ? ' runs beside the anterior interventricular artery in the anterior interventricular sulcus, then turns left into the coronary sulcus.' : it.part === 'lad' ? ' runs down the anterior interventricular sulcus towards the apex, beside the great cardiac vein.' : '.')));
      say(text + ' ' + it.answer + ' is now highlighted.');
      finish({ correct, helped: correct && wrong > 0 });
      const nb = nextButton(true);
      pnav.replaceChildren(nb);
      nb.focus({ preventScroll: true });
    }
    function tryAt(x, y) {
      if (done) return;
      if (hitCtx.isPointInPath(path, x, y)) { mark(x, y, true); end(true); return; }
      wrong += 1;
      mark(x, y, false);
      const left = 3 - wrong;
      if (left <= 0) { end(false); return; }
      tries.innerHTML = 'Not that. <b>' + left + (left === 1 ? ' try' : ' tries') + '</b> left';
      say('Not that. ' + left + (left === 1 ? ' try' : ' tries') + ' left.');
    }
    function onClick(e) {
      const r = target.getBoundingClientRect();
      reticle.hidden = true;
      tryAt((e.clientX - r.left) / r.width * W, (e.clientY - r.top) / r.height * H);
    }
    function place() { target.style.setProperty('--rx', rx + '%'); target.style.setProperty('--ry', ry + '%'); }
    function onKey(e) {
      const step = e.shiftKey ? 5 : 1.2;
      const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
      if (moves[e.key]) {
        e.preventDefault();
        reticle.hidden = false;
        rx = Math.min(100, Math.max(0, rx + moves[e.key][0]));
        ry = Math.min(100, Math.max(0, ry + moves[e.key][1]));
        place();
      } else if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        if (reticle.hidden) { reticle.hidden = false; place(); return; }
        tryAt(rx / 100 * W, ry / 100 * H);
      }
    }
    function onFocus() { if (target.matches(':focus-visible')) { reticle.hidden = false; place(); } }
    target.addEventListener('click', onClick);
    target.addEventListener('keydown', onKey);
    target.addEventListener('focus', onFocus);
    reveal.addEventListener('click', () => end(false));
    cleanup = () => { target.removeEventListener('click', onClick); target.removeEventListener('keydown', onKey); target.removeEventListener('focus', onFocus); };
  }

  /* name and multiple choice: pick one, then the reason */
  function choice(it, feedback) {
    if (it.part) drawShape(it.part, false);
    if (it.pin) {
      const pin = el('span', 'st-pin st-target-pin is-hot', '?');
      pin.setAttribute('aria-hidden', 'true');
      pin.style.setProperty('--x', it.pin[0] + '%');
      pin.style.setProperty('--y', it.pin[1] + '%');
      target.append(pin);
    }
    const opts = it.type === 'name' ? shuffle(it.choices) : it.choices;
    const right = it.type === 'name' ? it.answer : it.choices[it.correct];
    const ol = el('ol', 'st-choices');
    ol.setAttribute('aria-labelledby', 'st-prompt');
    const buttons = opts.map((c, n) => {
      const li = el('li'), b = el('button', 'st-choice');
      b.type = 'button';
      const kn = el('span', 'st-kn', String(n + 1)); kn.setAttribute('aria-hidden', 'true');
      b.append(kn, el('span', null, c));
      b.addEventListener('click', () => pick(b, c));
      li.append(b); ol.append(li);
      return b;
    });
    ptext.append(ol);
    pnav.replaceChildren(nextButton(false));
    function pick(b, c) {
      const ok = c === right;
      buttons.forEach(x => {
        x.disabled = true;
        const isRight = x.lastChild.textContent === right;
        if (isRight) { x.classList.add('is-right'); x.append(el('span', 'st-tag', x === b ? 'Your answer, right' : 'Right answer')); }
        else if (x === b) { x.classList.add('is-wrong'); x.append(el('span', 'st-tag', 'Your answer')); }
      });
      const why = it.why || (it.part === 'rca' ? 'It leaves the ascending aorta and runs right in the coronary sulcus.' : it.pin ? 'The short trunk that divides at once into the anterior interventricular and circumflex arteries.' : '');
      feedback.replaceChildren(verdict(ok, ok ? 'Right.' : 'Not quite. It is the ' + right.charAt(0).toLowerCase() + right.slice(1) + '.'));
      if (why) feedback.append(el('p', 'st-why', why));
      say((ok ? 'Right. ' : 'Not quite. The answer is ' + right + '. ') + why);
      finish({ correct: ok });
      const nb = nextButton(true);
      pnav.replaceChildren(nb);
      nb.focus({ preventScroll: true });
    }
  }

  /* recall: think, show, then say honestly whether you knew it */
  function recall(it, feedback) {
    const ask = el('p', 'st-ask', 'Answer it in your head first, then show the answer.');
    ptext.append(ask);
    const showBtn = button('Show answer', 'st-btn-strong', IC.eye);
    pnav.replaceChildren(showBtn, nextButton(false));
    showBtn.addEventListener('click', () => {
      ask.remove();
      const a = el('p', 'st-answer', it.answer);
      const q = el('p', 'st-why', 'Did you know it?');
      const row = el('div', 'st-self');
      const yes = button('I knew it', null, IC.tick), no = button('I didn’t', null, IC.cross);
      row.append(yes, no);
      feedback.replaceChildren(a, q, row);
      pnav.replaceChildren();
      yes.focus({ preventScroll: true });
      const grade = ok => {
        row.remove(); q.remove();
        feedback.append(verdict(ok, ok ? 'Counted as right.' : 'Counted as a miss.'));
        say(ok ? 'Counted as right.' : 'Counted as a miss.');
        finish({ correct: ok });
        const nb = nextButton(true);
        pnav.replaceChildren(nb);
        nb.focus({ preventScroll: true });
      };
      yes.addEventListener('click', () => grade(true));
      no.addEventListener('click', () => grade(false));
    });
  }

  /* order: move rows with the arrows, then check */
  function order(it, feedback) {
    let rows = shuffle(it.items);
    while (rows.every((r, n) => r === it.items[n])) rows = shuffle(it.items);
    const ask = el('p', 'st-ask', 'Put the rows in order, first at the top, then press Check.');
    const ol = el('ol', 'st-order');
    ol.setAttribute('aria-labelledby', 'st-prompt');
    ptext.append(ask, ol);
    let checked = false;
    function render(focusText, dir) {
      ol.replaceChildren();
      rows.forEach((r, n) => {
        const li = el('li');
        li.append(el('span', null, r));
        if (!checked) {
          const up = el('button', 'st-move'), down = el('button', 'st-move');
          up.type = down.type = 'button';
          up.innerHTML = svgIcon(IC.up); down.innerHTML = svgIcon(IC.down);
          up.setAttribute('aria-label', 'Move up: ' + r); down.setAttribute('aria-label', 'Move down: ' + r);
          up.disabled = n === 0; down.disabled = n === rows.length - 1;
          up.addEventListener('click', () => move(n, -1));
          down.addEventListener('click', () => move(n, 1));
          li.append(up, down);
          if (focusText === r) setTimeout(() => { const t = dir < 0 ? (up.disabled ? down : up) : (down.disabled ? up : down); t.focus(); });
        } else {
          const ok = r === it.items[n];
          li.classList.add(ok ? 'is-right' : 'is-wrong');
          li.append(el('span', 'st-tag', ok ? 'In place' : 'Should be ' + (it.items.indexOf(r) + 1)));
        }
        ol.append(li);
      });
    }
    function move(n, d) {
      const r = rows[n];
      [rows[n], rows[n + d]] = [rows[n + d], rows[n]];
      render(r, d);
      say(r + ', now ' + (n + d + 1) + ' of ' + rows.length + '.');
    }
    render();
    const check = button('Check', 'st-btn-strong', IC.tick);
    pnav.replaceChildren(check, nextButton(false));
    check.addEventListener('click', () => {
      checked = true;
      const ok = rows.every((r, n) => r === it.items[n]);
      render();
      ask.remove();
      const list = el('ol', 'st-why');
      list.style.paddingLeft = '20px';
      it.items.forEach(t => list.append(el('li', null, t)));
      feedback.replaceChildren(verdict(ok, ok ? 'Right order.' : 'Not in order. The path is:'));
      if (!ok) feedback.append(list);
      say(ok ? 'Right order.' : 'Not in order. The path is: ' + it.items.join(', then ') + '.');
      finish({ correct: ok });
      const nb = nextButton(true);
      pnav.replaceChildren(nb);
      nb.focus({ preventScroll: true });
    });
  }

  function summary() {
    setPlate('plain');
    practicePanel.classList.add('is-text');
    const res = session.results, right = res.filter(r => r.correct).length, total = res.length;
    if (session.full) {
      const b = store.best;
      if (!b || right / total > b.right / b.total) store.best = { right, total, date: iso(today()) };
      save();
    }
    const h = heading(session.full ? 'Your score' : 'Missed items, again');
    const score = el('p', 'st-score');
    score.append(el('b', null, String(right)), el('span', null, 'of ' + total + ' right'));
    const dl = el('dl', 'st-facts');
    KIND_ORDER.forEach(k => {
      const of = res.filter(r => r.item.kind === k);
      if (!of.length) return;
      const div = el('div');
      div.append(el('dt', null, k), el('dd', null, of.filter(r => r.correct).length + ' of ' + of.length));
      dl.append(div);
    });
    const missed = res.filter(r => !r.correct);
    const parts = [h, score, dl];
    if (missed.length) {
      const ul = el('ul', 'st-missed');
      ul.setAttribute('aria-label', 'Missed items');
      missed.forEach(r => {
        const it = r.item, li = el('li');
        const ans = it.type === 'mcq' ? it.choices[it.correct] : it.type === 'order' ? it.items.join(' → ') : it.answer;
        li.append(el('b', null, it.prompt), document.createTextNode(ans), el('span', 'st-due', backIn(r.days)));
        ul.append(li);
      });
      parts.push(ul);
    } else parts.push(el('p', 'st-why', 'Nothing missed. Each item comes back tomorrow, then after four days, then after ten.'));
    parts.push(el('p', 'st-sumnote', 'Saved in this browser. In the app the score of each full session, not of a retry, is kept with the lesson.'));
    ptext.replaceChildren(...parts);
    const btns = [];
    if (missed.length) {
      const retry = button('Retry missed', 'st-btn-strong', IC.redo);
      retry.addEventListener('click', () => begin(missed.map(r => r.item), false));
      btns.push(retry);
    }
    const again = button('New session', missed.length ? null : 'st-btn-strong', IC.next, true);
    again.addEventListener('click', () => begin(ITEMS, true));
    const learn = button('Back to the lesson', null, IC.book);
    learn.addEventListener('click', () => setMode('learn', true));
    btns.push(again, learn);
    pnav.replaceChildren(...btns);
    session.i = session.items.length;
    setProgress();
    say('Session finished: ' + right + ' of ' + total + ' right.');
    h.focus({ preventScroll: true });
    bringIn();
  }

  /* number keys pick a choice, as in the app */
  document.addEventListener('keydown', e => {
    if (mode !== 'practice' || e.altKey || e.ctrlKey || e.metaKey) return;
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    const n = Number(e.key);
    if (!n || n > 6) return;
    const b = $$('.st-choice', ptext)[n - 1];
    if (b && !b.disabled) { e.preventDefault(); b.click(); }
  });

  return {
    enter(focus) {
      if (!session) cover(focus);
      else { setProgress(); if (focus) { const h = $('#st-prompt'); if (h) h.focus({ preventScroll: true }); } }
    }
  };
})();
})();
