/* Atlas room: four views of the atlas with a movable dividing line, numbered structures and their relationships,
   then the three section planes. Pins are placed in the renderer's 3200 x 2322 frame; the stage shows the part of
   that frame from x 1142, y 91, 915 x 2206 px, which holds every body plate. */
(() => {
  'use strict';
  const room = document.getElementById('atlas-room');
  if (!room) return;
  const $ = (id) => document.getElementById(id);
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  const FX = 1142, FY = 91, FW = 915, FH = 2206, MID = 1599.5;
  const BASE = (document.currentScript && document.currentScript.src) || location.href;   /* coronal.json sits beside this file */

  const PLATES = {
    muscles: ['/assets/plates/body_muscles.webp', 1142, 99, 915, 2198],
    skeleton: ['/assets/plates/body_skeleton.webp', 1142, 103, 915, 2194],
    organs: ['/assets/plates/body_organs.webp', 1143, 107, 913, 2190],
    vessels: ['/assets/plates/body_vessels_nerves.webp', 1142, 103, 915, 2194],
    back: ['/assets/plates/body_back.webp', 1160, 91, 879, 2181]
  };

  /* A pin: [number, layer 'a' or 'b', x, y, name, Latin, TA2 or 0, teaching line, relationship, facts, linked numbers,
     options]. Options: un (unpaired, no side), jump {text, view, n} or {text, plane}. */
  const VIEWS = {
    muscles: {
      name: 'Muscles on bone', a: 'muscles', b: 'skeleton', la: 'Muscles', lb: 'Skeleton', cut: 48, back: false,
      deeper: 'Go further with the <a href="/models/#skeletal_muscle">skeletal muscle model</a>, which opens a muscle down to its fibres, and the guide to <a href="/study-muscle-anatomy.html">studying muscle anatomy</a>.',
      pins: [
        [1, 'a', 1355, 571, 'Deltoid', 'Musculus deltoideus', 2452,
          'Rounds the shoulder and abducts the arm. Its front fibres also flex the arm and its back fibres extend it.',
          'Arises from the lateral third of the clavicle, the acromion and the spine of the scapula, and inserts on the deltoid tuberosity of the humerus.',
          [['Nerve', 'Axillary nerve']], [8, 9], { jump: { text: 'See it from behind, beside the trapezius', view: 'back', n: 2 } }],
        [2, 'a', 1357, 726, 'Biceps brachii', 'Musculus biceps brachii', 2464,
          'Flexes the elbow and is the strongest supinator of the forearm: it turns the palm up.',
          'Its two heads arise from the scapula; its tendon inserts on the radial tuberosity of the radius, so it rotates the radius as it pulls.',
          [['Nerve', 'Musculocutaneous nerve']], [10], { jump: { text: 'Find the brachial artery running beside it', view: 'vessels', n: 3 } }],
        [3, 'a', 1562, 870, 'Rectus abdominis', 'Musculus rectus abdominis', 2357,
          'Flexes the trunk and braces the abdominal wall. Tendinous intersections divide it into the bellies of a six-pack.',
          'Runs from the pubic crest and pubic symphysis up to the xiphoid process and the costal cartilages of ribs 5 to 7.',
          [['Nerve', 'Lower intercostal and subcostal nerves']], [11, 13]],
        [4, 'a', 1459, 1348, 'Rectus femoris', 'Musculus rectus femoris', 2614,
          'The only part of the quadriceps that crosses the hip as well as the knee, so it flexes the hip and extends the knee.',
          'Arises from the anterior inferior iliac spine of the hip bone. Its tendon joins the quadriceps tendon, which holds the patella and continues to the tibia as the patellar ligament.',
          [['Nerve', 'Femoral nerve']], [12, 14, 15]],
        [5, 'a', 1525, 1370, 'Sartorius', 'Musculus sartorius', 2610,
          'The longest muscle in the body. It flexes, abducts and laterally rotates the hip and flexes the knee: the cross-legged sitting position.',
          'Runs from the anterior superior iliac spine across the front of the thigh to the medial surface of the tibia.',
          [['Nerve', 'Femoral nerve']], [12, 15]],
        [6, 'a', 1478, 1841, 'Tibialis anterior', 'Musculus tibialis anterior', 2644,
          'Dorsiflexes and inverts the foot. It lifts the toes clear of the ground with every step.',
          'Arises from the lateral surface of the tibia; its tendon crosses the front of the ankle to the medial cuneiform and the first metatarsal.',
          [['Nerve', 'Deep fibular nerve']], [15]],
        [7, 'a', 1495, 1120, 'Inguinal ligament', 'Ligamentum inguinale', 2365,
          'The rolled lower edge of the external oblique aponeurosis. It marks where the abdomen ends and the thigh begins.',
          'Stretches from the anterior superior iliac spine of the hip bone to the pubic tubercle beside the symphysis.',
          [['Passes under it', 'Femoral artery, vein and nerve']], [12, 13], { jump: { text: 'See the femoral artery pass beneath it', view: 'vessels', n: 5 } }],
        [8, 'b', 1700, 500, 'Clavicle', 'Clavicula', 1168,
          'The collarbone: a strut that holds the shoulder away from the chest, and the only bony link between the arm and the trunk.',
          'Meets the sternum medially and the acromion of the scapula laterally. The deltoid arises from its lateral third.',
          [['Joints', 'Sternoclavicular and acromioclavicular']], [1]],
        [9, 'b', 1840, 707, 'Humerus', 'Humerus', 1180,
          'The bone of the arm, from the shoulder joint to the elbow.',
          'Its head meets the scapula at the shoulder. The deltoid inserts halfway down its lateral side, on the deltoid tuberosity.',
          [['Joints', 'Shoulder and elbow']], [1]],
        [10, 'b', 1909, 1045, 'Radius', 'Radius', 1210,
          'The lateral bone of the forearm, on the thumb side. It rolls around the ulna to turn the palm up and down.',
          'The biceps tendon inserts on its radial tuberosity, just below the elbow, which is why the biceps supinates.',
          [['Joints', 'Elbow, radioulnar and wrist']], [2]],
        [11, 'b', 1745, 650, 'Ribs and costal cartilages', 'Costae', 0,
          'Twelve pairs of ribs form the cage that protects the heart and lungs and moves with every breath.',
          'The costal cartilages of ribs 5 to 7 take the upper end of rectus abdominis.',
          [['Count', '12 pairs']], [3]],
        [12, 'b', 1715, 1010, 'Hip bone', 'Os coxae', 1307,
          'Three bones fused into one, the ilium, ischium and pubis, forming the socket of the hip joint.',
          'Its anterior superior iliac spine anchors sartorius and the inguinal ligament; its anterior inferior iliac spine anchors rectus femoris.',
          [['Joints', 'Hip, sacroiliac and pubic symphysis']], [4, 5, 7]],
        [13, 'b', 1599, 1185, 'Pubic symphysis', 'Symphysis pubica', 1855,
          'The cartilaginous joint where the two pubic bones meet on the midline.',
          'Rectus abdominis arises from the pubic crest beside it, and the inguinal ligament ends on the pubic tubercle just lateral to it.',
          [['Joint type', 'Secondary cartilaginous']], [3, 7], { un: true }],
        [14, 'b', 1705, 1682, 'Patella', 'Patella', 1390,
          'The kneecap, the largest sesamoid bone, set inside the quadriceps tendon. It lengthens the lever of the quadriceps.',
          'The quadriceps tendon, rectus femoris included, attaches to its upper edge; the patellar ligament runs from its lower edge to the tibia.',
          [['Joint', 'Knee']], [4]],
        [15, 'b', 1696, 1787, 'Tibia', 'Tibia', 1397,
          'The shin bone, which carries the body’s weight from the knee to the ankle.',
          'The patellar ligament inserts on its tuberosity, sartorius on its medial surface, and tibialis anterior arises from its lateral surface.',
          [['Joints', 'Knee and ankle']], [4, 5, 6]]
      ]
    },
    organs: {
      name: 'Organs in the cage', a: 'organs', b: 'skeleton', la: 'Organs', lb: 'Skeleton', cut: 60, back: false,
      deeper: 'Go further with the <a href="/models/#whole_heart">heart</a>, <a href="/models/#hepatobiliary">liver and bile ducts</a> and <a href="/models/#kidney_nephron">kidney</a> models.',
      pins: [
        [1, 'a', 1495, 600, 'Right lung', 'Pulmo dexter', 0,
          'The right lung has three lobes; the left has two, because it shares its side of the chest with the heart.',
          'Rests on the right dome of the diaphragm, which separates its base from the liver below. The ribs enclose it.',
          [['Lobes', 'Upper, middle and lower']], [3, 8], { jump: { text: 'Find both lungs in a transverse section', plane: 'transverse' } }],
        [2, 'a', 1630, 655, 'Heart', 'Cor', 0,
          'Two pumps side by side: the right side sends blood to the lungs, the left side to the rest of the body.',
          'Lies behind the sternum between the lungs, about two thirds of it left of the midline, and sits on the diaphragm.',
          [['Model', '<a href="/models/#whole_heart">Heart, with its chambers opened</a>']], [1, 8], { un: true, jump: { text: 'See its four chambers in a transverse section', plane: 'transverse' } }],
        [3, 'a', 1520, 770, 'Liver', 'Hepar', 3023,
          'The largest gland in the body. It makes bile and processes the nutrients carried to it from the gut by the portal vein.',
          'Sits under the right dome of the diaphragm, mostly behind the lower ribs. The gallbladder lies in a fossa on its underside.',
          [['Model', '<a href="/models/#hepatobiliary">Liver and bile ducts</a>']], [4, 8], { un: true, jump: { text: 'See its dome grazed by a transverse cut', plane: 'transverse' } }],
        [4, 'a', 1550, 852, 'Gallbladder', 'Vesica biliaris', 3081,
          'Stores and concentrates bile from the liver and releases it into the duodenum after a fatty meal.',
          'Lies against the underside of the liver; its fundus reaches the edge of the ribs at the tip of the ninth costal cartilage.',
          [['Model', '<a href="/models/#hepatobiliary">Liver and bile ducts</a>']], [3], { un: true }],
        [5, 'a', 1680, 810, 'Stomach', 'Gaster', 2901,
          'Stores and churns food, mixing it with acid and enzymes before it passes on to the duodenum.',
          'In the upper left abdomen under the left dome of the diaphragm, partly behind the lower left ribs; the left lobe of the liver covers part of its front.',
          [['Next part of the gut', 'Duodenum']], [3, 8], { un: true }],
        [6, 'a', 1580, 1010, 'Small intestine', 'Intestinum tenue', 0,
          'The longest part of the gut, where most digestion and absorption happen: duodenum, jejunum and ileum.',
          'Its coils fill the middle of the abdomen, framed by the large intestine and hung from the back wall by the mesentery.',
          [['Parts', 'Duodenum, jejunum, ileum']], [], { un: true }],
        [7, 'a', 1600, 1185, 'Urinary bladder', 'Vesica urinaria', 3401,
          'A muscular reservoir that stores urine until it is passed.',
          'Lies in the pelvis just behind the pubic bones. As it fills it rises out of the pelvis into the lower abdomen.',
          [['Enclosed by', 'The bony pelvis']], [9], { un: true }],
        [8, 'b', 1745, 650, 'Ribs and costal cartilages', 'Costae', 0,
          'The rib cage protects the heart and lungs and moves with every breath.',
          'Its lower ribs also shield the liver, the stomach and the spleen, and the diaphragm attaches around its lower margin.',
          [['Count', '12 pairs']], [1, 2, 3, 5]],
        [9, 'b', 1715, 1010, 'Hip bone', 'Os coxae', 1307,
          'Three bones fused into one: the ilium, ischium and pubis.',
          'The two hip bones and the sacrum form the bony pelvis, which holds the bladder and supports the coils of intestine above it.',
          [['Joints', 'Hip, sacroiliac and pubic symphysis']], [7]]
      ]
    },
    vessels: {
      name: 'Vessels and nerves', a: 'vessels', b: 'muscles', la: 'Vessels and nerves', lb: 'Muscles', cut: 55, back: false,
      deeper: 'Go further with the <a href="/models/#elastic_artery">elastic artery</a> and <a href="/models/#peripheral_nerve">peripheral nerve</a> models, which show the walls of these vessels and nerves.',
      pins: [
        [1, 'a', 1575, 430, 'Common carotid artery', 'Arteria carotis communis dextra', 4181,
          'Carries blood to the head and neck; its pulse is the one felt beside the larynx.',
          'Runs up the neck beside the trachea inside the carotid sheath, with the internal jugular vein, the blue vessel just lateral to it, and divides into internal and external carotids at the upper border of the thyroid cartilage.',
          [['Shares a sheath with', 'Internal jugular vein and vagus nerve']], []],
        [2, 'a', 1508, 486, 'Brachial plexus', 'Plexus brachialis', 0,
          'The network of nerves that supplies the whole upper limb, formed from spinal nerves C5 to T1.',
          'Its trunks emerge between the scalene muscles and pass behind the clavicle into the axilla, where they form the nerves of the arm.',
          [['Gives rise to', 'Axillary, musculocutaneous, median, ulnar and radial nerves']], [6]],
        [3, 'a', 1390, 760, 'Brachial artery', 'Arteria brachialis', 4632,
          'The main artery of the arm. Its pulse in the elbow crease is where a blood pressure is taken.',
          'Runs down the medial side of the arm with the median nerve, then lies medial to the biceps tendon at the elbow, where it divides into the radial and ulnar arteries.',
          [['Continues from', 'Axillary artery']], [6], { jump: { text: 'Show the biceps beside it', view: 'muscles', n: 2 } }],
        [4, 'a', 1609, 920, 'Abdominal aorta', 'Aorta abdominalis', 4205,
          'The aorta below the diaphragm, carrying blood to the abdominal organs and the legs.',
          'Lies on the front of the lumbar vertebrae just left of the midline, with the inferior vena cava on its right. It divides into the common iliac arteries at the fourth lumbar vertebra.',
          [['Divides into', 'Right and left common iliac arteries']], [], { un: true }],
        [5, 'a', 1515, 1290, 'Femoral artery', 'Arteria femoralis', 4674,
          'The main artery of the thigh, continuing the external iliac artery.',
          'Enters the thigh by passing beneath the inguinal ligament halfway between the anterior superior iliac spine and the pubic symphysis, with the femoral vein medial to it and the femoral nerve lateral.',
          [['Pulse', 'Below the middle of the inguinal ligament']], [7], { jump: { text: 'Show the inguinal ligament above it', view: 'muscles', n: 7 } }],
        [6, 'b', 1842, 726, 'Biceps brachii', 'Musculus biceps brachii', 2464,
          'Flexes the elbow and turns the palm up.',
          'The brachial artery runs along its medial border, and the nerve that supplies it, the musculocutaneous, comes from the brachial plexus.',
          [['Nerve', 'Musculocutaneous nerve']], [2, 3]],
        [7, 'b', 1704, 1120, 'Inguinal ligament', 'Ligamentum inguinale', 2365,
          'The boundary between the abdomen and the thigh.',
          'The femoral artery, vein and nerve pass beneath it into the thigh.',
          [['From and to', 'Anterior superior iliac spine to pubic tubercle']], [5]]
      ]
    },
    back: {
      name: 'From behind', a: 'back', b: null, la: 'Muscles of the back', lb: '', cut: 100, back: true,
      deeper: 'From behind, the patient’s left is on your left. The guide to <a href="/anatomical-directional-terms.html">directional terms</a> explains why the words do not change when the view does.',
      pins: [
        [1, 'a', 1530, 560, 'Trapezius', 'Musculus trapezius', 0,
          'Moves and steadies the scapula: its upper fibres elevate it, its middle fibres retract it and its lower fibres depress it.',
          'Arises from the skull and the spines of the cervical and thoracic vertebrae, and inserts on the lateral clavicle, the acromion and the spine of the scapula, just where the deltoid begins.',
          [['Nerve', 'Accessory nerve (XI)']], [2]],
        [2, 'a', 1833, 563, 'Deltoid', 'Musculus deltoideus', 2452,
          'Its back fibres extend and laterally rotate the arm.',
          'Picks up where trapezius ends: it arises from the same line of clavicle, acromion and scapular spine, and covers the shoulder joint.',
          [['Nerve', 'Axillary nerve']], [1, 3], { jump: { text: 'See it from the front, on the bones it moves', view: 'muscles', n: 1 } }],
        [3, 'a', 1337, 749, 'Triceps brachii', 'Musculus triceps brachii', 0,
          'The only extensor of the elbow, opposing the biceps.',
          'Its three heads arise from the scapula and the back of the humerus and insert together on the olecranon of the ulna.',
          [['Nerve', 'Radial nerve']], [2]],
        [4, 'a', 1690, 834, 'Latissimus dorsi', 'Musculus latissimus dorsi', 2231,
          'Extends, adducts and medially rotates the arm: the pull-up and the swimming stroke.',
          'Spreads from the lower thoracic spines, the thoracolumbar fascia and the iliac crest, and narrows to a tendon on the front of the humerus.',
          [['Nerve', 'Thoracodorsal nerve']], [5]],
        [5, 'a', 1487, 1120, 'Gluteus maximus', 'Musculus gluteus maximus', 2598,
          'Extends the hip powerfully, as in climbing stairs or rising from a chair.',
          'Arises from the back of the ilium, the sacrum and the coccyx; most of it inserts into the iliotibial tract, the rest on the femur.',
          [['Nerve', 'Inferior gluteal nerve']], [4, 6]],
        [6, 'a', 1728, 1440, 'Biceps femoris', 'Musculus biceps femoris', 2638,
          'The lateral hamstring. It flexes the knee and its long head also extends the hip.',
          'Its long head arises from the ischial tuberosity under gluteus maximus; it inserts on the head of the fibula.',
          [['Nerve', 'Sciatic nerve']], [5]],
        [7, 'a', 1483, 1750, 'Gastrocnemius', 'Musculus gastrocnemius', 0,
          'Plantarflexes the foot, pushing off as you walk, and helps flex the knee.',
          'Its two heads arise from the femur just above the knee and join the soleus to form the calcaneal tendon.',
          [['Nerve', 'Tibial nerve']], [8]],
        [8, 'a', 1675, 2040, 'Calcaneal tendon', 'Tendo calcaneus', 2662,
          'The Achilles tendon, the thickest and strongest tendon in the body.',
          'Carries the pull of gastrocnemius and soleus to the back of the calcaneus, the heel bone.',
          [['Joins', 'Gastrocnemius and soleus to the calcaneus']], [7]]
      ]
    }
  };

  /* ---------- Atlas explorer ---------- */
  const stage = $('at-stage');
  const pinsBox = $('at-pins');
  const links = $('at-links');
  const knob = $('at-knob');
  const cutline = $('at-cutline');
  const imgA = $('at-img-a');
  const imgB = $('at-img-b');
  const layerB = $('at-layer-b');
  const figure = $('at-figure');
  const keys = $('at-keys');
  const status = $('at-status');
  const tabs = Array.from(room.querySelectorAll('.at-tab'));
  const SVGNS = 'http://www.w3.org/2000/svg';

  let view = 'muscles';
  let cut = 48;
  let selected = 0;
  let pinEls = new Map();
  let keyEls = new Map();
  let anim = 0;

  const pct = (x, y) => [(x - FX) / FW * 100, (y - FY) / FH * 100];
  const sideOf = (p, v) => {
    if (Math.abs(p[2] - MID) < 8) return 'Midline';
    if (p[11] && p[11].un) return 'Unpaired';
    const left = p[2] < MID;
    return (VIEWS[v].back ? !left : left) ? 'Right side' : 'Left side';
  };
  const lname = (v, layer) => (layer === 'a' ? VIEWS[v].la : VIEWS[v].lb);
  const covered = (p) => {
    if (VIEWS[view].back) return false;
    const x = pct(p[2], p[3])[0];
    return p[1] === 'a' ? x > cut : x < cut;
  };
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  function setCut(v, announce) {
    cut = Math.min(98, Math.max(2, v));
    stage.style.setProperty('--cut', cut.toFixed(2) + '%');
    const r = Math.round(cut);
    const V = VIEWS[view];
    knob.setAttribute('aria-valuenow', String(r));
    knob.setAttribute('aria-valuetext', r + '%: ' + V.la.toLowerCase() + ' to the left of the line, ' + V.lb.toLowerCase() + ' to the right');
    for (const [n, el] of pinEls) {
      const p = V.pins[n - 1];
      const c = covered(p);
      el.classList.toggle('is-covered', c);
      keyEls.get(n).classList.toggle('is-covered', c);
    }
    drawLinks();
    if (announce) say(knob.getAttribute('aria-valuetext'));
  }

  function animateCut(to) {
    cancelAnimationFrame(anim);
    const from = cut;
    if (reduce.matches || Math.abs(to - from) < .5) { setCut(to); return; }
    const t0 = performance.now(), dur = 520;
    const step = (t) => {
      const k = Math.min(1, (t - t0) / dur);
      const e = 1 - Math.pow(1 - k, 4);
      setCut(from + (to - from) * e);
      if (k < 1) anim = requestAnimationFrame(step);
    };
    anim = requestAnimationFrame(step);
  }

  /* Move the line just far enough to show the selected structure and, where they fit, the ones it is linked to. */
  function reveal(p) {
    if (VIEWS[view].back) return;
    const V = VIEWS[view];
    const m = 4;
    const px = (q) => pct(q[2], q[3])[0];
    let lo = 2, hi = 98;
    const need = (q) => { if (q[1] === 'a') lo = Math.max(lo, px(q) + m); else hi = Math.min(hi, px(q) - m); };
    need(p);
    const lo1 = lo, hi1 = hi;
    p[10].forEach((n) => need(V.pins[n - 1]));
    if (lo > hi) { lo = lo1; hi = hi1; }
    if (cut < lo) animateCut(lo); else if (cut > hi) animateCut(hi);
  }

  function drawLinks() {
    links.textContent = '';
    if (!selected) return;
    const V = VIEWS[view];
    const p = V.pins[selected - 1];
    if (covered(p)) return;
    const [x1, y1] = [p[2] - FX, p[3] - FY];
    p[10].forEach((n) => {
      const q = V.pins[n - 1];
      if (covered(q)) return;
      const [x2, y2] = [q[2] - FX, q[3] - FY];
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      const bow = Math.min(140, Math.hypot(x2 - x1, y2 - y1) * .18);
      const d = 'M' + x1 + ' ' + y1 + ' Q' + mx + ' ' + (my - bow) + ' ' + x2 + ' ' + y2;
      for (const cls of ['halo', 'ink']) {
        const path = document.createElementNS(SVGNS, 'path');
        path.setAttribute('d', d);
        path.setAttribute('class', cls);
        path.setAttribute('vector-effect', 'non-scaling-stroke');
        links.appendChild(path);
      }
    });
  }

  function say(text) { status.textContent = ''; window.setTimeout(() => { status.textContent = text; }, 40); }

  function select(n, opts = {}) {
    const V = VIEWS[view];
    const p = V.pins[n - 1];
    if (!p) return;
    selected = n;
    const linked = new Set(p[10]);
    for (const [m, el] of pinEls) {
      el.classList.toggle('is-hot', m === n);
      el.classList.toggle('is-linked', linked.has(m));
      el.setAttribute('aria-pressed', m === n ? 'true' : 'false');
    }
    for (const [m, el] of keyEls) {
      el.classList.toggle('is-hot', m === n);
      el.classList.toggle('is-linked', linked.has(m));
      el.querySelector('button').setAttribute('aria-pressed', m === n ? 'true' : 'false');
    }
    $('at-l-title').textContent = p[4];
    $('at-l-latin').textContent = p[5];
    $('at-l-detail').textContent = p[7];
    $('at-l-rel').textContent = p[8];
    const facts = [['Layer', lname(view, p[1])]].concat(p[9]);
    $('at-l-facts').innerHTML = facts.map((f) => '<div><dt>' + esc(f[0]) + '</dt><dd>' + (f[1].startsWith('<a ') ? f[1] : esc(f[1])) + '</dd></div>').join('');
    const side = sideOf(p, view);
    $('at-l-acc').textContent = ['Atlas', p[6] ? 'TA2 ' + p[6] : '', side].filter(Boolean).join(' · ');

    const jump = $('at-l-jump');
    const parts = [];
    if (p[10].length) {
      const names = p[10].map((m) => V.pins[m - 1][4] + ' (' + m + ')');
      const across = !V.back && p[10].some((m) => V.pins[m - 1][1] !== p[1]);
      parts.push('<span class="at-l-links">Linked on the figure: ' + esc(listJoin(names)) + '.' + (across ? ' The two layers are shown on opposite halves; the body is symmetrical.' : '') + '</span>');
    }
    if (p[11] && p[11].jump) {
      const j = p[11].jump;
      parts.push('<button type="button" class="at-jump" data-view="' + (j.view || '') + '" data-n="' + (j.n || '') + '" data-plane="' + (j.plane || '') + '"><span>' + esc(j.text) + '</span><svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></button>');
    }
    jump.innerHTML = parts.join('');
    jump.hidden = !parts.length;

    if (!opts.quiet) reveal(p);
    drawLinks();
    if (opts.announce) say(p[4] + ' selected. ' + p[7]);
  }

  function listJoin(a) {
    if (a.length < 2) return a.join('');
    return a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1];
  }

  function placePlate(img, key) {
    const [src, x, y, w, h] = PLATES[key];
    const s = img.style;
    const apply = () => {
      s.left = ((x - FX) / FW * 100).toFixed(3) + '%';
      s.top = ((y - FY) / FH * 100).toFixed(3) + '%';
      s.width = (w / FW * 100).toFixed(3) + '%';
      s.height = (h / FH * 100).toFixed(3) + '%';
    };
    if (img.getAttribute('src') === src) { apply(); return Promise.resolve(); }
    const pre = new Image();
    pre.src = src;
    const done = () => { img.src = src; img.width = w; img.height = h; apply(); };
    return (pre.decode ? pre.decode() : Promise.resolve()).then(done, done);
  }

  function buildView() {
    const V = VIEWS[view];
    pinsBox.textContent = '';
    keys.textContent = '';
    pinEls = new Map();
    keyEls = new Map();
    const groups = {};
    V.pins.forEach((p) => {
      const [n, layer, x, y, title] = p;
      const [l, t] = pct(x, y);
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'at-pin';
      b.tabIndex = -1;
      b.style.left = l.toFixed(2) + '%';
      b.style.top = t.toFixed(2) + '%';
      b.textContent = n;
      b.setAttribute('aria-label', n + '. ' + title);
      b.addEventListener('click', () => select(n, { announce: true }));
      b.addEventListener('pointerenter', () => peek(n, true));
      b.addEventListener('pointerleave', () => peek(n, false));
      pinsBox.appendChild(b);
      pinEls.set(n, b);

      if (!groups[layer]) {
        const wrap = document.createElement('div');
        wrap.className = 'at-key-group';
        const h = document.createElement('p');
        h.className = 'at-key-h';
        h.id = 'at-key-h-' + layer;
        h.textContent = lname(view, layer);
        const ol = document.createElement('ol');
        ol.className = 'at-key';
        ol.setAttribute('aria-labelledby', h.id);
        wrap.append(h, ol);
        keys.appendChild(wrap);
        groups[layer] = ol;
      }
      const li = document.createElement('li');
      const kb = document.createElement('button');
      kb.type = 'button';
      kb.innerHTML = '<span class="at-key-n" aria-hidden="true">' + n + '</span><span class="at-key-t">' + esc(title) + '</span>';
      kb.setAttribute('aria-pressed', 'false');
      kb.addEventListener('click', () => select(n, { announce: true }));
      kb.addEventListener('pointerenter', () => peek(n, true));
      kb.addEventListener('pointerleave', () => peek(n, false));
      kb.addEventListener('focus', () => peek(n, true));
      kb.addEventListener('blur', () => peek(n, false));
      li.appendChild(kb);
      groups[layer].appendChild(li);
      keyEls.set(n, li);
    });
    if (V.pins.length > 10) keys.classList.add('is-long'); else keys.classList.remove('is-long');
  }

  function peek(n, on) {
    const a = pinEls.get(n), b = keyEls.get(n);
    if (a) a.classList.toggle('is-peek', on);
    if (b) b.classList.toggle('is-peek', on);
  }

  function setView(v, opts = {}) {
    if (!VIEWS[v]) return;
    view = v;
    const V = VIEWS[v];
    tabs.forEach((t) => {
      const on = t.dataset.view === v;
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      t.tabIndex = on ? 0 : -1;
    });
    $('at-panel').setAttribute('aria-labelledby', 'at-tab-' + v);
    room.querySelector('.at-hero').dataset.view = v;
    stage.classList.toggle('is-single', V.back);
    layerB.hidden = V.back;
    knob.hidden = V.back;
    cutline.hidden = V.back;
    $('at-side-a').textContent = V.la;
    $('at-side-b').textContent = V.lb;
    $('at-side-a').hidden = V.back;
    $('at-side-b').hidden = V.back;
    $('at-orient-l').textContent = V.back ? 'Patient’s left' : 'Patient’s right';
    $('at-orient-r').textContent = V.back ? 'Patient’s right' : 'Patient’s left';
    $('at-fig-name').textContent = V.back ? 'Back view' : 'Front view';
    figure.setAttribute('aria-label', V.name + ', ' + (V.back ? 'back view' : 'front view'));
    imgA.alt = V.back
      ? 'The muscles of the back, seen from behind, with numbered structures'
      : 'Front view of the body: ' + V.la.toLowerCase() + ' on the left of the line and ' + V.lb.toLowerCase() + ' on the right, with numbered structures';
    $('at-deeper').innerHTML = V.deeper;
    stage.classList.add('is-loading');
    const loads = [placePlate(imgA, V.a)];
    if (V.b) loads.push(placePlate(imgB, V.b));
    Promise.all(loads).then(() => stage.classList.remove('is-loading'));
    buildView();
    cancelAnimationFrame(anim);
    setCut(V.back ? 100 : V.cut);
    select(opts.n || 1, { quiet: !opts.n });
    if (opts.announce) say(V.name + ': ' + V.pins.length + ' numbered structures. ' + V.pins[(opts.n || 1) - 1][4] + ' selected.');
  }

  tabs.forEach((t, i) => {
    t.addEventListener('click', () => setView(t.dataset.view, { announce: true }));
    t.addEventListener('keydown', (e) => {
      const k = e.key;
      let j = -1;
      if (k === 'ArrowDown' || k === 'ArrowRight') j = (i + 1) % tabs.length;
      else if (k === 'ArrowUp' || k === 'ArrowLeft') j = (i - 1 + tabs.length) % tabs.length;
      else if (k === 'Home') j = 0;
      else if (k === 'End') j = tabs.length - 1;
      if (j < 0) return;
      e.preventDefault();
      tabs[j].focus();
      setView(tabs[j].dataset.view, { announce: true });
    });
    t.addEventListener('pointerenter', () => {
      const V = VIEWS[t.dataset.view];
      [V.a, V.b].filter(Boolean).forEach((k) => { const im = new Image(); im.src = PLATES[k][0]; });
    }, { once: true });
  });

  /* Dragging the line: the knob, the line itself, or with a mouse anywhere on the figure that is not a pin. */
  let drag = null;
  const cutFromEvent = (e) => {
    const r = stage.getBoundingClientRect();
    return (e.clientX - r.left) / r.width * 100;
  };
  const startDrag = (e) => {
    if (VIEWS[view].back || e.button > 0) return;
    if (e.target.closest('.at-pin')) return;
    if (e.currentTarget === stage && e.pointerType !== 'mouse' && e.target !== cutline && !knob.contains(e.target)) return;
    e.preventDefault();
    cancelAnimationFrame(anim);
    drag = e.pointerId;
    stage.setPointerCapture(e.pointerId);
    stage.classList.add('is-dragging');
    setCut(cutFromEvent(e));
    if (e.pointerType === 'mouse' || knob.contains(e.target)) knob.focus({ preventScroll: true });
  };
  stage.addEventListener('pointerdown', startDrag);
  stage.addEventListener('pointermove', (e) => { if (drag === e.pointerId) setCut(cutFromEvent(e)); });
  const endDrag = (e) => {
    if (drag !== e.pointerId) return;
    drag = null;
    stage.classList.remove('is-dragging');
  };
  stage.addEventListener('pointerup', endDrag);
  stage.addEventListener('pointercancel', endDrag);
  knob.addEventListener('keydown', (e) => {
    const k = e.key;
    let v = null;
    if (k === 'ArrowLeft' || k === 'ArrowDown') v = cut - 2;
    else if (k === 'ArrowRight' || k === 'ArrowUp') v = cut + 2;
    else if (k === 'PageDown') v = cut - 10;
    else if (k === 'PageUp') v = cut + 10;
    else if (k === 'Home') v = 2;
    else if (k === 'End') v = 98;
    if (v === null) return;
    e.preventDefault();
    cancelAnimationFrame(anim);
    setCut(v);
  });

  $('at-l-jump').addEventListener('click', (e) => {
    const b = e.target.closest('.at-jump');
    if (!b) return;
    if (b.dataset.plane) {
      setPlane(b.dataset.plane);
      const sec = $('planes');
      sec.scrollIntoView({ behavior: reduce.matches ? 'auto' : 'smooth', block: 'start' });
      $('pl-tab-' + b.dataset.plane).focus({ preventScroll: true });
      return;
    }
    setView(b.dataset.view, { n: Number(b.dataset.n), announce: true });
    const tab = $('at-tab-' + b.dataset.view);
    if (tab) tab.focus({ preventScroll: true });
  });

  setView('muscles');

  /* ---------- Planes ---------- */
  const plFigure = $('pl-figure');
  const plTabs = Array.from(room.querySelectorAll('.pl-tab'));
  const plCaps = {
    coronal: 'The coronal plane faces you in this front view. Move it from the front of the body to the back.',
    transverse: 'The transverse plane runs across the body. This one crosses the chest at the level of the heart.',
    sagittal: 'The sagittal plane runs from front to back. Move it across the body; on the midline it is the median plane.'
  };

  function setPlane(p) {
    plTabs.forEach((t) => {
      const on = t.dataset.plane === p;
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      t.tabIndex = on ? 0 : -1;
      $('pl-panel-' + t.dataset.plane).hidden = !on;
    });
    plFigure.dataset.plane = p;
    $('pl-cap').textContent = plCaps[p];
    if (p === 'coronal') loadCoronal();
    renderSag();
  }
  plTabs.forEach((t, i) => {
    t.addEventListener('click', () => setPlane(t.dataset.plane));
    t.addEventListener('keydown', (e) => {
      const k = e.key;
      let j = -1;
      if (k === 'ArrowRight' || k === 'ArrowDown') j = (i + 1) % plTabs.length;
      else if (k === 'ArrowLeft' || k === 'ArrowUp') j = (i - 1 + plTabs.length) % plTabs.length;
      else if (k === 'Home') j = 0;
      else if (k === 'End') j = plTabs.length - 1;
      if (j < 0) return;
      e.preventDefault();
      plTabs[j].focus();
      setPlane(plTabs[j].dataset.plane);
    });
  });

  /* A key of numbered names beside a picture: hovering or focusing either one lights both. */
  function keyed(pinsEl, keyEl, items, place) {
    pinsEl.textContent = '';
    keyEl.textContent = '';
    items.forEach(([n, text, x, y]) => {
      const pin = document.createElement('span');
      pin.className = 'pl-pin';
      pin.textContent = n;
      pin.setAttribute('aria-hidden', 'true');
      const [l, t] = place(x, y);
      pin.style.left = l + '%';
      pin.style.top = t + '%';
      pinsEl.appendChild(pin);
      const li = document.createElement('li');
      li.tabIndex = 0;
      li.innerHTML = '<span class="at-key-n" aria-hidden="true">' + n + '</span><span>' + esc(text) + '</span>';
      li.setAttribute('aria-label', n + '. ' + text);
      const on = () => { pin.classList.add('is-hot'); li.classList.add('is-hot'); };
      const off = () => { pin.classList.remove('is-hot'); li.classList.remove('is-hot'); };
      li.addEventListener('pointerenter', on);
      li.addEventListener('pointerleave', off);
      li.addEventListener('focus', on);
      li.addEventListener('blur', off);
      pin.addEventListener('pointerenter', on);
      pin.addEventListener('pointerleave', off);
      keyEl.appendChild(li);
    });
  }

  /* Coronal: 42 cuts from the home page's section series, with their labels. */
  const corRange = $('cor-range');
  const corImg = $('cor-img');
  let cor = null, corLoading = null;
  function loadCoronal() {
    if (cor || corLoading) return corLoading;
    corLoading = fetch(new URL('coronal.json', BASE))
      .then((r) => r.json())
      .then((d) => { cor = d; renderCor(); })
      .catch(() => { corLoading = null; });
    return corLoading;
  }
  /* Numbers 1 to 10 always show; of the cut's further structures, keep up to three whose pins stand clear of the rest. */
  function corLabels(l) {
    const keep = l.filter((a) => a[0] <= 10);
    const clear = (a) => keep.every((b) => Math.hypot((a[2] - b[2]) / cor.crop[2], (a[3] - b[3]) / cor.crop[3] * 880 / 600) > .07);
    l.filter((a) => a[0] > 10).forEach((a) => { if (keep.length < 13 && keep.filter((b) => b[0] > 10).length < 3 && clear(a)) keep.push(a); });
    return keep;
  }
  function corPlace(x, y) {
    const c = cor.crop;
    return [((x - c[0]) / c[2] * 100).toFixed(2), ((y - c[1]) / c[3] * 100).toFixed(2)];
  }
  function renderCor() {
    if (!cor) return;
    const i = Number(corRange.value);
    const f = cor.frames[i];
    const p = Math.round(f.f * 100);
    const txt = p + '% of the way from front to back';
    corImg.src = '/img/interactive/' + f.img;
    corImg.alt = 'Coronal section of the trunk, ' + txt;
    $('cor-out').textContent = p + '%';
    corRange.setAttribute('aria-valuetext', txt);
    keyed($('cor-pins'), $('cor-key'), corLabels(f.l), corPlace);
    $('cor-empty').hidden = f.l.length > 0;
    [i - 1, i + 1].forEach((j) => { if (cor.frames[j]) { const im = new Image(); im.src = '/img/interactive/' + cor.frames[j].img; } });
  }
  corRange.addEventListener('input', () => { if (cor) renderCor(); else loadCoronal(); });

  /* Transverse: one slice from below, labelled in the slice's own pixels (2030 x 1149). */
  const TRA = [
    [1, 'Sternum', 1038, 199], [2, 'Pectoralis major', 608, 123], [3, 'Right ventricle', 1048, 300],
    [4, 'Left ventricle', 1236, 414], [5, 'Right atrium', 994, 552], [6, 'Left atrium', 1039, 586],
    [7, 'Right lung', 543, 476], [8, 'Left lung', 1411, 447], [9, 'Liver, the top of its dome', 805, 508],
    [10, 'Diaphragm', 705, 404], [11, 'Oesophagus', 1028, 623], [12, 'Descending aorta', 1093, 706],
    [13, 'Thoracic vertebra', 1117, 908], [14, 'Latissimus dorsi', 373, 774]
  ];
  keyed($('tra-pins'), $('tra-key'), TRA, (x, y) => [(x / 2030 * 100).toFixed(2), (y / 1149 * 100).toFixed(2)]);

  /* Sagittal: the plane's distance from the midline, -40 to 40, spans 400 px of the frame each way. */
  const sagRange = $('sag-range');
  const sagLine = room.querySelector('.pl-sag-line');
  const sagWash = room.querySelector('.pl-sag-wash');
  const SAG_BANDS = [
    [6, 'median', [['Sternum', 640], ['Vertebral column', 1000], ['Pubic symphysis', 1185]],
      'On the midline, the plane passes through the sternum, the bodies of the vertebrae and the pubic symphysis. They are marked on the figure.'],
    [70, 'near', [['Costal cartilages', 700], ['Pubic bone', 1170]],
      'Just beside the midline it cuts the costal cartilages, the lung beside the heart and the body of the pubic bone, and runs down the inner thigh.'],
    [165, 'mid', [['Clavicle', 500], ['Hip bone', 1010], ['Patella', 1682], ['Tibia', 1787]],
      'Halfway out, it cuts the clavicle, the rib cage and the hip bone, then runs down the femur, the patella and the tibia.'],
    [260, 'side', [['Humerus', 707]],
      'At the shoulder, it misses most of the trunk and cuts the side of the rib cage, the shoulder joint and the humerus.'],
    [400, 'arm', [['Radius', 1045]],
      'Out here the plane misses the trunk and cuts only the upper limb: the elbow and the forearm, with the radius on the thumb side.']
  ];
  function renderSag() {
    const v = Number(sagRange.value);
    const dx = v / 40 * 400;
    const x = 457.5 + dx;
    sagLine.setAttribute('x1', x); sagLine.setAttribute('x2', x);
    sagWash.setAttribute('x', dx >= 0 ? x : 0);
    sagWash.setAttribute('width', dx >= 0 ? 915 - x : x);
    const ad = Math.abs(dx);
    const band = SAG_BANDS.find((b) => ad <= b[0]);
    const sideW = v < 0 ? 'right' : 'left';
    let out, text;
    if (band[1] === 'median') {
      out = 'Median plane';
      text = band[3];
    } else {
      out = 'Parasagittal, patient’s ' + sideW;
      text = 'A parasagittal plane on the patient’s ' + sideW + '. ' + band[3];
      if (band[1] === 'near' && v > 0) text = text.replace('the lung beside the heart', 'the left lung and the heart');
    }
    $('sag-out').textContent = out;
    sagRange.setAttribute('aria-valuetext', band[1] === 'median' ? 'On the midline: median plane' : out + ', a parasagittal plane');
    $('sag-now').textContent = text;
    const mid = $('pl-mid');
    mid.textContent = '';
    if (plFigure.dataset.plane !== 'sagittal') return;
    band[2].forEach(([name, y]) => {
      const d = document.createElement('span');
      d.className = 'pl-dot';
      d.style.left = (x / 915 * 100).toFixed(2) + '%';
      d.style.top = ((y - FY) / FH * 100).toFixed(2) + '%';
      d.title = name;
      mid.appendChild(d);
    });
  }
  sagRange.addEventListener('input', renderSag);

  /* Load the coronal series, and the transverse slice that waits in its hidden panel, when the planes come near. */
  const nearPlanes = () => { loadCoronal(); $('tra-stage').querySelector('img').loading = 'eager'; };
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((es) => {
      if (es.some((e) => e.isIntersecting)) { nearPlanes(); io.disconnect(); }
    }, { rootMargin: '600px 0px' });
    io.observe($('planes'));
  } else {
    nearPlanes();
  }
})();
