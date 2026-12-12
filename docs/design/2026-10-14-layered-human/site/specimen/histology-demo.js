(function () {
  'use strict';

  function initHistology(root) {
    var caption = root.querySelector('.histo-caption');
    if (!caption || root.dataset.histoReady) return;
    root.dataset.histoReady = 'true';

    var stage = root.querySelector('.histo-stage');
    var viewport = root.querySelector('.histo-viewport');
    var plane = root.querySelector('.histo-image-plane');
    var image = plane.querySelector('img');
    var leaders = root.querySelector('.histo-leaders');
    var paths = leaders.querySelectorAll('path');
    var zoom = root.querySelector('[data-histo-zoom]');
    var zoomValue = root.querySelector('[data-histo-zoom-value]');
    var reset = root.querySelector('[data-histo-reset]');
    var status = root.querySelector('[data-histo-status]');
    var buttons = Array.prototype.slice.call(root.querySelectorAll('button[data-histo-feature]'));
    var features = {};
    var hover = null, focused = null, tapped = null, lastFeature = null;
    var inputMode = 'keyboard', pointerType = 'mouse';
    var magnification = 1, frame = 0, failed = false;
    var zoomAnchor = { x: 640, y: 479 };

    root.querySelectorAll('.histo-key-button').forEach(function (button) {
      var id = button.dataset.histoFeature;
      features[id] = {
        name: button.dataset.histoName,
        x: Number(button.dataset.histoX),
        y: Number(button.dataset.histoY),
        pin: root.querySelector('.histo-pin[data-histo-feature="' + id + '"]')
      };
    });

    function current() { return hover || focused || tapped; }
    function clamp(value, min, max) { return Math.max(min, Math.min(max, value)); }
    function point(value) { return Math.round(value * 100) / 100; }
    function scheduleDraw() {
      if (frame) return;
      frame = window.requestAnimationFrame(function () { frame = 0; draw(); });
    }
    function update(announce) {
      var id = current();
      if (id) {
        lastFeature = id;
        // A key can inspect a feature that is outside the current zoomed crop.
        if (magnification > 1 && features[id].pin.hidden) zoomAnchor = features[id];
      }
      buttons.forEach(function (button) {
        var active = button.dataset.histoFeature === id;
        button.classList.toggle('is-active', active);
        button.setAttribute('aria-pressed', String(active));
      });
      caption.hidden = !id;
      leaders.toggleAttribute('hidden', !id);
      if (id) caption.textContent = features[id].name;
      if (announce) status.textContent = id ? features[id].name : 'Slide label cleared.';
      scheduleDraw();
    }
    function clear() { hover = focused = tapped = null; update(false); }

    function draw() {
      if (failed) return;
      var width = viewport.clientWidth, height = viewport.clientHeight;
      if (!width || !height) return;
      var sourceScale = width / 1280;
      // Zoom changes center on the last inspected feature. A later hover does
      // not move its own marker out from underneath the pointer.
      var tx = clamp(width / 2 - zoomAnchor.x * sourceScale * magnification, width * (1 - magnification), 0);
      var ty = clamp(height / 2 - zoomAnchor.y * sourceScale * magnification, height * (1 - magnification), 0);
      plane.style.transform = 'translate(' + point(tx) + 'px,' + point(ty) + 'px) scale(' + magnification + ')';

      Object.keys(features).forEach(function (id) {
        var f = features[id];
        f.screenX = f.x * sourceScale * magnification + tx;
        f.screenY = f.y * sourceScale * magnification + ty;
        f.pin.style.left = point(f.screenX) + 'px';
        f.pin.style.top = point(f.screenY) + 'px';
        f.pin.hidden = f.screenX < 9 || f.screenX > width - 9 || f.screenY < 9 || f.screenY > height - 9;
      });

      var active = current();
      if (active) {
        var target = features[active], stageRect = stage.getBoundingClientRect(), viewRect = viewport.getBoundingClientRect();
        var ox = viewRect.left - stageRect.left, oy = viewRect.top - stageRect.top;
        var x = ox + target.screenX, y = oy + target.screenY;
        var outside = ox >= 100, right = outside ? target.screenX >= width / 2 : target.screenX < width / 2;
        caption.dataset.placement = outside ? 'wall' : 'photo';
        caption.style.maxWidth = (outside ? Math.min(170, ox - 32) : Math.min(135, stageRect.width * .38)) + 'px';
        var captionWidth = caption.getBoundingClientRect().width;
        var left = outside ? (right ? ox + width + 24 : ox - captionWidth - 24) :
          (right ? stageRect.width - captionWidth - 8 : 8);
        caption.style.left = point(left) + 'px';
        caption.style.top = point(y) + 'px';
        caption.dataset.side = right ? 'right' : 'left';
        var railX = right ? left - 7 : left + captionWidth + 7;
        var path = 'M' + point(railX) + ',' + point(y - 7) +
          'V' + point(y + 7) + 'M' + point(railX) + ',' + point(y) +
          'H' + point(x);
        paths.forEach(function (line) { line.setAttribute('d', path); });
        leaders.setAttribute('viewBox', '0 0 ' + point(stageRect.width) + ' ' + point(stageRect.height));
      }
      root.classList.add('is-ready');
    }

    // Small-screen targets can overlap; resolve a tap to the nearest real point.
    function nearest(event, fallback) {
      if (!Number.isFinite(event.clientX) || !Number.isFinite(event.clientY)) return fallback;
      var rect = viewport.getBoundingClientRect();
      var x = event.clientX - rect.left, y = event.clientY - rect.top;
      var closest = fallback, distance = 24 * 24;
      Object.keys(features).forEach(function (id) {
        var f = features[id];
        if (f.pin.hidden) return;
        var d = Math.pow(f.screenX - x, 2) + Math.pow(f.screenY - y, 2);
        if (d < distance) { closest = id; distance = d; }
      });
      return closest;
    }

    buttons.forEach(function (button) {
      var id = button.dataset.histoFeature;
      button.addEventListener('pointerenter', function (event) {
        if (event.pointerType === 'touch' || event.pointerType === 'pen') return;
        tapped = null;
        hover = id;
        update(false);
      });
      button.addEventListener('pointerleave', function (event) {
        if (event.pointerType === 'touch' || event.pointerType === 'pen') return;
        hover = null;
        update(false);
      });
      button.addEventListener('focus', function () {
        if (inputMode !== 'keyboard') return;
        focused = id;
        update(true);
      });
      button.addEventListener('blur', function () { focused = null; update(false); });
      button.addEventListener('click', function (event) {
        var target = button.classList.contains('histo-pin') ? nearest(event, id) : id;
        if (inputMode === 'keyboard') focused = target;
        else if (pointerType === 'touch' || pointerType === 'pen') tapped = target;
        else hover = target;
        update(true);
      });
      button.addEventListener('keydown', function (event) {
        var direction = event.key === 'ArrowRight' || event.key === 'ArrowDown' ? 1 :
          event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? -1 : 0;
        if (!direction && event.key !== 'Home' && event.key !== 'End') return;
        event.preventDefault();
        var index = event.key === 'Home' ? 1 : event.key === 'End' ? 5 :
          ((Number(id) - 1 + direction + 5) % 5) + 1;
        inputMode = 'keyboard';
        hover = tapped = null;
        root.querySelector('.histo-key-button[data-histo-feature="' + index + '"]').focus({ preventScroll: true });
      });
    });

    document.addEventListener('pointerdown', function (event) {
      inputMode = 'pointer';
      pointerType = event.pointerType || 'mouse';
      focused = tapped = null;
      if (pointerType === 'touch' || pointerType === 'pen') hover = null;
      var button = event.target.closest && event.target.closest('button[data-histo-feature]');
      if (!button || !root.contains(button)) clear();
      else update(false);
    });
    document.addEventListener('keydown', function (event) {
      inputMode = 'keyboard';
      if (event.key === 'Escape') clear();
    });

    zoom.addEventListener('input', function () {
      magnification = Number(zoom.value) / 100;
      zoomAnchor = lastFeature ? features[lastFeature] : { x: 640, y: 479 };
      zoomValue.value = magnification.toFixed(1) + '×';
      zoom.setAttribute('aria-valuetext', magnification.toFixed(1) + ' times magnification');
      reset.disabled = magnification === 1;
      scheduleDraw();
    });
    reset.addEventListener('click', function () {
      magnification = 1;
      zoomAnchor = { x: 640, y: 479 };
      zoom.value = '100';
      zoomValue.value = '1.0×';
      zoom.setAttribute('aria-valuetext', '1 times magnification');
      reset.disabled = true;
      clear();
      status.textContent = 'Full slide restored.';
    });
    function imageFailed() {
      failed = true;
      clear();
      root.querySelector('.histo-error').hidden = false;
      root.classList.remove('is-ready');
      status.textContent = 'The slide could not be loaded. Use the original image link below.';
    }
    image.addEventListener('error', imageFailed);
    image.addEventListener('load', scheduleDraw);
    if (image.complete && !image.naturalWidth) imageFailed();
    if (window.ResizeObserver) new ResizeObserver(scheduleDraw).observe(stage);
    else window.addEventListener('resize', scheduleDraw, { passive: true });
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(scheduleDraw);
    update(false);
  }
  function start() { document.querySelectorAll('[data-histology-demo]').forEach(initHistology); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
}());
