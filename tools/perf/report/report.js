"use strict";

// No requests, persistence, or dynamic HTML. All observations are in the document.
function selected(kind, requested) {
  if (!requested) return true;
  if (requested === "paired") return kind !== "unpaired";
  return requested === kind;
}

function matchesRow(data, text, filters) {
  const query = (filters.search || "").trim().toLowerCase();
  if (query && !text.toLowerCase().includes(query)) return false;
  return ["group", "device", "renderer", "metric", "unit"].every(
    key => !filters[key] || data[key] === filters[key]
  );
}

function initChart(chart) {
  const form = chart.querySelector("form");
  if (!form) return;
  const controls = [...form.querySelectorAll("[data-filter]")];
  const stats = form.querySelector('[data-filter="stat"]');
  const studies = [...chart.querySelectorAll(".study")].map(group => ({
    group,
    axes: [...group.querySelectorAll(".ruler")],
    rows: [...group.querySelectorAll(".row")].map(row => ({
      row,
      text: row.querySelector(".case").textContent + " " + Object.values(row.dataset).join(" "),
      results: [...row.querySelectorAll(".result")]
    }))
  }));
  const total = studies.reduce((n, study) => n + study.rows.length, 0);
  function apply() {
    const filters = Object.fromEntries(controls.map(control => [control.dataset.filter, control.value]));
    const stat = filters.stat || "both";
    chart.dataset.show = stat;
    let count = 0;
    for (const {group, rows, axes} of studies) {
      const visibleStats = new Set();
      for (const {row, text, results} of rows) {
        const ok = matchesRow(row.dataset, text, filters);
        const visible = results.filter(result => stat === "both" || result.dataset.stat === stat);
        const show = ok && visible.some(result => selected(result.dataset.kind, filters.kind));
        row.hidden = !show;
        if (show) {
          count++;
          visible.forEach(result => visibleStats.add(result.dataset.stat));
        }
        for (const result of results) result.hidden = !visible.includes(result);
      }
      for (const axis of axes) axis.hidden = !visibleStats.has(axis.dataset.stat);
      group.hidden = !visibleStats.size;
    }
    chart.querySelector(".matched").textContent = count
      ? count + " of " + total + (total === 1 ? " row" : " rows")
      : "No matching rows. Change a filter or choose Reset.";
  }
  function resetStat() {
    if (stats) stats.value = chart.dataset.initial;
    apply();
  }
  form.addEventListener("input", apply);
  form.addEventListener("submit", event => event.preventDefault());
  form.addEventListener("reset", event => {
    event.preventDefault();
    for (const control of controls) control.value = "";
    resetStat();
  });
  resetStat();
  chart.classList.add("ready");
}

function setPosition(plate, range, value) {
  const percent = Math.round(Math.min(100, Math.max(0, value)));
  range.value = String(percent);
  range.setAttribute("aria-valuetext", percent + "% before, " + (100 - percent) + "% after");
  plate.style.setProperty("--before", percent + "%");
  plate.dataset.edge = percent === 0 || percent === 100 ? "yes" : "no";
}

function initPlate(plate) {
  const stage = plate.querySelector(".captures");
  const images = [...plate.querySelectorAll("img")];
  const caption = plate.querySelector(".dimensions");
  function ready() {
    if (!images.every(img => img.complete)) return;
    if (images.some(img => !img.naturalWidth)) {
      caption.textContent = "An embedded image could not be decoded. Review the source captures.";
      return;
    }
    const sizes = images.map(img => img.naturalWidth + " × " + img.naturalHeight);
    if (images.length === 1) {
      caption.textContent = sizes[0] + " px";
      return;
    }
    if (sizes[0] !== sizes[1]) {
      caption.textContent = "Different image sizes. Before " + sizes[0] + " px, after " + sizes[1] + " px.";
      return;
    }
    const range = plate.querySelector('input[type="range"]');
    const update = value => setPosition(plate, range, value);
    caption.textContent = sizes[0] + " px · Drag across the image or use the slider.";
    stage.classList.add("aligned");
    plate.querySelector(".split").hidden = false;
    range.addEventListener("input", () => update(range.valueAsNumber));
    for (const btn of plate.querySelectorAll("[data-split]")) {
      btn.addEventListener("click", () => update(Number(btn.dataset.split)));
    }
    function drag(event) {
      const bounds = stage.getBoundingClientRect();
      if (bounds.width) update((event.clientX - bounds.left) / bounds.width * 100);
    }
    stage.addEventListener("pointerdown", event => {
      if (event.button || !event.isPrimary) return;
      stage.setPointerCapture(event.pointerId);
      drag(event);
    });
    stage.addEventListener("pointermove", event => {
      if (stage.hasPointerCapture(event.pointerId)) drag(event);
    });
    update(50);
  }
  for (const img of images) {
    if (!img.complete) {
      img.addEventListener("load", ready, {once: true});
      img.addEventListener("error", ready, {once: true});
    }
  }
  ready();
}

function initGallery(gallery) {
  const plates = [...gallery.querySelectorAll(".plate")];
  const picker = gallery.querySelector(".scenes");
  const expand = gallery.querySelector(".expand");
  function showScene() {
    const current = picker ? picker.selectedIndex : 0;
    plates.forEach((plate, i) => { plate.hidden = i !== current; });
  }
  if (picker) picker.addEventListener("change", showScene);
  showScene();
  plates.forEach(initPlate);
  expand.addEventListener("click", () => {
    const wide = gallery.parentElement.classList.toggle("wide");
    expand.setAttribute("aria-pressed", String(wide));
    expand.textContent = wide ? "Fit to overview" : "Enlarge";
    gallery.scrollIntoView({block: "start"});
  });
  gallery.classList.add("ready");
}

function revealCitation() {
  const target = document.getElementById(location.hash.slice(1));
  if (target && target.classList.contains("source")) {
    target.open = true;
    target.querySelector("summary").focus({preventScroll: true});
    target.scrollIntoView({block: "start"});
  }
}

if (typeof document !== "undefined") {
  document.querySelectorAll(".chart").forEach(initChart);
  document.querySelectorAll(".gallery").forEach(initGallery);
  window.addEventListener("hashchange", revealCitation);
  document.addEventListener("click", event => {
    const link = event.target.closest("a.ref");
    if (link && link.hash === location.hash) revealCitation();
  });
  revealCitation();
}
