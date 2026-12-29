"use strict";

const COLORS = { A: "#1b3a6b", B: "#0e6b6b", C: "#6b3b5e", muted: "#9a9488", ink: "#1d1d1b" };
let DATA = null;
let currentIndex = 0;

function el(id) { return document.getElementById(id); }

// Format a number straight from results.json with no re-rounding or rescaling.
function val(x) { return String(x); }

function svgEl(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
  if (text !== undefined) node.textContent = text;
  return node;
}

function shadeAlpha(p) { return 0.08 + 0.82 * Math.max(0, Math.min(1, p)); }

// Draw SVGs at exact container pixels (viewBox width == rendered width) so 12px labels
// are never scaled down into tiny text.
function chartPixelWidth(box, fallback) {
  const cw = box && typeof box.clientWidth === "number" && box.clientWidth > 0
    ? Math.round(box.clientWidth) : fallback;
  return Math.max(280, cw);
}

function renderShading(q) {
  const box = el("answer-shading");
  box.innerHTML = "";
  if (!q.tokens || q.tokens.length === 0) {
    box.textContent = "(no answer words)";
    return;
  }
  for (const tok of q.tokens) {
    const span = document.createElement("span");
    span.className = "word";
    span.textContent = tok.text;
    const a = shadeAlpha(tok.prob);
    span.style.backgroundColor = `rgba(27, 58, 107, ${a.toFixed(3)})`;
    span.style.color = a > 0.55 ? "#ffffff" : "#1d1d1b";
    span.title = `${q.id} word probability ${val(tok.prob)}`;
    box.appendChild(span);
  }
}

function renderLegend() {
  const box = el("shade-legend");
  box.innerHTML = "";
  for (const p of [0.2, 0.4, 0.6, 0.8, 1.0]) {
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.backgroundColor = `rgba(27, 58, 107, ${shadeAlpha(p).toFixed(3)})`;
    box.appendChild(sw);
  }
  const txt = document.createElement("span");
  txt.className = "legend-text";
  txt.textContent = "Less sure  →  More sure";
  box.appendChild(txt);
}

function renderB(q) {
  const box = el("b-chart");
  box.innerHTML = "";
  const keys = DATA.meta.layer_indices;
  const typicalC = DATA.typical.correct;
  const typicalW = DATA.typical.wrong;
  const signals = keys.map((k) => q.layers[String(k)].signal);
  const allVals = [...typicalC, ...typicalW, ...signals, 0];
  const bound = Math.max(0.2, ...allVals.map((v) => Math.abs(v))) * 1.15;

  const W = chartPixelWidth(box, 500);
  const padX = 12, padTop = 32, bottomPad = 26, groupGap = 16, headerH = 20, barH = 14, barPitch = 22;
  const plotLeft = padX, plotRight = W - padX, plotW = plotRight - plotLeft;
  const zeroX = plotLeft + plotW / 2;
  const groupH = headerH + 3 * barPitch;
  const H = padTop + keys.length * groupH + (keys.length - 1) * groupGap + bottomPad;
  const scale = (v) => zeroX + (v / bound) * (plotW / 2);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": "Layer signals chart" });

  svg.appendChild(svgEl("line", { x1: zeroX, y1: padTop - 4, x2: zeroX, y2: H - bottomPad + 2,
    stroke: COLORS.ink, "stroke-width": 1 }));
  svg.appendChild(svgEl("text", { x: padX, y: 16, "text-anchor": "start", class: "axis-label" }, "Leans more wrong"));
  svg.appendChild(svgEl("text", { x: W - padX, y: 16, "text-anchor": "end", class: "axis-label" }, "Leans more correct"));
  svg.appendChild(svgEl("text", { x: zeroX, y: H - 6, "text-anchor": "middle", class: "axis-label" }, "0"));

  keys.forEach((layer, i) => {
    const gy = padTop + i * (groupH + groupGap);
    svg.appendChild(svgEl("text", { x: padX, y: gy + 15, "text-anchor": "start", class: "series-label" }, `Layer ${layer}`));
    const rows = [
      { v: typicalC[i], color: COLORS.B },
      { v: typicalW[i], color: COLORS.muted },
      { v: signals[i], color: COLORS.ink },
    ];
    rows.forEach((r, j) => {
      const y = gy + headerH + j * barPitch;
      const x = scale(Math.min(0, r.v));
      const w = Math.max(2, Math.abs(scale(r.v) - zeroX));
      svg.appendChild(svgEl("rect", { class: "bar", x, y, width: w, height: barH, fill: r.color }));
      const s = val(r.v);
      const estW = s.length * 7.2 + 4;
      let lx, anchor;
      if (r.v >= 0) {
        lx = x + w + 6;
        anchor = "start";
        if (lx + estW > plotRight) lx = Math.max(plotLeft, plotRight - estW);
      } else {
        lx = x - 6;
        anchor = "end";
        if (lx - estW < plotLeft) lx = Math.min(plotRight, plotLeft + estW);
      }
      svg.appendChild(svgEl("text", { x: lx, y: y + 11, "text-anchor": anchor, class: "value-label" }, s));
    });
  });
  box.appendChild(svg);

  const legend = document.createElement("p");
  legend.className = "legend";
  const items = [
    { color: COLORS.B, label: "Average signal of correct answers" },
    { color: COLORS.muted, label: "Average signal of wrong answers" },
    { color: COLORS.ink, label: "This answer's signal" },
  ];
  for (const item of items) {
    const wrap = document.createElement("span");
    wrap.className = "legend-item";
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.backgroundColor = item.color;
    const tx = document.createElement("span");
    tx.className = "legend-text";
    tx.textContent = item.label;
    wrap.appendChild(sw);
    wrap.appendChild(tx);
    legend.appendChild(wrap);
  }
  box.appendChild(legend);

  el("b-caption").textContent =
    "Bars show how much an inner picture leans toward typical correct answers versus wrong ones (higher means more like correct answers), for this answer and for the two group averages.";
  el("b-metrics").textContent =
    `B's estimate that this answer is wrong: ${val(q.p_wrong.B)} ` +
    `(flagged as wrong: ${q.flagged.B ? "yes" : "no"}). ` +
    "The group averages used to score this answer were built without this question's group.";
}

function renderC() {
  const box = el("c-chart");
  box.innerHTML = "";
  const wrongTotal = DATA.summary.n_wrong;
  const names = ["A", "B", "C"];
  const W = chartPixelWidth(box, 470);
  const padX = 12, topPad = 12, rowH = 48;
  const H = topPad + names.length * rowH + 4;
  const plotW = W - 2 * padX;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": "A B C comparison chart" });

  names.forEach((name, i) => {
    const m = DATA.methods[name];
    const y = topPad + i * rowH;
    const caughtW = wrongTotal ? (m.wrong_caught / wrongTotal) * plotW : 0;
    const missedW = wrongTotal ? (m.wrong_missed / wrongTotal) * plotW : 0;
    svg.appendChild(svgEl("text", { x: padX, y: y + 14, "text-anchor": "start", class: "series-label" }, name));
    svg.appendChild(svgEl("text", { x: padX + 26, y: y + 14, "text-anchor": "start", class: "value-label" },
      `${val(m.wrong_caught)} caught, ${val(m.wrong_missed)} missed`));
    svg.appendChild(svgEl("rect", { class: "bar", x: padX, y: y + 24, width: Math.max(0, caughtW), height: 16, fill: COLORS[name] }));
    svg.appendChild(svgEl("rect", { class: "bar", x: padX + caughtW, y: y + 24, width: Math.max(0, missedW), height: 16,
      fill: "#fffdf8", stroke: COLORS.muted, "stroke-width": 1 }));
  });
  box.appendChild(svg);
  const legend = document.createElement("p");
  legend.className = "legend";
  legend.textContent = "Solid colour = wrong answers caught. Pale = wrong answers missed.";
  box.appendChild(legend);

  el("c-caption").textContent =
    `Out of ${val(wrongTotal)} wrong answers, this chart counts how many each method flagged and how many it missed.`;
}

function renderWrongList() {
  const box = el("c-list");
  box.innerHTML = "";
  const wrong = DATA.questions.filter((q) => !q.correct);
  if (wrong.length === 0) {
    box.innerHTML = '<p class="empty-note">The model made no wrong answers in this run.</p>';
    el("c-list-caption").textContent = "Rows list wrong answers and whether each method caught or missed them.";
    return;
  }
  const table = document.createElement("table");
  table.className = "wrong-table";
  const thead = document.createElement("thead");
  const head = document.createElement("tr");
  for (const h of ["ID", "Right answer", "Model said", "A", "B", "C"]) {
    const th = document.createElement("th");
    th.textContent = h;
    head.appendChild(th);
  }
  thead.appendChild(head);
  table.appendChild(thead);
  const tbody = document.createElement("tbody");
  for (const q of wrong) {
    const tr = document.createElement("tr");
    for (const v of [q.id, q.expected, q.raw || "(blank)"]) {
      const td = document.createElement("td");
      td.textContent = v;
      tr.appendChild(td);
    }
    for (const name of ["A", "B", "C"]) {
      const td = document.createElement("td");
      td.className = q.flagged[name] ? "caught" : "missed";
      td.textContent = q.flagged[name] ? "caught" : "missed";
      tr.appendChild(td);
    }
    tr.addEventListener("click", () => selectById(q.id));
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  box.appendChild(table);
  el("c-list-caption").textContent =
    "Each row is one wrong answer; caught means the method flagged it and missed means it did not (click a row to open it).";
}

function makeTable(id, headers, rows) {
  const table = el(id);
  table.innerHTML = "";
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  headers.forEach((h, idx) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = h;
    if (idx === 0) th.className = "left-col";
    hr.appendChild(th);
  });
  thead.appendChild(hr);
  table.appendChild(thead);
  const tbody = document.createElement("tbody");
  for (const row of rows) {
    const tr = document.createElement("tr");
    row.forEach((cell, cidx) => {
      const node = cidx === 0 ? document.createElement("th") : document.createElement("td");
      if (cidx === 0) {
        node.scope = "row";
        node.className = "left-col " + (cell.cls || "");
        node.textContent = cell.text;
      } else {
        const pt = document.createElement("div");
        pt.className = "pt";
        pt.textContent = cell.pt;
        node.appendChild(pt);
        if (cell.ci) {
          const cid = document.createElement("div");
          cid.className = "ci";
          cid.textContent = cell.ci;
          node.appendChild(cid);
        }
      }
      tr.appendChild(node);
    });
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
}

function renderScores() {
  const s = DATA.summary;
  const ac = DATA.methods.always_correct;
  el("subtitle").textContent =
    `${val(s.n_questions)} questions · ${val(s.n_correct)} marked correct, ${val(s.n_wrong)} marked wrong · model accuracy ${val(s.model_accuracy)}.`;
  el("baseline-note").textContent =
    `Verdict: ${s.verdict} Always guessing "correct" gets accuracy ${val(ac.accuracy)} ` +
    `(${val(ac.wrong_caught)} of ${val(s.n_wrong)} wrong answers caught). A method flags an answer as wrong when its estimated chance of being wrong is at least ${val(DATA.meta.threshold)}.`;

  const mKeys = ["wrong_caught", "wrong_missed", "false_alarms", "precision", "recall", "f1", "auroc", "accuracy"];
  const mHeads = ["Method", "Wrong caught", "Wrong missed", "False alarms", "Precision", "Recall", "F1", "AUROC", "Accuracy"];
  const mLabels = {
    A: { text: "A · Output only", cls: "heading-a" },
    B: { text: "B · Inside only", cls: "heading-b" },
    C: { text: "C · Both together", cls: "heading-c" },
    always_correct: { text: "Always say correct", cls: "" },
    category_only: { text: "Guess by subject rate", cls: "" },
  };
  const scoreRows = ["A", "B", "C", "always_correct", "category_only"].map((name) => {
    const m = DATA.methods[name];
    const row = [mLabels[name]];
    for (const k of mKeys) {
      const ci = m.ci95[k];
      row.push({ pt: val(m[k]), ci: `${val(ci[0])} to ${val(ci[1])}` });
    }
    return row;
  });
  makeTable("score-table", mHeads, scoreRows);

  const cats = ["arithmetic", "logic", "science"];
  const cHeads = ["Subject", "Wrong", "Total", "Wrong rate"];
  for (const name of ["A", "B", "C"]) {
    cHeads.push(`${name} caught`, `${name} missed`, `${name} false alarms`);
  }
  const catRows = cats.map((cat) => {
    const c = s.category_summary[cat];
    const row = [
      { text: cat },
      { pt: val(c.n_wrong) },
      { pt: val(c.n_total) },
      { pt: val(c.wrong_rate) },
    ];
    for (const name of ["A", "B", "C"]) {
      const cm = c.methods[name];
      row.push(
        { pt: val(cm.wrong_caught) },
        { pt: val(cm.wrong_missed) },
        { pt: val(cm.false_alarms) },
      );
    }
    return row;
  });
  makeTable("cat-table", cHeads, catRows);

  const warnBox = el("warnings");
  warnBox.innerHTML = "";
  for (const name of ["A", "B", "C"]) {
    const p = document.createElement("p");
    p.className = DATA.methods[name].category_warning ? "warning-note warn" : "warning-note ok-note";
    p.textContent = DATA.methods[name].category_warning_text;
    warnBox.appendChild(p);
  }
}

function signalColor(v) {
  const max = 1.2;
  const t = Math.max(0, Math.min(1, Math.abs(v) / max));
  return v >= 0 ? `rgba(14, 107, 107, ${(0.08 + 0.85 * t).toFixed(3)})`
                : `rgba(107, 59, 94, ${(0.08 + 0.85 * t).toFixed(3)})`;
}

function renderHeatmap() {
  const box = el("heatmap");
  box.innerHTML = "";
  const keys = DATA.meta.layer_indices;
  const table = document.createElement("table");
  table.className = "heatmap-table";
  const thead = document.createElement("thead");
  const head = document.createElement("tr");
  head.appendChild(document.createElement("th"));
  for (const k of keys) {
    const th = document.createElement("th");
    th.textContent = `Layer ${k}`;
    head.appendChild(th);
  }
  thead.appendChild(head);
  table.appendChild(thead);
  const tbody = document.createElement("tbody");
  DATA.questions.forEach((q) => {
    const tr = document.createElement("tr");
    tr.className = "heat-row";
    const id = document.createElement("td");
    id.className = "heat-id";
    id.textContent = q.id;
    tr.appendChild(id);
    for (const k of keys) {
      const td = document.createElement("td");
      const cell = document.createElement("div");
      cell.className = "heat-cell";
      cell.style.backgroundColor = signalColor(q.layers[String(k)].signal);
      cell.title = `${q.id} layer ${k}: ${val(q.layers[String(k)].signal)}`;
      td.appendChild(cell);
      tr.appendChild(td);
    }
    tr.addEventListener("click", () => selectById(q.id));
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  box.appendChild(table);
  const legend = document.createElement("p");
  legend.className = "legend";
  legend.textContent = "Darker teal = leans more like a correct answer. Darker plum = leans more like a wrong answer.";
  box.appendChild(legend);
  el("heatmap-caption").textContent =
    "Each row is one question and each column is one inner layer; colour shows which way that layer's signal leans (click a row to open it).";
}

function renderGrid() {
  const box = el("question-grid");
  box.innerHTML = "";
  DATA.questions.forEach((q, idx) => {
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = "q-tile" + (q.correct ? "" : " wrong") + (idx === currentIndex ? " active" : "");
    tile.textContent = q.id;
    tile.title = `${q.id}: ${q.question}`;
    tile.addEventListener("click", () => selectById(q.id));
    box.appendChild(tile);
  });
  el("grid-caption").textContent =
    `Each square is one of ${val(DATA.summary.n_questions)} questions; a red border marks a wrong answer and a dark outline marks the open question (click to open).`;
}

function renderPicker() {
  const select = el("picker-select");
  select.innerHTML = "";
  DATA.questions.forEach((q, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${q.id} · ${q.category} · ${q.question}`;
    select.appendChild(opt);
  });
  select.value = String(currentIndex);
}

function renderCurrent() {
  const q = DATA.questions[currentIndex];
  el("question-line").textContent = q.question;
  el("picker-select").value = String(currentIndex);
  el("picker-status").textContent =
    `${q.correct ? "Marked correct" : "Marked wrong"} · group ${q.group}`;
  renderShading(q);
  el("a-metrics").textContent =
    `Word certainty — mean ${val(q.a_features.mean_prob)}, lowest ${val(q.a_features.min_prob)}, ` +
    `first ${val(q.a_features.first_prob)}, last ${val(q.a_features.last_prob)}. ` +
    `A's estimate that this answer is wrong: ${val(q.p_wrong.A)} (flagged as wrong: ${q.flagged.A ? "yes" : "no"}). ` +
    `Right answer: ${q.expected}. Reviewed mark: ${q.correct ? "correct" : "wrong"}.`;
  renderB(q);
  renderGrid();
}

function selectIndex(idx) {
  currentIndex = Math.max(0, Math.min(DATA.questions.length - 1, idx));
  renderCurrent();
}

function selectById(id) {
  const idx = DATA.questions.findIndex((q) => q.id === id);
  if (idx >= 0) selectIndex(idx);
}

function init(data) {
  DATA = data;
  if (data.meta && data.meta.fake) {
    const b = document.createElement("div");
    b.className = "error-banner";
    b.textContent = "Preview file detected (meta.fake is true): these are not real analysis scores.";
    document.body.insertBefore(b, document.body.firstChild);
    return;
  }
  renderLegend();
  renderPicker();
  renderC();
  renderWrongList();
  renderScores();
  renderHeatmap();

  el("picker-select").addEventListener("change", (e) => selectIndex(Number(e.target.value)));
  el("prev-btn").addEventListener("click", () => selectIndex(currentIndex - 1));
  el("next-btn").addEventListener("click", () => selectIndex(currentIndex + 1));
  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      if (resizeTimer) window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        if (!DATA) return;
        renderB(DATA.questions[currentIndex]);
        renderC();
      }, 80);
    });
  }
  renderCurrent();
}

fetch("results.json")
  .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
  .then(init)
  .catch((err) => {
    document.body.innerHTML =
      '<p class="error-banner">Could not read results.json.</p>' +
      '<p>Start a local server in this folder with <code>python -m http.server 8000</code>, ' +
      'then open <code>http://localhost:8000</code>.</p>' +
      '<p>Technical detail: ' + err.message + '</p>';
  });
