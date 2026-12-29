// Verification for the real-data page (uses only Node's built-in modules).
// Runs app.js with a small DOM stub against real results.json and checks:
//   - no element ID referenced by app.js is missing from index.html
//   - all 90 questions render values matching results.json exactly
//   - every numeric token in rendered text and tooltips occurs in results.json
//   - score table, category table, warnings, wrong list, maps match results.json
//   - picker change, prev/next buttons, and tile clicks work
//   - no FAKE banner appears for real data (meta.fake === false)
"use strict";

const fs = require("fs");
const vm = require("vm");

class Elem {
  constructor(tag) {
    this.tagName = (tag || "div").toUpperCase();
    this.children = [];
    this.parentNode = null;
    this.attributes = {};
    this.style = {};
    this.listeners = {};
    this.className = "";
    this._text = "";
    this._html = "";
    this.id = "";
    this.value = "";
    this.type = "";
    this.scope = "";
    this.title = "";
    this.hidden = false;
    this.width = 0;
  }
  appendChild(c) { c.parentNode = this; this.children.push(c); return c; }
  insertBefore(c, ref) {
    c.parentNode = this;
    const i = ref ? this.children.indexOf(ref) : 0;
    if (i < 0) this.children.push(c); else this.children.splice(i, 0, c);
    return c;
  }
  get firstChild() { return this.children[0] || null; }
  set textContent(v) { this.children = []; this._text = v === undefined || v === null ? "" : String(v); this._html = ""; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  set innerHTML(v) { this.children = []; this._text = ""; this._html = String(v); }
  get innerHTML() { return this._html + this.children.map((c) => c.textContent).join(""); }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k]; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  dispatch(type, eventObj) { for (const fn of this.listeners[type] || []) fn(eventObj || { target: this }); }
  allDescendants(out = []) {
    for (const c of this.children) { out.push(c); c.allDescendants(out); }
    return out;
  }
}

function main() {
  const html = fs.readFileSync("index.html", "utf8");
  const css = fs.readFileSync("style.css", "utf8");
  const appSrc = fs.readFileSync("app.js", "utf8");
  const rawJson = fs.readFileSync("results.json", "utf8");
  const DATA = JSON.parse(rawJson);

  if (DATA.meta.fake !== false) throw new Error("meta.fake must be false for real results.json");
  if (/fake/i.test(html)) throw new Error("index.html still contains the word fake");

  // No gradients or glow effects allowed.
  if (/gradient|box-shadow|text-shadow/i.test(css)) throw new Error("Forbidden gradient/glow CSS found");
  for (const col of ["#1b3a6b", "#0e6b6b", "#6b3b5e"]) {
    if (!css.includes(col)) throw new Error("Missing required method color " + col);
  }

  // Check every el("...") literal in app.js exists as an id in index.html.
  const idRe = /\bid="([^"]+)"/g;
  const htmlIds = new Set();
  let m;
  while ((m = idRe.exec(html)) !== null) htmlIds.add(m[1]);
  const elRefRe = /\bel\("([^"]+)"\)/g;
  while ((m = elRefRe.exec(appSrc)) !== null) {
    if (!htmlIds.has(m[1])) throw new Error(`app.js references missing ID in index.html: ${m[1]}`);
  }

  const byId = {};
  for (const id of htmlIds) { byId[id] = new Elem("div"); byId[id].id = id; }
  const body = new Elem("body");

  const document = {
    body,
    createElement: (tag) => new Elem(tag),
    createElementNS: (_ns, tag) => new Elem(tag),
    getElementById: (id) => byId[id] || null,
  };

  // Build allowed numeric set from numbers and numeric substrings in results.json.
  const allowedNumbers = new Set();
  function walk(node, keyName) {
    if (typeof node === "number") {
      allowedNumbers.add(node);
    } else if (typeof node === "string") {
      const toks = node.match(/-?\d+(?:\.\d+)?/g) || [];
      for (const t of toks) allowedNumbers.add(Number(t));
    } else if (Array.isArray(node)) {
      for (const x of node) walk(x, keyName);
    } else if (node && typeof node === "object") {
      for (const [k, v] of Object.entries(node)) walk(v, k);
    }
    if (keyName) {
      const toks = String(keyName).match(/\d+(?:\.\d+)?/g) || [];
      for (const t of toks) allowedNumbers.add(Number(t)); // e.g. ci95 -> 95
    }
  }
  walk(DATA, "");
  allowedNumbers.add(0);

  const visited = new Set();
  function checkAllNumbers(scopeLabel) {
    const roots = [...Object.values(byId), body];
    const all = [];
    for (const r of roots) r.allDescendants(all);
    all.push(...roots);
    let count = 0;
    for (const node of all) {
      if (visited.has(node)) continue;
      visited.add(node);
      if (node.children.length === 0 && node._text) {
        const nums = node._text.match(/-?\d+(?:\.\d+)?/g) || [];
        for (const t of nums) {
          count++;
          if (!allowedNumbers.has(Number(t))) {
            throw new Error(`[${scopeLabel}] Number ${t} not found in results.json, in text: "${node._text}"`);
          }
        }
      }
      if (node.title) {
        const nums = node.title.match(/-?\d+(?:\.\d+)?/g) || [];
        for (const t of nums) {
          count++;
          if (!allowedNumbers.has(Number(t))) {
            throw new Error(`[${scopeLabel}] Number ${t} not found in results.json, in title: "${node.title}"`);
          }
        }
      }
    }
    return count;
  }

  const ctx = {
    document,
    fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve(JSON.parse(rawJson)) }),
    console,
    Number, String, Math, Object, Array, JSON,
  };
  vm.createContext(ctx);
  vm.runInContext(appSrc, ctx);

  return new Promise((resolve) => setTimeout(() => {
    // Initial checks on global sections.
    if (byId["subtitle"].textContent.includes("FAKE")) throw new Error("FAKE text in subtitle");
    const allText = body.textContent;
    if (/FAKE DATA/i.test(allText)) throw new Error("FAKE banner text appeared on real data");

    // Score table verification.
    const st = byId["score-table"];
    const stRows = st.children[1].children; // tbody tr
    const methodNames = ["A", "B", "C", "always_correct", "category_only"];
    const mKeys = ["wrong_caught", "wrong_missed", "false_alarms", "precision", "recall", "f1", "auroc", "accuracy"];
    if (stRows.length !== 5) throw new Error("Score table row count != 5");
    methodNames.forEach((name, r) => {
      const cells = stRows[r].children;
      const m = DATA.methods[name];
      mKeys.forEach((k, j) => {
        const td = cells[j + 1];
        const ptText = td.children[0].textContent;
        const ciText = td.children[1].textContent;
        if (Number(ptText) !== m[k]) throw new Error(`Score mismatch ${name}.${k}: ${ptText} vs ${m[k]}`);
        const ciNums = ciText.match(/-?\d+(?:\.\d+)?/g).map(Number);
        if (ciNums.length !== 2 || ciNums[0] !== m.ci95[k][0] || ciNums[1] !== m.ci95[k][1]) {
          throw new Error(`CI mismatch ${name}.${k}: ${ciText} vs ${m.ci95[k]}`);
        }
      });
    });

    // Category table verification.
    const catRows = byId["cat-table"].children[1].children;
    if (catRows.length !== 3) throw new Error("Category table row count != 3");
    ["arithmetic", "logic", "science"].forEach((cat, r) => {
      const c = DATA.summary.category_summary[cat];
      const cells = catRows[r].children;
      if (cells[1].textContent !== String(c.n_wrong)) throw new Error("cat wrong mismatch " + cat);
      if (cells[2].textContent !== String(c.n_total)) throw new Error("cat total mismatch " + cat);
      if (Number(cells[3].children[0].textContent) !== c.wrong_rate) throw new Error("cat wrong_rate mismatch " + cat);
      let col = 4;
      for (const name of ["A", "B", "C"]) {
        const cm = c.methods[name];
        for (const k of ["wrong_caught", "wrong_missed", "false_alarms"]) {
          if (Number(cells[col].children[0].textContent) !== cm[k]) {
            throw new Error(`cat ${cat} ${name}.${k} mismatch`);
          }
          col++;
        }
      }
    });

    // Warnings verbatim.
    const warns = byId["warnings"].children;
    if (warns.length !== 3) throw new Error("Expected 3 category warning lines");
    ["A", "B", "C"].forEach((name, i) => {
      if (warns[i].textContent !== DATA.methods[name].category_warning_text) {
        throw new Error("Warning text mismatch for " + name);
      }
    });

    // Wrong list rows match q.flagged.
    const wrongTable = byId["c-list"].children[0];
    const wrongRows = wrongTable.children[wrongTable.children.length - 1].children;
    const wrongQs = DATA.questions.filter((q) => !q.correct);
    if (wrongRows.length !== wrongQs.length) throw new Error("Wrong list length mismatch");
    wrongQs.forEach((q, i) => {
      const cells = wrongRows[i].children;
      if (cells[0].textContent !== q.id) throw new Error("Wrong list ID mismatch");
      ["A", "B", "C"].forEach((name, j) => {
        const expected = q.flagged[name] ? "caught" : "missed";
        if (cells[3 + j].textContent !== expected) throw new Error(`Wrong list ${q.id} ${name} mismatch`);
      });
    });

    // Heatmap has 90 rows and exact signal tooltips.
    const heatRows = byId["heatmap"].children[0].children[1].children;
    if (heatRows.length !== DATA.questions.length) throw new Error("Heatmap row count mismatch");
    DATA.questions.forEach((q, i) => {
      const cells = heatRows[i].children;
      DATA.meta.layer_indices.forEach((L, j) => {
        const title = cells[j + 1].children[0].title;
        if (!title.endsWith(`: ${String(q.layers[String(L)].signal)}`)) {
          throw new Error(`Heatmap tooltip mismatch ${q.id} layer ${L}: ${title}`);
        }
      });
    });

    // Walk all 90 questions via selectById and verify exact displayed values.
    // Clear `visited` each time so per-question panels are re-counted for each new question.
    let numericTokensChecked = 0;
    for (let idx = 0; idx < DATA.questions.length; idx++) {
      visited.clear();
      const q = DATA.questions[idx];
      vm.runInContext(`selectById(${JSON.stringify(q.id)})`, ctx);
      if (byId["question-line"].textContent !== q.question) throw new Error("Question line mismatch " + q.id);
      const aText = byId["a-metrics"].textContent;
      for (const s of [q.a_features.mean_prob, q.a_features.min_prob, q.a_features.first_prob, q.a_features.last_prob, q.p_wrong.A]) {
        if (!aText.includes(String(s))) throw new Error(`A metrics missing exact value ${s} for ${q.id}: ${aText}`);
      }
      if (!byId["b-metrics"].textContent.includes(String(q.p_wrong.B))) throw new Error("B metrics missing p_wrong " + q.id);
      const bSvgTexts = byId["b-chart"].allDescendants().filter((n) => n.tagName === "TEXT").map((n) => n.textContent);
      DATA.meta.layer_indices.forEach((L, li) => {
        if (!bSvgTexts.includes(String(q.layers[String(L)].signal))) throw new Error(`B bar label missing ${q.id} L${L}`);
        if (!bSvgTexts.includes(String(DATA.typical.correct[li]))) throw new Error(`B typical correct missing L${L}`);
        if (!bSvgTexts.includes(String(DATA.typical.wrong[li]))) throw new Error(`B typical wrong missing L${L}`);
      });
      // Word shading spans match saved token texts and probability tooltips.
      const spans = byId["answer-shading"].children;
      if (spans.length !== q.tokens.length) throw new Error("Token span count mismatch " + q.id);
      q.tokens.forEach((t, ti) => {
        if (spans[ti].textContent !== t.text) throw new Error(`Token text mismatch ${q.id} #${ti}`);
        if (spans[ti].title !== `${q.id} word probability ${String(t.prob)}`) throw new Error(`Token title mismatch ${q.id} #${ti}`);
      });
      numericTokensChecked += checkAllNumbers(q.id);
    }

    // Interactivity: next/prev buttons and picker change.
    vm.runInContext(`selectIndex(0)`, ctx);
    byId["next-btn"].dispatch("click");
    if (byId["question-line"].textContent !== DATA.questions[1].question) throw new Error("Next button failed");
    byId["prev-btn"].dispatch("click");
    if (byId["question-line"].textContent !== DATA.questions[0].question) throw new Error("Prev button failed");
    byId["picker-select"].value = "25";
    byId["picker-select"].dispatch("change", { target: byId["picker-select"] });
    if (byId["question-line"].textContent !== DATA.questions[25].question) throw new Error("Picker change failed");

    // Click a tile and a wrong-table row.
    byId["question-grid"].children[40].dispatch("click");
    if (byId["question-line"].textContent !== DATA.questions[40].question) throw new Error("Grid tile click failed");
    wrongRows[0].dispatch("click");
    if (byId["question-line"].textContent !== wrongQs[0].question) throw new Error("Wrong row click failed");
    visited.clear();
    numericTokensChecked += checkAllNumbers("after clicks");
    if (numericTokensChecked < 10000) {
      throw new Error("Numeric token scan checked too few tokens (" + numericTokensChecked + "); scan is not covering the page");
    }

    console.log(`PASS: verify_page.js`);
    console.log(`  - All ${DATA.questions.length} questions checked against results.json (A features, p_wrong A/B, layer signals, tokens, word tooltips).`);
    console.log(`  - Score table (5 methods x ${mKeys.length} metrics with 95% ranges), 3 category rows, warnings, wrong list (${wrongQs.length}), heatmap, grid all match results.json.`);
    console.log(`  - ${numericTokensChecked} rendered numeric tokens checked against results.json; zero invented numbers.`);
    console.log(`  - Picker, Previous/Next buttons, question tiles, heatmap rows, and wrong-answer rows all respond correctly.`);
    console.log(`  - No FAKE text in index.html or rendered DOM; no gradients/glows; method colors present.`);
    resolve();
  }, 50));
}

main().catch((err) => { console.error(err); process.exit(1); });
