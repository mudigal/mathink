"""Sort a run's failures (normalized match = False) into error categories, and compare runs.

Usage:
  uv run python scripts/error_categories.py UNTRAINED.jsonl BEST.jsonl [--show CATEGORY]

Prints a table of category counts per run and writes results/error_samples.md with up to
10 examples per category from the last run, for reading and sanity-checking.
Categories are heuristics: a failure gets the FIRST category that matches, in this order.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from mathink.metrics import normalize

REF_KEYS = ["ref", "reference", "label", "normalized_label", "target"]
PRED_KEYS = ["pred", "prediction", "clean", "cleaned", "output"]

LOOKALIKES = [
    # letters and digits
    set("1l|I") | {"/"}, set("0oO") | {"\\circ"}, set("zZ2"), set("sS5"), set("gq9"), set("b6"),
    set("cC(") | {"\\subset"}, set("pP"), set("kK"), set("wW") | {"\\omega"}, set("vV") | {"\\nu", "\\vee"},
    set("uU") | {"\\mu", "\\cup"}, set("yY") | {"\\gamma"}, set("nh") | {"\\eta", "\\pi"},
    set("tT+") | {"\\tau", "\\dagger"}, set("xX") | {"\\times", "\\chi"},
    # Greek vs Latin
    {"\\alpha", "a", "\\propto"}, {"\\epsilon", "\\varepsilon", "\\in", "e"}, {"\\beta", "B"},
    {"\\rho", "p"}, {"\\kappa", "k"}, {"\\iota", "i"}, {"\\phi", "\\varphi", "\\Phi", "\\emptyset", "\\O"},
    {"\\theta", "\\vartheta", "0"}, {"\\sigma", "o", "6"}, {"\\delta", "\\partial", "d"},
    # dots and strokes
    {",", ".", "\\cdot", "^{\\prime}", "'"}, {"-", "\\sim", "="}, {"<", "\\langle", "\\leq"}, {">", "\\rangle", "\\geq"},
]
OPERATORS = r"\\(sum|int|prod|lim|oint|bigcup|bigcap)"
TOKEN = re.compile(r"\\[a-zA-Z]+|\S")


def pick(row, keys, what, path):
    for k in keys:
        if k in row:
            return row[k] or ""
    sys.exit(f"No {what} field in {path}. Fields found: {sorted(row)}")


def tokens(s):
    return TOKEN.findall(s)


def lookalike_only(ref, pred):
    a, b = tokens(ref), tokens(pred)
    if len(a) != len(b):
        return False
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    return bool(diffs) and all(any(x in g and y in g for g in LOOKALIKES) for x, y in diffs)


def symbol_misread(ref, pred):
    """Same token sequence except 1-2 swapped symbols. Returns 'in sub/superscript', 'elsewhere' or None."""
    a, b = tokens(ref), tokens(pred)
    if len(a) != len(b):
        return None
    diffs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if not 1 <= len(diffs) <= 2:
        return None
    if any(a[i] in "{}_^" or b[i] in "{}_^" for i in diffs):
        return None                                  # structure differs, not a symbol swap
    # for each token, is it inside a sub/superscript? (a stack of "is this brace group a script?")
    inside, stack, prev = [], [], ""
    for t in a:
        if t == "{":
            stack.append(bool(stack and stack[-1]) or prev in ("_", "^"))
        is_script = bool(stack and stack[-1]) or prev in ("_", "^")
        inside.append(is_script)
        if t == "}" and stack:
            stack.pop()
        prev = t
    return "in sub/superscript" if any(inside[i] for i in diffs) else "elsewhere"


def category(row, path):
    ref = normalize(pick(row, REF_KEYS, "reference", path))
    pred = normalize(pick(row, PRED_KEYS, "prediction", path))
    if not pred:
        return "empty or cut off"
    if row.get("sympy") is True:
        return "same maths, different notation"
    if lookalike_only(ref, pred):
        return "look-alike symbols only"
    where = symbol_misread(ref, pred)
    if where:
        return f"one or two symbols misread, {where}"
    if len(pred) > 1.5 * len(ref) + 5 or len(pred) < 0.5 * len(ref) - 5:
        return "much too long or short"
    if "\\begin" in ref or "\\begin" in pred:
        return "matrices and arrays"
    if re.search(OPERATORS, ref):
        return "large operators"
    if "\\frac" in ref or "\\sqrt" in ref:
        return "fractions and roots"
    if "_" in ref or "^" in ref:
        return "sub- and superscripts"
    return "other"


runs = [a for a in sys.argv[1:] if not a.startswith("--")]
if not runs:
    sys.exit(__doc__)

table, examples = {}, {}
for path in runs:
    rows = [json.loads(line) for line in open(path)]
    fails = [r for r in rows if not r.get("norm_match")]
    cats = [(category(r, path), r) for r in fails]
    table[path] = (len(rows), Counter(c for c, _ in cats))
    examples = {}
    for c, r in cats:
        examples.setdefault(c, []).append(r)

names = [Path(p).parent.parent.name.replace("checkpoints__", "")[:28] for p in runs]
all_cats = sorted({c for _, cnt in table.values() for c in cnt}, key=lambda c: -table[runs[0]][1][c])
print(f"{'Failures by category':34s}" + "".join(f"{n:>30s}" for n in names))
for c in all_cats:
    print(f"{c:34s}" + "".join(f"{table[p][1][c]:>30d}" for p in runs))
print(f"{'TOTAL failures':34s}" + "".join(f"{sum(table[p][1].values()):>27d}/{table[p][0]}" for p in runs))

out = Path("results/error_samples.md")
with out.open("w") as f:
    f.write(f"# Failure examples: {runs[-1]}\n\n")
    for c, rs in sorted(examples.items(), key=lambda kv: -len(kv[1])):
        f.write(f"## {c} ({len(rs)})\n\n| reference | prediction |\n|---|---|\n")
        for r in rs[:10]:
            ref = pick(r, REF_KEYS, "reference", runs[-1]).replace("|", "\\|")
            pred = pick(r, PRED_KEYS, "prediction", runs[-1]).replace("|", "\\|")
            f.write(f"| `{ref}` | `{pred}` |\n")
        f.write("\n")
print(f"\nExamples from the last run written to {out}")

# ---- HTML viewer: handwriting image + rendered reference + rendered prediction ----
import html

images = {}
for m in Path("manifests").glob("*.jsonl"):
    if m.name.startswith("train"):
        continue
    for line in open(m):
        r = json.loads(line)
        if "sample_id" in r and "image" in r:
            images[r["sample_id"]] = r["image"]

N_PER_CAT = 25
ALL_CATS = ["look-alike symbols only", "one or two symbols misread, in sub/superscript",
            "one or two symbols misread, elsewhere", "sub- and superscripts", "fractions and roots",
            "matrices and arrays", "large operators", "same maths, different notation",
            "much too long or short", "empty or cut off", "other"]
run_name = Path(runs[-1]).parent.parent.name + "/" + Path(runs[-1]).parent.name

parts = []
for c, rs in sorted(examples.items(), key=lambda kv: -len(kv[1])):
    parts.append(f'<h2 id="{html.escape(c)}">{html.escape(c)} <small>({len(rs)})</small></h2>')
    for r in rs[:N_PER_CAT]:
        ref = pick(r, REF_KEYS, "reference", runs[-1])
        pred = pick(r, PRED_KEYS, "prediction", runs[-1])
        sid = html.escape(str(r.get("sample_id", "")))
        img = images.get(r.get("sample_id"))
        img_html = f'<img src="../{html.escape(img)}">' if img else "<i>image not found</i>"
        sympy = {True: "✓", False: "✗"}.get(r.get("sympy"), "–")
        options = "".join(f'<option{" selected" if x == c else ""}>{html.escape(x)}</option>' for x in ALL_CATS)
        parts.append(f"""<div class="card" data-id="{sid}" data-auto="{html.escape(c)}">
  <div class="img">{img_html}<div class="sid">{sid} · SymPy {sympy}</div></div>
  <div class="row"><b>Reference</b><span class="math">\\[{html.escape(ref)}\\]</span><code>{html.escape(ref)}</code></div>
  <div class="row"><b>Prediction</b><span class="math">\\[{html.escape(pred)}\\]</span><code>{html.escape(pred)}</code></div>
  <div class="review">
    <span class="verdicts">
      <button data-v="model error">Model error</button>
      <button data-v="ambiguous">Ambiguous</button>
      <button data-v="label error">Label error</button>
    </span>
    <label><input type="checkbox" class="res"> Resolution helps</label>
    <select class="cat">{options}</select>
    <input class="note" placeholder="Note (optional)">
  </div>
</div>""")

nav = " · ".join(f'<a href="#{html.escape(c)}">{html.escape(c)} ({len(rs)})</a>'
                 for c, rs in sorted(examples.items(), key=lambda kv: -len(kv[1])))

STYLE = """
 body{font-family:-apple-system,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;color:#222}
 header{position:sticky;top:0;background:#fff;padding:.5em 0;border-bottom:1px solid #ddd;z-index:5}
 nav{font-size:.85em;margin-top:.3em}
 #tally{font-size:.95em}
 #tally b{margin-right:.8em}
 header button{margin-left:.5em}
 h2{margin-top:2em;border-bottom:2px solid #333}
 .card{border:1px solid #ddd;border-radius:8px;padding:1em;margin:1em 0}
 .card.done{border-left:6px solid #888}
 .card.v-model-error{border-left-color:#d9534f}
 .card.v-ambiguous{border-left-color:#f0ad4e}
 .card.v-label-error{border-left-color:#5b7fd6}
 .img img{max-width:100%;max-height:140px;background:#fff;border:1px solid #eee}
 .sid{font-size:.8em;color:#888}
 .row{display:grid;grid-template-columns:90px 1fr;gap:.3em 1em;align-items:center;margin-top:.6em}
 .row code{grid-column:2;font-size:.8em;color:#666;word-break:break-all}
 .math{font-size:1.15em}
 .review{margin-top:.8em;padding-top:.6em;border-top:1px dashed #ddd;display:flex;flex-wrap:wrap;gap:.6em;align-items:center}
 .verdicts button{padding:.3em .7em;border:1px solid #bbb;background:#f7f7f7;border-radius:4px;cursor:pointer}
 .verdicts button.on[data-v="model error"]{background:#d9534f;color:#fff;border-color:#d9534f}
 .verdicts button.on[data-v="ambiguous"]{background:#f0ad4e;color:#fff;border-color:#f0ad4e}
 .verdicts button.on[data-v="label error"]{background:#5b7fd6;color:#fff;border-color:#5b7fd6}
 .cat{max-width:260px}
 .note{flex:1;min-width:180px;padding:.3em}
"""

SCRIPT = """
const KEY = 'mathink-review:' + RUN;
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) {}
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} tally(); }
function entry(card) {
  const id = card.dataset.id;
  if (!state[id]) state[id] = {verdict: null, resolution_helps: false, category: card.dataset.auto, note: ''};
  return state[id];
}
function paint(card) {
  const e = state[card.dataset.id];
  card.className = 'card';
  if (!e) return;
  card.querySelectorAll('.verdicts button').forEach(b => b.classList.toggle('on', b.dataset.v === e.verdict));
  card.querySelector('.res').checked = !!e.resolution_helps;
  card.querySelector('.cat').value = e.category;
  card.querySelector('.note').value = e.note || '';
  if (e.verdict) card.classList.add('done', 'v-' + e.verdict.replace(' ', '-'));
}
function tally() {
  const vals = Object.values(state).filter(e => e.verdict);
  const n = v => vals.filter(e => e.verdict === v).length;
  const res = vals.filter(e => e.resolution_helps).length;
  const recat = Object.entries(state).filter(([id, e]) => {
    const c = document.querySelector(`.card[data-id="${id}"]`); return c && e.category !== c.dataset.auto; }).length;
  document.getElementById('tally').innerHTML =
    `<b>Reviewed: ${vals.length}</b><b style="color:#d9534f">Model error: ${n('model error')}</b>` +
    `<b style="color:#e0952a">Ambiguous: ${n('ambiguous')}</b><b style="color:#5b7fd6">Label error: ${n('label error')}</b>` +
    `<b>Resolution helps: ${res}</b><b>Re-categorised: ${recat}</b>`;
}
document.querySelectorAll('.card').forEach(card => {
  card.querySelectorAll('.verdicts button').forEach(b => b.onclick = () => {
    const e = entry(card); e.verdict = (e.verdict === b.dataset.v) ? null : b.dataset.v; paint(card); save(); });
  card.querySelector('.res').onchange = ev => { entry(card).resolution_helps = ev.target.checked; paint(card); save(); };
  card.querySelector('.cat').onchange = ev => { entry(card).category = ev.target.value; save(); };
  card.querySelector('.note').oninput = ev => { entry(card).note = ev.target.value; save(); };
  paint(card);
});
document.getElementById('export').onclick = () => {
  const rows = Object.entries(state).filter(([, e]) => e.verdict || e.resolution_helps || e.note)
    .map(([id, e]) => ({sample_id: id, auto_category: document.querySelector(`.card[data-id="${id}"]`)?.dataset.auto, ...e}));
  const blob = new Blob([JSON.stringify({run: RUN, reviews: rows}, null, 2)], {type: 'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'review.json'; a.click();
};
document.getElementById('import').onchange = async ev => {
  const data = JSON.parse(await ev.target.files[0].text());
  for (const r of data.reviews) state[r.sample_id] = {verdict: r.verdict, resolution_helps: r.resolution_helps,
                                                      category: r.category, note: r.note || ''};
  document.querySelectorAll('.card').forEach(paint); save();
};
tally();
"""

page = ("""<!DOCTYPE html><html><head><meta charset="utf-8"><title>mathink failures</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body,{throwOnError:false})"></script>
<style>""" + STYLE + """</style></head><body>
<h1>Failures: """ + html.escape(run_name) + """</h1>
<header><div id="tally"></div>
 <div><button id="export">Export review.json</button>
  <label style="margin-left:.8em;font-size:.85em">Import: <input type="file" id="import" accept=".json"></label></div>
 <nav>""" + nav + """</nav></header>
""" + "".join(parts) + """
<script>const RUN = """ + json.dumps(run_name) + ";" + SCRIPT + """</script>
</body></html>""")
Path("results/error_samples.html").write_text(page)
print("Viewer written to results/error_samples.html  (open it in a browser)")