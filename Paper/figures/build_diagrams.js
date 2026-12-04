// Editable diagrams (PowerPoint, 9-pt Arial, colour-blind-safe family colours). Author: Mustafa Muwafak Alobaedy
const pptxgen = require("pptxgenjs");
const DARK = "1A1A1A", LINE = "404040";
const FAM = { Filter: ["DCEAF7", "0072B2"], Embedded: ["DFF3EC", "009E73"], Wrapper: ["FDEFD9", "E69F00"],
              Metaheuristic: ["F6E1EC", "CC79A7"], Baseline: ["F2F2F2", "7F7F7F"] };
const NEUTRAL = ["EEF1F6", "4A5A78"], STAT = ["FBE6DA", "D55E00"];
const F = { fontFace: "Arial", fontSize: 9, color: DARK, valign: "middle", align: "center", margin: 3 };

function box(s, x, y, w, h, text, col, opt = {}) {
  s.addText(text, Object.assign({}, F, { x, y, w, h, shape: "roundRect", rectRadius: 0.05,
    fill: { color: col[0] }, line: { color: col[1], width: 0.9 } }, opt));
}
function harrow(s, x1, x2, y) {          // horizontal arrow from x1 to x2
  s.addShape("line", { x: Math.min(x1, x2), y, w: Math.abs(x2 - x1), h: 0, flipH: x2 < x1,
    line: { color: LINE, width: 1, endArrowType: "triangle" } });
}
function varrow(s, x, y1, y2) {
  s.addShape("line", { x, y: Math.min(y1, y2), w: 0, h: Math.abs(y2 - y1), flipV: y2 < y1,
    line: { color: LINE, width: 1, endArrowType: "triangle" } });
}
const T = (t, o = {}) => ({ text: t, options: Object.assign({ breakLine: true }, o) });
const B = (t) => T(t, { bold: true });

async function design() {
  const p = new pptxgen(); p.defineLayout({ name: "FIG", width: 7.3, height: 3.45 }); p.layout = "FIG";
  p.author = "Mustafa Muwafak Alobaedy"; p.company = "Multimedia University"; p.title = "Benchmark design";
  const s = p.addSlide();
  const y1 = 0.05, h1 = 2.05, y2 = 2.35, h2 = 1.05;
  // row 1
  box(s, 0.05, y1, 1.25, h1, [B("Data"), T("34 datasets"), T("10 low-dim (p<50)"), T("10 medium-dim"),
    T("10 high-dim"), T("(p>1000)"), { text: "4 synthetic with known relevant features" }], NEUTRAL);
  box(s, 1.5, y1, 1.25, h1, [B("Outer split"), T("2 × 5 stratified CV"), T("(10 folds)"), T(" "),
    { text: "Scaler fitted on the training fold only" }], NEUTRAL);
  // feature selection container
  const fx = 2.95, fw = 2.6;
  s.addShape("roundRect", { x: fx, y: y1, w: fw, h: h1, rectRadius: 0.05, fill: { color: "FFFFFF" }, line: { color: "4A5A78", width: 0.9 } });
  s.addText("Feature selection (22 methods)", Object.assign({}, F, { x: fx, y: y1 + 0.03, w: fw, h: 0.24, bold: true, margin: 1 }));
  const fams = [["Filter", "Filter: ANOVA-F, Chi2, MI, ReliefF, mRMR", 0.34],
                ["Embedded", "Embedded: L1-LR, ElasticNet, RF-Imp, LGBM-Gain, Perm-Imp, SHAP", 0.34],
                ["Wrapper", "Wrapper: RFE-SVM, SFS, Boruta", 0.24],
                ["Metaheuristic", "Metaheuristic: GA, PSO, GWO, WOA, ACO, ACO-GA", 0.34],
                ["Baseline", "Baselines: All features, Random ranking", 0.24]];
  let yy = y1 + 0.3;
  for (const [f, txt, h] of fams) { box(s, fx + 0.08, yy, fw - 0.16, h, txt, FAM[f], { margin: 2 }); yy += h + 0.05; }
  box(s, 5.75, y1, 1.5, h1, [B("Subset size"), T("Rankers: top-k features;"), T("k* chosen by inner"), T("3-fold CV"), T(" "),
    T("Selectors: subset"), { text: "chosen by the method" }], NEUTRAL);
  harrow(s, 1.3, 1.5, y1 + h1 / 2); harrow(s, 2.75, 2.95, y1 + h1 / 2); harrow(s, 5.55, 5.75, y1 + h1 / 2);
  // row 2 (right to left)
  const w2 = 1.62, xs = [5.63, 3.79, 1.94, 0.05];
  box(s, xs[0], y2, w2, h2, [B("5 classifiers"), { text: "kNN, LR, SVM-RBF, RF, LightGBM (default settings)" }], NEUTRAL);
  box(s, xs[1], y2, w2, h2, [B("Test-fold evaluation"), { text: "Predictions on the untouched outer test fold" }], NEUTRAL);
  box(s, xs[2], y2, w2, h2, [B("Measures"), { text: "BA (primary), macro-F1, MCC, stability, time, subset size, recovery F1" }], STAT);
  box(s, xs[3], y2, w2, h2, [B("Statistics"), { text: "Friedman, Nemenyi CD, Wilcoxon-Holm, Kendall τ, Spearman ρ" }], STAT);
  varrow(s, 6.5, y1 + h1, y2);
  harrow(s, xs[0], xs[1] + w2, y2 + h2 / 2); harrow(s, xs[1], xs[2] + w2, y2 + h2 / 2); harrow(s, xs[2], xs[3] + w2, y2 + h2 / 2);
  await p.writeFile({ fileName: "fig_design.pptx" });
}
design();
