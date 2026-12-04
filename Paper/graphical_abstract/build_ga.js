// Editable graphical abstract (Elsevier proportions ~13.3 x 5 in, native PowerPoint chart). Author: Mustafa Muwafak Alobaedy
const pptxgen = require("pptxgenjs");
const V = process.argv[2] || "01";
const DARK = "1A1A1A";
const FAM = { Filter: "0072B2", Embedded: "009E73", Wrapper: "E69F00", Metaheuristic: "CC79A7", Baseline: "7F7F7F" };
const LIGHT = { Filter: "DCEAF7", Embedded: "DFF3EC", Wrapper: "FDEFD9", Metaheuristic: "F6E1EC", Baseline: "F2F2F2" };
const F = { fontFace: "Arial", color: DARK, valign: "middle", margin: 4 };
const p = new pptxgen(); p.defineLayout({ name: "GA", width: 13.3, height: 5.0 }); p.layout = "GA";
p.author = "Mustafa Muwafak Alobaedy"; p.company = "Multimedia University"; p.title = `Graphical abstract V${V}`;
const s = p.addSlide();
s.addText("Which feature selection method should be used? 22 methods × 34 datasets × 5 classifiers",
  Object.assign({}, F, { x: 0.15, y: 0.08, w: 13.0, h: 0.5, fontSize: 18, bold: true, align: "center" }));
// left: design
const box = (x, y, w, h, t, fill, line, o = {}) => s.addText(t, Object.assign({}, F, { x, y, w, h, fontSize: 12, align: "center",
  shape: "roundRect", rectRadius: 0.06, fill: { color: fill }, line: { color: line, width: 1 } }, o));
box(0.15, 0.75, 3.3, 0.8, [{ text: "34 tabular datasets", options: { bold: true, breakLine: true } }, { text: "11 to 11,340 features; 4 synthetic" }], "EEF1F6", "4A5A78");
box(0.15, 1.7, 3.3, 1.55, [{ text: "22 feature selection methods", options: { bold: true, breakLine: true } },
  { text: "Filter · Embedded · Wrapper", options: { breakLine: true } }, { text: "Metaheuristic (GA, PSO, GWO,", options: { breakLine: true } },
  { text: "WOA, ACO, ACO-GA) · Baselines" }], "EEF1F6", "4A5A78");
box(0.15, 3.4, 3.3, 1.45, [{ text: "Leakage-free protocol", options: { bold: true, breakLine: true } },
  { text: "Selection inside 2×5 CV folds", options: { breakLine: true } }, { text: "kNN, LR, SVM, RF, LightGBM", options: { breakLine: true } },
  { text: "Accuracy · cost · stability" }], "EEF1F6", "4A5A78");
s.addShape("rightArrow", { x: 3.55, y: 2.55, w: 0.4, h: 0.4, fill: { color: "4A5A78" }, line: { color: "4A5A78" } });
// middle: native chart, one series per family (stacked so bars align)
const rows = [["SHAP", "Embedded", 6.06], ["LGBM-Gain", "Embedded", 6.62], ["RF-Imp", "Embedded", 7.01], ["ElasticNet", "Embedded", 7.66],
  ["Boruta", "Wrapper", 8.68], ["mRMR", "Filter", 10.18], ["ReliefF", "Filter", 10.24], ["All features", "Baseline", 11.24],
  ["ACO-GA", "Metaheuristic", 12.28], ["GA", "Metaheuristic", 13.84], ["WOA", "Metaheuristic", 14.91], ["Random", "Baseline", 16.68]].reverse();
const fams = ["Embedded", "Wrapper", "Filter", "Metaheuristic", "Baseline"];
const data = fams.map(f => ({ name: f, labels: rows.map(r => r[0]), values: rows.map(r => r[1] === f ? r[2] : 0) }));
s.addChart(p.charts.BAR, data, { x: 4.0, y: 0.65, w: 5.0, h: 4.3, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 45,
  chartColors: fams.map(f => FAM[f]), showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "Arial", legendColor: DARK,
  catAxisLabelFontSize: 11, catAxisLabelFontFace: "Arial", catAxisLabelColor: DARK, valAxisLabelFontSize: 10, valAxisLabelColor: DARK,
  valAxisMinVal: 0, valAxisMaxVal: 18, valAxisMajorUnit: 3, showValue: true, dataLabelFormatCode: "0.0;;;", dataLabelFontSize: 9,
  dataLabelColor: DARK, dataLabelPosition: "inEnd", showTitle: true, title: "Mean rank of balanced accuracy (lower is better)",
  titleFontSize: 12, titleFontFace: "Arial", titleColor: DARK, valGridLine: { color: "D9D9D9", size: 0.5 } });
s.addShape("rightArrow", { x: 9.05, y: 2.55, w: 0.4, h: 0.4, fill: { color: "4A5A78" }, line: { color: "4A5A78" } });
// right: findings
const fx = 9.55, fw = 3.6;
const finding = (y, h, t, f) => box(fx, y, fw, h, t, LIGHT[f], FAM[f], { align: "left", fontSize: 11 });
finding(0.75, 1.0, [{ text: "Tree-based embedded rankers win: ", options: { bold: true } }, { text: "SHAP, LGBM-Gain, RF-Imp; only SHAP beats all features (p = 0.021)" }], "Embedded");
finding(1.85, 0.95, [{ text: "Gain depends on the data: ", options: { bold: true } }, { text: "≈0 for p < 50, +0.03 BA for p > n, up to +0.19" }], "Baseline");
finding(2.9, 0.9, [{ text: "Filters: ", options: { bold: true } }, { text: "fastest and most stable, but less accurate" }], "Filter");
finding(3.9, 0.95, [{ text: "Metaheuristics (equal budget): ", options: { bold: true } }, { text: "slower, unstable, rank below all features" }], "Metaheuristic");
s.addText(`Graphical abstract V${V} · M. M. Alobaedy`, Object.assign({}, F, { x: 9.55, y: 4.86, w: 3.6, h: 0.14, fontSize: 8, align: "right", color: "555555", margin: 0 }));
p.writeFile({ fileName: `Graphical Abstract V${V}.pptx` });
