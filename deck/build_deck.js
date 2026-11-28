// Revised "Flight Delay Prediction" deck. Every number comes from deck_data.json
// (written by src/deck_data.py from the pipeline outputs). Build:  npm install && node build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const TEXT = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_text.json"), "utf8"));
const A = (f) => path.join(__dirname, "assets", f);
const FIGS = path.join(__dirname, "..", "reports", "figures");

// Palette taken from the original Canva deck: cream page, tan brush, charcoal text, warm grey.
const THEME = {
  name: "Flight Delay Cream", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "3A3A3A", lt1: "FFFFFF", dk2: "5B5752", lt2: "FEF9EA", accent1: "A56B2A", accent2: "5B5752",
            accent3: "E8CFA9", accent4: "C0504D", accent5: "8E8B84", accent6: "F9D89C", hlink: "A56B2A", folHlink: "5B5752" },
};
const HEX = { char: "3A3A3A", grey: "6F6B65", tan: "E8CFA9", brown: "A56B2A", head: "F9D89C", body: "FEF0DC",
              cream: "FEF9EA", red: "C0504D", line: "E3D5BC" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "Flight Delay Prediction — Revised Edition";
pres.author = "Yashasvi Pandey";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: HEX.cream },
  objects: [
    { image: { path: A("brush_tan.png"), x: 9.2, y: -0.25, w: 4.6, h: 1.2 } },
    { image: { path: A("brush_tan.png"), x: -0.6, y: 6.6, w: 4.4, h: 1.15 } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.cream },
  objects: [
    { image: { path: A("brush_grey.png"), x: -0.5, y: -0.3, w: 3.6, h: 0.95, transparency: 25 } },
    { image: { path: A("brush_tan.png"), x: 10.6, y: 6.95, w: 3.0, h: 0.78, transparency: 10 } },
  ],
  slideNumber: { x: 12.45, y: 7.0, w: 0.6, h: 0.3, fontFace: "Calibri", fontSize: 10, color: HEX.grey, align: "right" },
  placeholders: [],
});

// ---------- helpers
const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;
const num = (v) => Math.round(v).toLocaleString("en-US");
function title(slide, text, opts = {}) {
  slide.addText(text, { x: 0.6, y: 0.45, w: 12.1, h: 0.85, fontFace: "Cambria", fontSize: 34, bold: true,
                        color: HEX.char, margin: 0, isTextBox: true, objectName: "Title", ...opts });
}
function body(slide, runs, box) {
  slide.addText(runs, { fontFace: "Calibri", fontSize: 14, color: HEX.char, valign: "top", margin: 0,
                        paraSpaceAfter: 6, isTextBox: true, ...box });
}
function bullets(items, size = 14) {
  // One run per bullet: pptxgenjs starts a new paragraph at every run that carries paragraph options.
  return items.map((t, i) => ({ text: Array.isArray(t) ? t.map((p) => p.text).join("") : t,
    options: { bullet: true, fontSize: size, color: HEX.char, breakLine: i < items.length - 1 } }));
}
function sub(slide, text, x, y, w) {
  slide.addText(text, { x, y, w, h: 0.4, fontFace: "Cambria", fontSize: 18, bold: true, color: HEX.char, margin: 0,
                        isTextBox: true });
}
function card(slide, x, y, w, h) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: "FFFFFF" },
    line: { color: HEX.line, width: 0.75 }, objectName: "card" });
}
function source(slide, text) {
  slide.addText(text, { x: 0.6, y: 7.0, w: 10.5, h: 0.3, fontSize: 10, color: HEX.grey, margin: 0, isTextBox: true });
}
const chartBase = (extra = {}) => ({
  catAxisLabelColor: HEX.grey, valAxisLabelColor: HEX.grey, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 10, valAxisLabelFontSize: 10, valGridLine: { color: "E6DCC8", size: 0.5 },
  catGridLine: { style: "none" }, showLegend: false, dataLabelColor: HEX.char, dataLabelFontSize: 10,
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mj-lt", titleColor: HEX.char, titleFontSize: 13, showTitle: true,
  catAxisLineShow: false, valAxisLineShow: false, ...extra,
});
function table(slide, rows, opt) {
  const head = rows[0].map((t) => ({ text: t, options: { bold: true, fill: { color: HEX.head }, color: HEX.char,
    fontFace: "Cambria", fontSize: opt.headSize || 13 } }));
  const bodyRows = rows.slice(1).map((r) => r.map((t, j) => ({ text: String(t), options: {
    fill: { color: HEX.body }, color: HEX.char, fontSize: opt.fontSize || 12, bold: !!(opt.boldFirst && j === 0) } })));
  const box = { ...opt.box };
  if (opt.fillH) box.rowH = [opt.headH || 0.45, ...Array(rows.length - 1).fill((opt.fillH - (opt.headH || 0.45)) / (rows.length - 1))];
  slide.addTable([head, ...bodyRows], { border: { type: "solid", pt: 1.5, color: "FFFFFF" }, valign: "middle",
    margin: [4, 8, 4, 8], fontFace: "Calibri", ...box });
}

const k = D.kpis, eda = D.eda, cls = D.classification, x = cls.xgboost;

// ================= 1. Title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
s.addText("Flight Delay", { x: 0.5, y: 1.55, w: 12.33, h: 1.5, fontFace: "Cambria", fontSize: 80, bold: true,
                            color: HEX.char, align: "center", margin: 0, isTextBox: true });
s.addImage({ path: A("brush_tan_flat.png"), x: 3.6, y: 3.05, w: 6.1, h: 1.15 });
s.addText("Prediction", { x: 3.6, y: 3.05, w: 6.1, h: 1.15, fontFace: "Cambria", fontSize: 54, bold: true,
                          color: HEX.char, align: "center", valign: "middle", margin: 0, isTextBox: true });
s.addText("Risk & Operational Intelligence  ·  revised edition", { x: 0.5, y: 4.35, w: 12.33, h: 0.5, fontSize: 20,
  color: HEX.char, align: "center", margin: 0, isTextBox: true });
s.addText("By Yashasvi Pandey - 22322035", { x: 0.5, y: 4.95, w: 12.33, h: 0.45, fontSize: 18, color: HEX.char,
  align: "center", margin: 0, isTextBox: true });
s.addText(`${(k.flights_total / 1e6).toFixed(2)} M U.S. domestic flights  ·  Jan 2022 – Dec 2023  ·  BTS On-Time Performance + NOAA hourly weather`,
  { x: 0.5, y: 5.55, w: 12.33, h: 0.4, fontSize: 13, color: HEX.grey, align: "center", margin: 0, isTextBox: true });

// ================= 2. Objectives | Methodology
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Project Objectives", { x: 0.6, y: 0.75, w: 4.9, h: 0.8, fontFace: "Cambria", fontSize: 32, bold: true, color: HEX.char, margin: 0, isTextBox: true });
s.addText("Methodology Overview", { x: 6.0, y: 0.75, w: 6.8, h: 0.8, fontFace: "Cambria", fontSize: 32, bold: true, color: HEX.char, margin: 0, isTextBox: true });
body(s, bullets(TEXT.objectives, 16), { x: 0.6, y: 1.85, w: 4.7, h: 4.9, paraSpaceAfter: 18 });
s.addShape(pres.shapes.LINE, { x: 5.6, y: 1.9, w: 0, h: 4.8, line: { color: "BDB7AC", width: 1.25 } });
const meth = [];
TEXT.methodology.forEach((blk, bi) => {
  meth.push({ text: blk.head, options: { bold: true, fontSize: 15, color: HEX.char, breakLine: true, paraSpaceBefore: bi ? 8 : 0 } });
  blk.items.forEach((t, i) => meth.push({ text: t, options: { bullet: true, fontSize: 13, color: HEX.char,
    breakLine: !(bi === TEXT.methodology.length - 1 && i === blk.items.length - 1) } }));
});
body(s, meth, { x: 6.0, y: 1.85, w: 6.8, h: 5.0, paraSpaceAfter: 3 });

// ================= 3. What changed
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
title(s, "What Changed From the First Version");
table(s, [["", "First version", "Revised version", "Why it matters"], ...TEXT.changes],
      { box: { x: 0.6, y: 1.5, w: 12.1, colW: [1.6, 3.3, 3.4, 3.8] }, fontSize: 13, headSize: 14, boldFirst: true, fillH: 5.3 });

// ================= 4. EDA — when
pres.addSection({ title: "Exploratory analysis" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Exploratory analysis" });
title(s, "Exploratory Data Analysis: When Delays Happen");
card(s, 0.6, 1.45, 7.4, 2.7);
s.addChart(pres.charts.LINE, [{ name: "Delay rate", labels: D.monthly.labels.map((m) => m.slice(2).replace("-", "/")), values: D.monthly.rate }],
  { x: 0.7, y: 1.5, w: 7.2, h: 2.6, ...chartBase({ title: "Share of flights arriving 15+ min late, by month",
    chartColors: [HEX.brown], lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 5, valAxisLabelFormatCode: "0%",
    valAxisMinVal: 0, catAxisLabelFontSize: 9 }) });
card(s, 0.6, 4.3, 7.4, 2.55);
s.addChart(pres.charts.BAR, [{ name: "Delay rate", labels: D.hour.labels.map(String), values: D.hour.rate }],
  { x: 0.7, y: 4.35, w: 7.2, h: 2.45, barDir: "col", barGapWidthPct: 35, ...chartBase({
    title: "Delay rate by scheduled departure hour (local)", chartColors: [HEX.brown], valAxisLabelFormatCode: "0%", valAxisMinVal: 0 }) });
sub(s, "What the data shows", 8.35, 1.5, 4.4);
body(s, bullets(TEXT.eda_when, 13.5), { x: 8.35, y: 2.0, w: 4.4, h: 4.85, paraSpaceAfter: 9 });
source(s, "Source: BTS On-Time Performance, all completed flights 2022–2023 (n = " + num(k.flights_completed) + ").");

// ================= 5. EDA — who / why
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Exploratory analysis" });
title(s, "Exploratory Data Analysis: Carriers and Causes");
card(s, 0.6, 1.45, 5.6, 5.4);
const car = D.carrier;
s.addChart(pres.charts.BAR, [{ name: "Delay rate", labels: car.labels.slice().reverse(), values: car.rate.slice().reverse() }],
  { x: 0.7, y: 1.5, w: 5.4, h: 5.3, barDir: "bar", barGapWidthPct: 35, ...chartBase({ title: "Delay rate by airline (2022–2023)",
    chartColors: [HEX.brown], valAxisLabelFormatCode: "0%", valAxisMinVal: 0, showValue: true, dataLabelFormatCode: "0%",
    dataLabelPosition: "outEnd", catAxisLabelFontSize: 10 }) });
card(s, 6.4, 1.45, 6.3, 2.55);
const cs = Object.entries(eda.cause_minutes_share).sort((a, b) => a[1] - b[1]);
s.addChart(pres.charts.BAR, [{ name: "Share", labels: cs.map((c) => c[0]), values: cs.map((c) => c[1]) }],
  { x: 6.5, y: 1.5, w: 6.1, h: 2.45, barDir: "bar", barGapWidthPct: 35, ...chartBase({
    title: "Share of delay minutes by BTS cause", chartColors: [HEX.brown], valAxisLabelFormatCode: "0%", valAxisMinVal: 0,
    showValue: true, dataLabelFormatCode: "0.0%", dataLabelPosition: "outEnd" }) });
body(s, bullets(TEXT.eda_who, 13.5), { x: 6.45, y: 4.2, w: 6.25, h: 2.7, paraSpaceAfter: 8 });

// ================= 6. Weather & regimes
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Exploratory analysis" });
title(s, "Weather and Operating Regimes");
card(s, 0.6, 1.45, 6.2, 4.0);
const W = D.weather;
s.addChart(pres.charts.BAR, [{ name: "Delay rate", labels: W.labels.slice().reverse(), values: W.rate.slice().reverse() }],
  { x: 0.7, y: 1.5, w: 6.0, h: 3.9, barDir: "bar", barGapWidthPct: 35, ...chartBase({
    title: "Delay rate when the origin reports… (2 h before departure)", chartColors: [HEX.brown], valAxisLabelFormatCode: "0%",
    valAxisMinVal: 0, showValue: true, dataLabelFormatCode: "0%", dataLabelPosition: "outEnd" }) });
body(s, bullets(TEXT.weather_notes, 12.5), { x: 0.6, y: 5.6, w: 6.2, h: 1.3, paraSpaceAfter: 4 });
sub(s, "DBSCAN operating regimes", 7.1, 1.5, 5.6);
table(s, [["Regime", "Share", "Delay rate", "Mean delay"], ...TEXT.regimes_rows],
      { box: { x: 7.1, y: 2.0, w: 5.6, colW: [2.75, 0.9, 1.0, 0.95] }, fontSize: 11.5, headSize: 12 });
body(s, bullets(TEXT.regimes_notes, 12.5), { x: 7.1, y: 5.05, w: 5.6, h: 1.85, paraSpaceAfter: 5 });

// ================= 7. Root cause table (SHAP)
pres.addSection({ title: "Models and drivers" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Models and drivers" });
s.addText("Root Cause\nAnalysis", { x: 0.6, y: 2.4, w: 3.3, h: 2.2, fontFace: "Cambria", fontSize: 38, bold: true,
  color: HEX.char, margin: 0, isTextBox: true });
s.addText("Top-10 features of the delay-risk model by mean |SHAP|, 20,000 test flights", { x: 0.6, y: 4.65, w: 3.2, h: 0.9,
  fontSize: 12, color: HEX.grey, margin: 0, isTextBox: true });
table(s, [["Feature", "Share", "SHAP insight"], ...TEXT.shap_rows],
      { box: { x: 4.1, y: 0.5, w: 8.75, colW: [2.55, 0.8, 5.4] }, fontSize: 12.5, headSize: 13, boldFirst: true, fillH: 6.3 });

// ================= 8. SHAP visual + performance
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Models and drivers" });
title(s, "Explainability and Model Performance", { w: 12.1 });
card(s, 0.6, 1.45, 6.3, 4.15);
s.addImage({ path: path.join(FIGS, "shap_beeswarm.png"), x: 0.7, y: 1.52, w: 6.1, h: 4.0,
  altText: "SHAP beeswarm: feature value versus push on delay risk for the top 12 features" });
body(s, bullets(TEXT.shap_interp, 12.5), { x: 0.6, y: 5.75, w: 6.3, h: 1.15, paraSpaceAfter: 4 });
const perf = [
  ["01", "Classification (XGBoost)", TEXT.perf_clf],
  ["02", "Regression (delay length)", TEXT.perf_reg],
  ["03", "Operational Actionability Score", TEXT.perf_oas],
];
perf.forEach(([n, h, lines], i) => {
  const y = 1.5 + i * 1.82;
  s.addText(n, { x: 7.2, y, w: 0.9, h: 0.75, fontFace: "Cambria", fontSize: 40, bold: true, color: "C9C3B8", margin: 0, isTextBox: true });
  s.addText(h, { x: 8.1, y: y + 0.02, w: 4.7, h: 0.45, fontFace: "Cambria", fontSize: 17, bold: true, color: HEX.char, margin: 0, isTextBox: true });
  body(s, bullets(lines, 12.5), { x: 8.1, y: y + 0.5, w: 4.7, h: 1.25, paraSpaceAfter: 2 });
});

// ================= 9. OAS
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Models and drivers" });
title(s, "Operational Actionability Score (OAS)");
card(s, 0.6, 1.45, 7.2, 5.45);
const oc = D.oas_carrier.slice().sort((a, b) => a.controllable_min_per_100_flights - b.controllable_min_per_100_flights);
s.addChart(pres.charts.BAR, [
  { name: "Potentially controllable", labels: oc.map((r) => r.name), values: oc.map((r) => r.controllable_min_per_100_flights) },
  { name: "External / unattributable", labels: oc.map((r) => r.name), values: oc.map((r) => r.external_min_per_100_flights) }],
  { x: 0.7, y: 1.5, w: 7.0, h: 5.35, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 35, ...chartBase({
    title: "Delay minutes per 100 scheduled flights", chartColors: [HEX.brown, "C9C3B8"], showLegend: true,
    legendPos: "b", legendFontSize: 10, legendColor: HEX.char, legendFontFace: "+mn-lt", valAxisLabelFormatCode: "#,##0" }) });
sub(s, "Definition", 8.1, 1.5, 4.7);
body(s, bullets(TEXT.oas_def, 12.5), { x: 8.1, y: 1.95, w: 4.7, h: 2.2, paraSpaceAfter: 4 });
sub(s, "Findings", 8.1, 4.2, 4.7);
body(s, bullets(TEXT.oas_findings, 12.5), { x: 8.1, y: 4.65, w: 4.7, h: 2.3, paraSpaceAfter: 4 });

// ================= 10. Recommendations
pres.addSection({ title: "Actions" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Actions" });
title(s, "Recommendations");
table(s, [["Focus area", "Recommendation", "Evidence"], ...TEXT.recommendations],
      { box: { x: 0.6, y: 1.5, w: 12.1, colW: [2.1, 5.8, 4.2] }, fontSize: 13, headSize: 14, boldFirst: true, fillH: 5.3 });

// ================= 11. Appendix — models
pres.addSection({ title: "Appendix" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Appendix" });
title(s, "Appendix: Model Benchmarks");
table(s, [["Classifier (test Oct–Dec 2023)", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"], ...TEXT.clf_rows],
      { box: { x: 0.6, y: 1.45, w: 7.4, colW: [2.9, 0.9, 0.9, 0.9, 0.9, 0.9] }, fontSize: 11.5, headSize: 12, boldFirst: true });
table(s, [["Delay length (test, actually delayed)", "MAE", "RMSE", "R²"], ...TEXT.reg_rows],
      { box: { x: 0.6, y: 4.55, w: 7.4, colW: [3.8, 1.2, 1.2, 1.2] }, fontSize: 11.5, headSize: 12, boldFirst: true });
sub(s, "Confusion matrix (XGBoost, test)", 8.4, 1.45, 4.4);
const cm = x.test_confusion;
table(s, [["", "Pred. on time", "Pred. delayed"],
          ["On time", num(cm.tn), num(cm.fp)], ["Delayed", num(cm.fn), num(cm.tp)]],
      { box: { x: 8.4, y: 1.95, w: 4.3, colW: [1.3, 1.5, 1.5] }, fontSize: 12, headSize: 12, boldFirst: true });
body(s, bullets(TEXT.appendix_notes, 12), { x: 8.4, y: 3.5, w: 4.3, h: 3.4, paraSpaceAfter: 5 });

// ================= 12. Appendix — validation & limitations
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Appendix" });
title(s, "Appendix: Validation, Drift and Limitations");
card(s, 0.6, 1.45, 6.0, 3.3);
const ab = D.ablation;
s.addChart(pres.charts.BAR, [{ name: "Test PR-AUC", labels: ab.map((r) => TEXT.ablation_labels[r.feature_set] || r.feature_set), values: ab.map((r) => r.test_pr_auc) }],
  { x: 0.7, y: 1.5, w: 5.8, h: 3.2, barDir: "bar", barGapWidthPct: 35, ...chartBase({ title: "Test PR-AUC by feature set (positive rate = " + x.test_positive_rate.toFixed(3) + ")",
    chartColors: [HEX.brown], showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd", valAxisMinVal: 0 }) });
table(s, [["Period", "Actual rate", "Mean predicted", "PR-AUC"], ...TEXT.drift_rows],
      { box: { x: 0.6, y: 4.95, w: 6.0, colW: [1.8, 1.4, 1.5, 1.3] }, fontSize: 11, headSize: 11.5, boldFirst: true });
sub(s, "Checks and limitations", 6.95, 1.45, 5.8);
body(s, bullets(TEXT.limitations, 12), { x: 6.95, y: 1.95, w: 5.8, h: 4.95, paraSpaceAfter: 6 });

// ================= 13. Thank you
s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Appendix" });
s.addImage({ path: A("brush_tan_flat.png"), x: 4.2, y: 3.0, w: 4.9, h: 1.25 });
s.addText("Thank you", { x: 4.2, y: 3.0, w: 4.9, h: 1.25, fontFace: "Cambria", fontSize: 44, bold: true, color: HEX.char,
  align: "center", valign: "middle", margin: 0, isTextBox: true });
s.addText("Code, data pipeline and dashboard: github.com/Jhamusk18/flight-delay-intelligence", { x: 0.5, y: 4.6, w: 12.33,
  h: 0.4, fontSize: 13, color: HEX.grey, align: "center", margin: 0, isTextBox: true });

(async () => {
  const out = path.join(__dirname, "Flight_Delay_Prediction_Revised.pptx");
  await pres.writeFile({ fileName: out });
  // Optional post-processing: writes THEME colours into the theme part and mends a chart-axis
  // attribute some PowerPoint versions repair. Set PPTX_THEME_HELPER to an apply_theme.js to use it.
  if (process.env.PPTX_THEME_HELPER) {
    const { applyTheme } = require(process.env.PPTX_THEME_HELPER);
    await applyTheme(out, THEME);
  }
  console.log("wrote", out);
})();
