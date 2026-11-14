// Build: npm install docx (anywhere on NODE_PATH), then: node docs/tools/md2docx.js   (charts: python docs/tools/charts.py)
// Convert docs/router_pipeline.md into a formatted Word document.
const fs = require("fs");
const path = require("path");
const S = require("path").resolve(__dirname, "..", "figures");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, ImageRun, LevelFormat, BorderStyle, Footer, PageNumber, TableLayoutType,
} = require("docx");

const SRC = path.resolve(__dirname, "..", "router_pipeline.md");
const OUT = path.resolve(__dirname, "..", "router_pipeline.docx");
const CONTENT_W = 9906; // A4 width 11906 DXA minus 2 x 1000 margins
const BLUE = "1F4E79", LIGHT = "EAF1F8", CODEBG = "F4F4F4";

// Charts replace the ```mermaid blocks, in the order they appear in the Markdown.
const CHARTS = [
  { file: "chart_overview.png", w: 640, ratio: 3.2 / 10.6 },
  { file: "chart_route.png", w: 430, ratio: 2042 / 1435 },
  { file: "chart_batch.png", w: 470, ratio: null },
  { file: "chart_tuning.png", w: 560, ratio: null },
  { file: "chart_video.png", w: 470, ratio: null },
];
function pngSize(file) { const b = fs.readFileSync(file); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }

// Inline markup: **bold**, *italic*, `code`
function runs(text, base = {}) {
  base = { font: "Arial", ...base };
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), ...base, font: "Courier New", size: base.size ? base.size - 1 : 19 }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

function splitRow(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}

function makeTable(rows) {
  const n = rows[0].length;
  const plain = (s) => s.replace(/\*\*|`|\*/g, "");
  // code (`...`) is monospaced and wider, and the longest unbreakable word must fit
  const need = (s) => {
    const codeLen = (s.match(/`[^`]+`/g) || []).reduce((a, c) => a + c.length * 0.35, 0);
    const longestWord = Math.max(0, ...plain(s).split(/\s+/).map((w) => w.length)) * 1.25;
    return Math.max(plain(s).length + codeLen, longestWord);
  };
  const weights = [...Array(n).keys()].map((i) =>
    Math.max(8, Math.min(48, Math.max(...rows.map((r) => need(r[i] || ""))))));
  const total = weights.reduce((a, b) => a + b, 0);
  const widths = weights.map((w) => Math.floor((w / total) * CONTENT_W));
  widths[n - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "B7C9DB" };
  const borders = { top: border, bottom: border, left: border, right: border };
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    layout: TableLayoutType.FIXED,
    columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0,
      cantSplit: true,
      children: widths.map((w, ci) => new TableCell({
        width: { size: w, type: WidthType.DXA },
        borders,
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: BLUE, color: "auto" }
          : ri % 2 === 0 ? { type: ShadingType.CLEAR, fill: LIGHT, color: "auto" } : undefined,
        margins: { top: 50, bottom: 50, left: 90, right: 90 },
        children: [new Paragraph({
          spacing: { before: 0, after: 0 },
          children: runs(r[ci] || "", ri === 0 ? { bold: true, color: "FFFFFF", size: 17 } : { size: 17 }),
        })],
      })),
    })),
  });
}

function codeBlock(lines) {
  return lines.map((l, i) => new Paragraph({
    shading: { type: ShadingType.CLEAR, fill: CODEBG, color: "auto" },
    spacing: { before: i === 0 ? 80 : 0, after: i === lines.length - 1 ? 160 : 0, line: 240 },
    indent: { left: 120, right: 120 },
    children: [new TextRun({ text: l.length ? l : " ", font: "Courier New", size: 16 })],
  }));
}

const md = fs.readFileSync(SRC, "utf8").split("\n");
const body = [];
let chartIdx = 0, para = [], i = 0;
const flush = () => {
  if (para.length) {
    const t = para.join(" ");
    const italicPara = t.startsWith("*") && !t.startsWith("**") && t.endsWith("*") && !t.endsWith("**");
    body.push(new Paragraph({ spacing: { after: 120 },
      children: italicPara ? runs(t.slice(1, -1), { italics: true, color: "444444" }) : runs(t) }));
  }
  para = [];
};

while (i < md.length) {
  const line = md[i];
  if (line.startsWith("```")) {
    flush();
    const lang = line.slice(3).trim();
    const block = [];
    i++;
    while (i < md.length && !md[i].startsWith("```")) block.push(md[i++]);
    i++;
    if (lang === "mermaid") {
      const c = CHARTS[chartIdx++];
      const file = path.join(S, c.file);
      const sz = pngSize(file);
      body.push(new Paragraph({
        alignment: AlignmentType.CENTER, spacing: { before: 120, after: 200 },
        children: [new ImageRun({ type: "png", data: fs.readFileSync(file),
          transformation: { width: c.w, height: Math.round(c.w * sz.h / sz.w) } })],
      }));
    } else {
      body.push(...codeBlock(block));
    }
    continue;
  }
  if (line.startsWith("|")) {
    flush();
    const rows = [];
    while (i < md.length && md[i].startsWith("|")) {
      if (!/^\|\s*:?-{3,}/.test(md[i])) rows.push(splitRow(md[i]));
      i++;
    }
    body.push(makeTable(rows));
    body.push(new Paragraph({ spacing: { after: 80 }, children: [] }));
    continue;
  }
  if (line.startsWith("# ")) { flush(); body.push(new Paragraph({ heading: HeadingLevel.TITLE, children: runs(line.slice(2)) })); i++; continue; }
  if (line.startsWith("## ")) { flush(); body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(line.slice(3)) })); i++; continue; }
  if (line.startsWith("### ")) { flush(); body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(line.slice(4)) })); i++; continue; }
  if (line.trim() === "---") {
    flush();
    body.push(new Paragraph({ spacing: { before: 60, after: 60 },
      border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "B7C9DB", space: 1 } }, children: [] }));
    i++; continue;
  }
  if (/^- /.test(line)) {
    flush();
    body.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 60 }, children: runs(line.slice(2)) }));
    i++; continue;
  }
  if (line.trim() === "") { flush(); i++; continue; }
  para.push(line.trim());
  i++;
}
flush();

const doc = new Document({
  creator: "Ashwin Kuruvilla",
  title: "yolo-router: pipeline, parameters and checks",
  styles: {
    default: { document: { run: { font: "Arial", size: 20 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: "Arial", size: 40, bold: true, color: BLUE },
        paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: "Arial", size: 30, bold: true, color: BLUE },
        paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: "Arial", size: 24, bold: true, color: BLUE },
        paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 },
      margin: { top: 1000, bottom: 1000, left: 1000, right: 1000 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [
      new TextRun({ text: "yolo-router pipeline  |  page ", size: 16, color: "808080" }),
      new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "808080" })] })] }) },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log(`wrote ${OUT}: ${body.length} blocks, ${chartIdx} charts`);
});
