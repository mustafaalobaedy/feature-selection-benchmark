"""Build the Word copy of the manuscript from main.tex (python-docx).

* equations -> native Word equations (OMML), numbered
* \\cite -> SAGE Vancouver numbers in order of first citation; reference list from references.bib
* figures, tables, algorithms (9 pt), yellow AI statement, author metadata
Output: "<first five title words> V<xx>.docx" in Paper/.
Usage:  python build_docx.py [version]       (default version 01)
Author: Mustafa Muwafak Alobaedy
"""
import os, re, sys, copy, datetime
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_COLOR_INDEX, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(PAPER, "references"))
from latex_math_omml import omml
import bibtools

AUTHOR = "Mustafa Muwafak Alobaedy"
VERSION = sys.argv[1] if len(sys.argv) > 1 else "01"
FONT, SIZE = "Times New Roman", 12


# ------------------------------------------------------------------ read and expand LaTeX
def strip_comments(s):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) if not ln.lstrip().startswith("%") else "" for ln in s.split("\n"))


def expand_inputs(s):
    def rep(m):
        p = os.path.normpath(os.path.join(HERE, m.group(1)))
        return strip_comments(open(p, encoding="utf-8").read())
    return re.sub(r"\\input\{([^}]*)\}", rep, s)


SRC = expand_inputs(strip_comments(open(os.path.join(HERE, "main.tex"), encoding="utf-8").read()))


def braced(s, start):
    """Return (content, end_index) of the {...} group starting at s[start] == '{'."""
    assert s[start] == "{", s[start:start + 30]
    depth, i = 0, start
    while i < len(s):
        if s[i] == "\\":
            i += 2; continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1:i], i + 1
        i += 1
    raise ValueError("unbalanced")


def cmd_arg(s, name):
    m = re.search(r"\\" + name + r"\{", s)
    return braced(s, m.end() - 1)[0] if m else ""


TITLE = cmd_arg(SRC, "title")
ABSTRACT = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", SRC, re.S).group(1).strip()
KEYWORDS = cmd_arg(SRC, "keywords")
AFFIL = re.sub(r"\\affilnum\{\d+\}", "", cmd_arg(SRC, "affiliation")).strip()
EMAIL = cmd_arg(SRC, "email")
CORR = re.sub(r"\s+", " ", cmd_arg(SRC, "corrauth")).strip()
BODY = SRC[SRC.index("\\maketitle") + len("\\maketitle"):SRC.index("\\bibliographystyle")]

# ------------------------------------------------------------------ numbering pass
labels, counters = {}, {"sec": [0, 0, 0], "equation": 0, "figure": 0, "table": 0, "algorithm": 0}
last = None
for m in re.finditer(r"\\(section|subsection|subsubsection)(\*?)\{|\\begin\{(equation|figure\*?|table\*?|algorithm)\}"
                     r"|\\label\{([^}]*)\}", BODY):
    if m.group(1):
        if m.group(2):
            continue
        lvl = ["section", "subsection", "subsubsection"].index(m.group(1))
        c = counters["sec"]; c[lvl] += 1
        for j in range(lvl + 1, 3):
            c[j] = 0
        last = ".".join(str(x) for x in c[:lvl + 1])
    elif m.group(3):
        env = m.group(3).rstrip("*"); counters[env] += 1; last = str(counters[env])
    else:
        labels[m.group(4)] = last

cite_order = []
for g in re.findall(r"\\cite\{([^}]*)\}", ABSTRACT + BODY):
    for k in g.split(","):
        k = k.strip()
        if k not in cite_order:
            cite_order.append(k)
CITE = {k: i + 1 for i, k in enumerate(cite_order)}


def cite_text(keys):
    nums = sorted(CITE[k.strip()] for k in keys.split(","))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(str(x) for x in nums[i:j + 1]))
        i = j + 1
    return "[" + ",".join(out) + "]"


# ------------------------------------------------------------------ document helpers
doc = Document()
st = doc.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(SIZE)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
st.paragraph_format.space_after = Pt(0)
for lvl, sz in ((1, 13), (2, 12), (3, 12)):
    h = doc.styles[f"Heading {lvl}"]; h.font.name = FONT; h.font.size = Pt(sz); h.font.bold = True
    h.font.italic = lvl == 3; h.font.color.rgb = RGBColor(0, 0, 0)
    h.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    rf = h.element.rPr.find(qn("w:rFonts"))
    for a in list(rf.attrib):
        del rf.attrib[a]
    rf.set(qn("w:ascii"), FONT); rf.set(qn("w:hAnsi"), FONT)
    h.paragraph_format.space_before = Pt(12); h.paragraph_format.space_after = Pt(6)
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))
TEXT_W = 6.27

cp = doc.core_properties
cp.author = AUTHOR; cp.last_modified_by = AUTHOR; cp.title = re.sub(r"\s+", " ", TITLE)
cp.subject = "Feature selection benchmark"; cp.keywords = KEYWORDS
cp.comments = f"Manuscript V{VERSION} for Intelligent Data Analysis"
cp.created = cp.modified = datetime.datetime.now()


def add_math(p, latex):
    p._p.append(parse_xml(omml(latex)))


def add_runs(p, text, bold=False, italic=False, hl=False, size=None):
    """Add LaTeX-formatted inline text to paragraph p."""
    i = 0
    buf = []

    def flush():
        if buf:
            t = "".join(buf); buf.clear()
            r = p.add_run(t); r.bold = bold or None; r.italic = italic or None
            if hl:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            if size:
                r.font.size = Pt(size)
    while i < len(text):
        c = text[i]
        if c == "$":
            j = text.index("$", i + 1); mth = text[i + 1:j].strip()
            sup = re.fullmatch(r"\^\{?([^{}]*)\}?", mth)
            simple = {"<": "<", ">": ">", "\\le": "≤", "\\ge": "≥", "\\times": "×", "\\pm": "±"}
            if sup:
                flush(); rs = p.add_run(sup.group(1)); rs.font.superscript = True
                if size:
                    rs.font.size = Pt(size)
            elif mth in simple:
                buf.append(simple[mth])
            elif re.fullmatch(r"[=<>0-9.,+\-\s]+", mth):
                buf.append(re.sub(r"\s*([=<>])\s*", r" \1 ", mth).strip())
            else:
                flush(); add_math(p, mth)
            i = j + 1; continue
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", text[i:]); name = m.group(1); k = i + len(m.group(0))
            if name in ("cite", "ref", "emph", "textbf", "hl", "url", "textit", "mbox", "texttt"):
                arg, k2 = braced(text, k)
                if name == "cite":
                    buf.append(cite_text(arg))
                elif name == "ref":
                    buf.append(labels.get(arg, "??"))
                elif name in ("url", "texttt", "mbox"):
                    buf.append(arg)
                else:
                    flush()
                    add_runs(p, arg, bold=bold or name == "textbf", italic=italic or name in ("emph", "textit"),
                             hl=hl or name == "hl", size=size)
                i = k2; continue
            rep = {"%": "%", "_": "_", "&": "&", "#": "#", " ": " ", ",": " ", "ldots": "…", "\\": "\n",
                   "{": "{", "}": "}", "-": ""}
            if name in rep:
                buf.append(rep[name]); i = k; continue
            if name in ("small", "sf", "centering", "footnotesize", "noindent", "par"):
                i = k; continue
            buf.append(name); i = k; continue
        if text.startswith("---", i):
            buf.append("—"); i += 3; continue
        if text.startswith("--", i):
            buf.append("–"); i += 2; continue
        if text.startswith("``", i):
            buf.append("“"); i += 2; continue
        if text.startswith("''", i):
            buf.append("”"); i += 2; continue
        if c == "~":
            buf.append("\u00a0"); i += 1; continue
        if c in "{}":
            i += 1; continue
        buf.append(c); i += 1
    flush()


def para(text, style=None, align=None, indent=True, **kw):
    p = doc.add_paragraph(style=style)
    if align:
        p.alignment = align
    add_runs(p, re.sub(r"\s+", " ", text).strip(), **kw)
    return p


def caption(kind, num, text, above=False):
    p = doc.add_paragraph(); p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(6)
    r = p.add_run(f"{kind} {num}. "); r.bold = True; r.font.size = Pt(10)
    add_runs(p, re.sub(r"\s+", " ", text).strip(), size=10)
    p.paragraph_format.keep_with_next = above


def border(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = parse_xml('<w:tcBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>')
        tcPr.append(b)
    for e, sz in edges.items():
        b.append(parse_xml(f'<w:{e} xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
                           f'w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'))


def split_unescaped(s, sep):
    return [x for x in re.split(r"(?<!\\)" + re.escape(sep), s)]


def do_table(block):
    cap = cmd_arg(block, "caption"); num = labels.get(cmd_arg(block, "label"), "?")
    caption("Table", num, cap, above=True)
    tab = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", block, re.S).group(1)
    notes = re.findall(r"\\multicolumn\{\d+\}\{[^}]*\}\{(.*?)\}\\\\", tab)
    tab = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{.*?\}\\\\", "", tab)
    head, rest = tab.split("\\midrule", 1)
    head = head.replace("\\toprule", "")
    rest = rest.replace("\\bottomrule", "")
    rows = [r for r in [head] + rest.split("\\\\") if r.strip()]
    rows = [[c.strip() for c in split_unescaped(r.replace("\\\\", ""), "&")] for r in rows]
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    fs = 8 if ncol > 8 or len(rows) > 25 else 9
    for i, r in enumerate(rows):
        for j in range(ncol):
            cell = t.cell(i, j); cp_ = cell.paragraphs[0]
            cp_.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            cp_.alignment = WD_ALIGN_PARAGRAPH.LEFT if j < 2 else WD_ALIGN_PARAGRAPH.CENTER
            add_runs(cp_, r[j] if j < len(r) else "", bold=(i == 0), size=fs)
            if i == 0:
                border(cell, top=8, bottom=4)
            if i == len(rows) - 1:
                border(cell, bottom=8)
    plain = lambda x: re.sub(r"\\[a-zA-Z]+|[{}$^]", "", x)
    lens = [max(max(len(w) for w in (plain(r[j]) if j < len(r) else "").split() or [""]) if i == 0 else
                len(plain(r[j]) if j < len(r) else "") for i, r in enumerate(rows)) for j in range(ncol)]
    lens = [min(max(l, 4), 28) + 2.5 for l in lens]
    tot = sum(lens)
    t.autofit = False
    for j in range(ncol):
        w = Inches(TEXT_W * lens[j] / tot)
        t.columns[j].width = w
        for i in range(len(rows)):
            t.cell(i, j).width = w
    for n in notes:
        p = para(n, size=9); p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    doc.add_paragraph()


def do_figure(block, wide):
    fn = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", block).group(1)
    path = os.path.join(PAPER, "figures", fn)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.add_run().add_picture(path, width=Inches(TEXT_W if wide else 5.0)); p.paragraph_format.keep_with_next = True
    caption("Figure", labels.get(cmd_arg(block, "label"), "?"), cmd_arg(block, "caption"))


def do_equation(block):
    lab = re.search(r"\\label\{([^}]*)\}", block)
    latex = re.sub(r"\\label\{[^}]*\}", "", block).strip()
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
    pf.space_before = Pt(6); pf.space_after = Pt(6)
    p.add_run("\t"); add_math(p, latex); p.add_run(f"\t({labels[lab.group(1)]})")


KW = {"Require": "Require:", "Ensure": "Ensure:"}


def do_algorithm(block):
    cap = cmd_arg(block, "caption"); num = labels.get(cmd_arg(block, "label"), "?")
    p = doc.add_paragraph(); p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    border_p(p, top=True, bottom=True)
    r = p.add_run(f"Algorithm {num}. "); r.bold = True; r.font.size = Pt(9)
    add_runs(p, cap, size=9)
    body = re.search(r"\\begin\{algorithmic\}(?:\[\d\])?(.*?)\\end\{algorithmic\}", block, re.S).group(1)
    depth, n = 0, 0
    lines = [ln.strip() for ln in body.split("\n") if ln.strip()]
    for k, ln in enumerate(lines):
        m = re.match(r"\\(\w+)(.*)", ln); name, rest = m.group(1), m.group(2).strip()
        if name in ("EndFor", "EndIf", "EndWhile", "Else"):
            depth -= 1
        q = doc.add_paragraph(); q.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        q.paragraph_format.left_indent = Inches(0.25 * max(depth, 0) + (0 if name in KW else 0.3))
        q.paragraph_format.first_line_indent = Inches(0 if name in KW else -0.3)
        if name not in KW:
            n += 1; rn = q.add_run(f"{n}:\t"); rn.font.size = Pt(9)
            q.paragraph_format.tab_stops.add_tab_stop(Inches(0.25 * max(depth, 0) + 0.3))

        def kw(t):
            rr = q.add_run(t); rr.bold = True; rr.font.size = Pt(9)
        arg = braced(rest, 0)[0] if rest.startswith("{") else rest
        if name in KW:
            kw(KW[name] + " "); add_runs(q, arg, size=9)
        elif name == "State":
            if arg.startswith("\\Return"):
                kw("return "); add_runs(q, arg[len("\\Return"):].strip(), size=9)
            else:
                add_runs(q, arg, size=9)
        elif name == "For":
            kw("for "); add_runs(q, arg, size=9); kw(" do"); depth += 1
        elif name == "If":
            kw("if "); add_runs(q, arg, size=9); kw(" then"); depth += 1
        elif name == "Else":
            kw("else"); depth += 1
        elif name == "EndFor":
            kw("end for")
        elif name == "EndIf":
            kw("end if")
        else:
            add_runs(q, arg, size=9)
        if k == len(lines) - 1:
            border_p(q, bottom=True)
    doc.add_paragraph()


def border_p(p, top=False, bottom=False):
    pPr = p._p.get_or_add_pPr()
    x = '<w:pBdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    if top:
        x += '<w:top w:val="single" w:sz="6" w:space="1" w:color="000000"/>'
    if bottom:
        x += '<w:bottom w:val="single" w:sz="6" w:space="1" w:color="000000"/>'
    pPr.append(parse_xml(x + "</w:pBdr>"))


# ------------------------------------------------------------------ title page
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run(re.sub(r"\s+", " ", TITLE)); r.bold = True; r.font.size = Pt(16)
para(AUTHOR + "¹", align=WD_ALIGN_PARAGRAPH.CENTER)
para("¹" + AFFIL, align=WD_ALIGN_PARAGRAPH.CENTER, size=11)
para("Corresponding author: " + CORR + " Email: " + EMAIL, size=11)
doc.add_heading("Abstract", 1)
para(ABSTRACT)
kp = doc.add_paragraph(); kr = kp.add_run("Keywords: "); kr.bold = True; add_runs(kp, KEYWORDS)

# ------------------------------------------------------------------ body
ENV_HEAD = {"acks": "Acknowledgements", "dci": "Declaration of conflicting interests", "funding": "Funding"}
pos, buf = 0, []
tokens = re.split(r"(\\begin\{(?:equation|figure\*?|table\*?|algorithm|itemize)\}.*?\\end\{(?:equation|figure\*?|table\*?|"
                  r"algorithm|itemize)\})", BODY, flags=re.S)


def flush_paras(text):
    for chunk in re.split(r"\n\s*\n", text):
        lines = [ln for ln in chunk.split("\n") if ln.strip()]
        cur = []
        for ln in lines:
            m = re.match(r"\s*\\(section|subsection|subsubsection)(\*?)\{", ln)
            env = re.match(r"\s*\\(begin|end)\{(acks|dci|funding)\}", ln)
            if m or env:
                if cur:
                    para(" ".join(cur)); cur = []
                if env:
                    if env.group(1) == "begin":
                        doc.add_heading(ENV_HEAD[env.group(2)], 1)
                    continue
                title, _ = braced(ln.strip(), ln.strip().index("{"))
                lvl = ["section", "subsection", "subsubsection"].index(m.group(1)) + 1
                lab = re.search(r"\\label\{([^}]*)\}", ln)
                title = title.rstrip(".")
                if m.group(2):
                    h = doc.add_heading("", lvl)
                else:
                    numtxt = NEXTSEC(lvl)
                    h = doc.add_heading(f"{numtxt} ", lvl)
                    SECSTATE[lvl - 1] = numtxt
                add_runs(h, title)
                continue
            cur.append(ln.strip())
        if cur:
            para(" ".join(cur))


SECSTATE = ["", "", ""]
_sec = [0, 0, 0]


def NEXTSEC(lvl):
    _sec[lvl - 1] += 1
    for j in range(lvl, 3):
        _sec[j] = 0
    return ".".join(str(x) for x in _sec[:lvl])


def sync_labels():
    pass


# keep section counter consistent with labelled sections: run counter for all numbered headings
def heading_numbers():
    nums, c = [], [0, 0, 0]
    for m in re.finditer(r"\\(section|subsection|subsubsection)(\*?)\{", BODY):
        if m.group(2):
            continue
        lvl = ["section", "subsection", "subsubsection"].index(m.group(1))
        c[lvl] += 1
        for j in range(lvl + 1, 3):
            c[j] = 0
        nums.append(".".join(str(x) for x in c[:lvl + 1]))
    return iter(nums)


HN = heading_numbers()
NEXTSEC = lambda lvl: next(HN)  # noqa: E731  (all headings numbered in document order)
_orig_labels = dict(labels)
for k in list(labels):
    pass

for tok in tokens:
    if not tok.strip():
        continue
    m = re.match(r"\\begin\{(equation|figure\*?|table\*?|algorithm|itemize)\}", tok)
    if not m:
        # headings with labels must also consume the iterator
        flush_paras(tok); continue
    env = m.group(1)
    if env == "equation":
        do_equation(tok[len("\\begin{equation}"):tok.rindex("\\end{equation}")])
    elif env.startswith("figure"):
        do_figure(tok, env.endswith("*"))
    elif env.startswith("table"):
        do_table(tok)
    elif env == "algorithm":
        do_algorithm(tok)
    elif env == "itemize":
        for it in re.split(r"\\item\s+", tok[len("\\begin{itemize}"):tok.rindex("\\end{itemize}")])[1:]:
            q = para(it, style="List Bullet")

# ------------------------------------------------------------------ references
doc.add_heading("References", 1)
bib = bibtools.parse_bib()
for k in cite_order:
    q = doc.add_paragraph(); q.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    q.paragraph_format.space_after = Pt(4)
    q.paragraph_format.left_indent = Inches(0.35); q.paragraph_format.first_line_indent = Inches(-0.35)
    q.add_run(f"{CITE[k]}.\t" + bibtools.vancouver(bib[k])).font.size = Pt(11)
missing = [k for k in cite_order if k not in bib]
assert not missing, missing

words = re.sub(r"[^\w ]", " ", re.sub(r"\s+", " ", TITLE)).split()[:5]
out = os.path.join(PAPER, " ".join(words) + f" V{VERSION}.docx")
doc.save(out)
print("saved", out, "| citations:", len(cite_order), "| labels:", len(labels))
