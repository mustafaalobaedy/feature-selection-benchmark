"""BibTeX helpers: parse references.bib, format SAGE Vancouver references, and write references.ris
(for Zotero / Mendeley).  Run directly to (re)write references.ris.
Author: Mustafa Muwafak Alobaedy
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ACCENT = {r"\'e": "é", r"\'a": "á", r"\'i": "í", r"\'o": "ó", r"\'u": "ú", r"\"o": "ö", r"\"u": "ü", r"\"a": "ä",
          r"\`e": "è", r"\c{c}": "ç", r"\~n": "ñ", r"\v{s}": "š", r"\v{c}": "č", r"\'c": "ć", r"\v{z}": "ž",
          r"\l": "ł", r"\o": "ø", r"\ss": "ß", r"\^o": "ô", r"\^e": "ê", r"\'E": "É", r"\"O": "Ö", r"\"U": "Ü"}


def clean(s):
    s = re.sub(r"\{\\([`'\"^~vc])\{?(\w)\}?\}", lambda m: ACCENT.get("\\" + m.group(1) + m.group(2),
               ACCENT.get("\\" + m.group(1) + "{" + m.group(2) + "}", m.group(2))), s)
    for k, v in ACCENT.items():
        s = s.replace("{" + k + "}", v).replace(k, v)
    s = s.replace("--", "–").replace("\\&", "&").replace("\\%", "%").replace("\\_", "_")
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def parse_bib(path=os.path.join(HERE, "references.bib")):
    text = open(path, encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        typ, key, body = m.group(1).lower(), m.group(2).strip(), m.group(3)
        e = {"type": typ}
        for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", body):
            e[fm.group(1).lower()] = fm.group(2)
        out[key] = e
    return out


def initials(first):
    parts = re.split(r"[\s\-]+", first.replace(".", ". ").strip())
    return "".join(p[0] for p in parts if p and p[0].isalpha())


def authors_vancouver(a):
    names = [x.strip() for x in a.split(" and ") if x.strip()]
    out = []
    for n in names:
        if n == "others":
            continue
        if "," in n:
            last, first = [clean(x) for x in n.split(",", 1)]
        else:
            parts = clean(n).split(); last, first = parts[-1], " ".join(parts[:-1])
        out.append(f"{last} {initials(first)}".strip())
    if len(out) > 6 or "others" in names:
        return ", ".join(out[:6]) + ", et al."
    return ", ".join(out)


def sentence_case(t):
    """Mimic SageV.bst: lower-case everything outside {...} except the first character."""
    out, depth = [], 0
    for i, ch in enumerate(t):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        out.append(ch if (depth > 0 or i == 0) else ch.lower())
    return "".join(out)


def vancouver(e):
    """SAGE Vancouver style (plain text)."""
    au = authors_vancouver(e.get("author", "")).rstrip(".")
    ti = clean(sentence_case(e.get("title", ""))).rstrip(".")
    yr = e.get("year", "")
    pg = clean(e.get("pages", ""))
    if e["type"] == "article":
        s = f"{au}. {ti}. {clean(e.get('journal', ''))} {yr}"
        if e.get("volume"):
            s += f"; {e['volume']}"
            if e.get("number"):
                s += f"({clean(e['number'])})"
        if pg:
            s += f": {pg}"
        s += "."
    else:
        s = f"{au}. {ti}. In: {clean(e.get('booktitle', ''))}, {yr}"
        if pg:
            s += f", pp. {pg}"
        s += "."
        if e.get("publisher"):
            s = s[:-1] + f". {clean(e['publisher'])}."
    if e.get("doi"):
        s += f" DOI: {e['doi']}."
    elif e.get("url"):
        s += f" {e['url']}."
    return s


def write_ris(bib, path=os.path.join(HERE, "references.ris")):
    out = []
    for key, e in bib.items():
        out.append("TY  - " + ("JOUR" if e["type"] == "article" else "CPAPER"))
        for a in [x.strip() for x in e.get("author", "").split(" and ") if x.strip() and x.strip() != "others"]:
            out.append(f"AU  - {clean(a)}")
        out.append(f"TI  - {clean(e.get('title', ''))}")
        t2 = e.get("journal") or e.get("booktitle")
        if t2:
            out.append(f"T2  - {clean(t2)}")
        out.append(f"PY  - {e.get('year', '')}")
        for f, tag in (("volume", "VL"), ("number", "IS"), ("publisher", "PB")):
            if e.get(f):
                out.append(f"{tag}  - {clean(e[f])}")
        if e.get("pages"):
            p = clean(e["pages"]).split("–")
            out.append(f"SP  - {p[0]}")
            if len(p) > 1:
                out.append(f"EP  - {p[1]}")
        if e.get("doi"):
            out.append(f"DO  - {e['doi']}")
        if e.get("url"):
            out.append(f"UR  - {e['url']}")
        out.append(f"ID  - {key}")
        out.append("ER  - \n")
    open(path, "w", encoding="utf-8").write("\n".join(out))
    return len(bib)


if __name__ == "__main__":
    b = parse_bib()
    print("wrote", write_ris(b), "entries to references.ris")
    for k in list(b)[:3]:
        print(vancouver(b[k]))
