"""Small LaTeX-math -> OMML (Word equation) converter for the subset of LaTeX used in main.tex.
Equations become native Word equations that open in Word's equation editor.
Author: Mustafa Muwafak Alobaedy
"""
import re

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "lambda": "λ", "mu": "μ",
         "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "theta": "θ",
         "pi": "π", "Phi": "Φ", "Delta": "Δ", "Sigma": "Σ", "Omega": "Ω", "eta": "η", "kappa": "κ", "nu": "ν"}
SYMB = {"le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "in": "∈", "sim": "∼",
        "times": "×", "leftarrow": "←", "rightarrow": "→", "to": "→", "ldots": "…", "cdots": "⋯", "cdot": "·",
        "ast": "∗", "infty": "∞", "approx": "≈", "pm": "±", "lceil": "⌈", "rceil": "⌉", "lfloor": "⌊",
        "rfloor": "⌋", "|": "‖", "mid": "∣", "cup": "∪", "cap": "∩", "setminus": "∖", "prime": "′",
        "quad": "  ", "qquad": "    ", ",": " ", ";": " ", ":": " ", "!": "", " ": " ", "{": "{", "}": "}",
        "%": "%", "_": "_", "langle": "⟨", "rangle": "⟩", "log": "log", "exp": "exp", "min": "min",
        "max": "max", "lvert": "|", "rvert": "|", "ell": "ℓ", "partial": "∂", "forall": "∀", "exists": "∃"}
FUNCS = {"log", "exp", "min", "max"}
NARY = {"sum": "∑", "prod": "∏", "int": "∫"}
PLAIN_CH = set("0123456789+-=()[],.;:/|<>!'−") | {"≤", "≥", "≠", "∈", "∼", "×", "←", "…", "·", "∗", "≈"}


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def run(t, sty=None):
    if not t:
        return ""
    rpr = f'<m:rPr><m:sty m:val="{sty}"/></m:rPr>' if sty else ""
    return f'<m:r>{rpr}<m:t xml:space="preserve">{esc(t)}</m:t></m:r>'


def tokenize(s):
    toks, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            toks.append("\\" + m.group(1)); i += len(m.group(0))
        elif c.isspace():
            i += 1
        elif c.isdigit():
            m = re.match(r"[0-9]+(?:\.[0-9]+)*", s[i:])
            toks.append(m.group(0)); i += len(m.group(0))
        else:
            toks.append(c); i += 1
    return toks


class P:
    def __init__(self, s):
        self.t = tokenize(s); self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def nxt(self):
        tok = self.peek(); self.i += 1; return tok

    def group_raw(self):
        """Return the raw tokens inside the next {...} (or a single token)."""
        if self.peek() != "{":
            return [self.nxt()]
        self.nxt(); depth, out = 1, []
        while True:
            tok = self.nxt()
            if tok is None:
                break
            if tok == "{":
                depth += 1
            elif tok == "}":
                depth -= 1
                if depth == 0:
                    break
            out.append(tok)
        return out

    def arg(self):
        sub = P(""); sub.t = self.group_raw(); return sub.expr()

    def text_arg(self):
        toks = self.group_raw()
        return "".join(" " if t in ("\\,", "\\ ", "~") else (t[1:] if t.startswith("\\") else t) for t in toks)

    def expr(self, stop=()):
        out = []
        while self.peek() is not None and self.peek() not in stop:
            a = self.atom(stop)
            if a is None:
                continue
            out.append(self.scripts(a))
        return "".join(out)

    def scripts(self, base):
        sub = sup = None
        while self.peek() in ("_", "^"):
            k = self.nxt(); v = self.arg()
            if k == "_":
                sub = v
            else:
                sup = v
        if sub is not None and sup is not None:
            return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"
        if sub is not None:
            return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"
        if sup is not None:
            return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"
        return base

    def atom(self, stop=()):
        tok = self.nxt()
        if tok == "{":
            self.i -= 1; return self.arg()
        if tok in ("&",):
            return run(" ")
        if tok == "(":
            inner = self.expr(stop=(")",) + tuple(stop))
            if self.peek() == ")":
                self.nxt()
            return f"<m:d><m:e>{inner}</m:e></m:d>"
        if tok in ("|", "\\|"):
            sym = "|" if tok == "|" else "‖"
            inner = self.expr(stop=(tok,) + tuple(stop))
            if self.peek() == tok:
                self.nxt()
            return (f'<m:d><m:dPr><m:begChr m:val="{sym}"/><m:endChr m:val="{sym}"/></m:dPr>'
                    f"<m:e>{inner}</m:e></m:d>")
        if not tok.startswith("\\"):
            if tok.isalpha():
                return run(tok)
            if tok[0].isdigit():
                return run(tok, "p")
            return run("−" if tok == "-" else tok, "p")
        name = tok[1:]
        if name in ("frac", "dfrac", "tfrac"):
            a = self.arg(); b = self.arg()
            return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"
        if name == "sqrt":
            return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{self.arg()}</m:e></m:rad>'
        if name in NARY:
            lo = hi = ""
            while self.peek() in ("_", "^"):
                k = self.nxt(); v = self.arg()
                if k == "_":
                    lo = v
                else:
                    hi = v
            body = self.scripts(self.atom(stop)) if self.peek() not in (None,) + tuple(stop) else ""
            hide = "" if hi else '<m:supHide m:val="1"/>'
            lohide = "" if lo else '<m:subHide m:val="1"/>'
            loc = "subSup" if name == "int" else "undOvr"
            return (f'<m:nary><m:naryPr><m:chr m:val="{NARY[name]}"/><m:limLoc m:val="{loc}"/>{hide}{lohide}</m:naryPr>'
                    f"<m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{body}</m:e></m:nary>")
        if name in ("mathrm", "operatorname", "text", "textrm", "mathit"):
            return run(self.text_arg(), "i" if name == "mathit" else "p")
        if name in ("mathbf", "boldsymbol", "bm"):
            return run(self.text_arg(), "b")
        if name in ("mathcal",):
            t = self.text_arg()
            LL = {"B": "ℬ", "E": "ℰ", "F": "ℱ", "H": "ℋ", "I": "ℐ", "L": "ℒ", "M": "ℳ", "R": "ℛ"}
            return run("".join(LL.get(c, chr(0x1D49C + ord(c) - 65)) if c.isupper() else c for c in t))
        if name in ("hat", "widehat", "bar", "overline", "tilde"):
            ch = {"hat": "̂", "widehat": "̂", "bar": "̅", "overline": "̅", "tilde": "̃"}[name]
            return f'<m:acc><m:accPr><m:chr m:val="{ch}"/></m:accPr><m:e>{self.arg()}</m:e></m:acc>'
        if name == "left":
            o = self.nxt(); o = "‖" if o == "\\|" else ("{" if o == "\\{" else ("" if o == "." else o))
            depth, toks = 1, []
            while True:
                t = self.nxt()
                if t is None:
                    break
                if t == "\\left":
                    depth += 1
                elif t == "\\right":
                    depth -= 1
                    if depth == 0:
                        c = self.nxt(); c = "‖" if c == "\\|" else ("}" if c == "\\}" else ("" if c == "." else c))
                        break
                toks.append(t)
            sub = P(""); sub.t = toks
            return f'<m:d><m:dPr><m:begChr m:val="{esc(o)}"/><m:endChr m:val="{esc(c)}"/></m:dPr><m:e>{sub.expr()}</m:e></m:d>'
        if name in ("bigl", "bigr", "Bigl", "Bigr", "big", "Big", "displaystyle", "nonumber", "limits"):
            return None
        if name == "begin":
            env = self.text_arg()
            if env == "cases":
                rows, cur, toks, depth = [], [], [], 0
                while True:
                    t = self.nxt()
                    if t is None:
                        break
                    if t == "\\begin":
                        depth += 1
                    if t == "\\end":
                        if depth == 0:
                            self.text_arg(); break
                        depth -= 1
                    if t == "\\\\" and depth == 0:
                        rows.append(toks); toks = []; continue
                    toks.append(t)
                if toks:
                    rows.append(toks)
                rx = []
                for r in rows:
                    sub = P(""); sub.t = r; rx.append(f"<m:e>{sub.expr()}</m:e>")
                return (f'<m:d><m:dPr><m:begChr m:val="{{"/><m:endChr m:val=""/></m:dPr><m:e><m:eqArr>{"".join(rx)}'
                        f"</m:eqArr></m:e></m:d>")
            return None
        if name in GREEK:
            return run(GREEK[name])
        if name in FUNCS:
            return run(name, "p")
        if name in SYMB:
            return run(SYMB[name], "p")
        if name == "\\":
            return run(" ")
        return run(name)


def omml(latex, display=False):
    # split/aligned environments: Word gets the equation on one line (it re-wraps itself)
    latex = re.sub(r"\\(begin|end)\{(split|aligned)\}", " ", latex).replace("\\\\", " ").replace("&", " ")
    latex = latex.replace("{}", " ")
    body = P(latex).expr()
    m = f'<m:oMath xmlns:m="{M_NS}">{body}</m:oMath>'
    if display:
        return f'<m:oMathPara xmlns:m="{M_NS}">{m}</m:oMathPara>'
    return m


if __name__ == "__main__":
    print(omml(r"\mathrm{CD}=q_{\alpha}\sqrt{\frac{K(K+1)}{6N}}"))
