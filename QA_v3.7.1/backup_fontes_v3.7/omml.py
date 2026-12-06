"""Converte um subconjunto de LaTeX em equações nativas do Word (OMML). Sem dependências externas.
Suporta: ^ _ ' {}  \\frac \\sqrt \\sum(_ ^) \\min(_) \\hat \\tilde \\bar \\overrightarrow \\overleftarrow
\\left..\\right  \\text \\mathrm \\\\ (linhas empilhadas)  letras gregas e símbolos usuais."""
import re
from xml.sax.saxutils import escape
from lxml import etree

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = f'xmlns:m="{M}" xmlns:w="{W}"'

SIM = {  # comandos que viram um caractere
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "theta": "θ", "kappa": "κ", "mu": "μ",
    "sigma": "σ", "eta": "η", "xi": "ξ", "varphi": "φ", "pi": "π", "cdot": "·", "odot": "⊙", "le": "≤", "ge": "≥",
    "in": "∈", "approx": "≈", "times": "×", "pm": "±", "top": "⊤", "ldots": "…", "to": "→", "infty": "∞",
    "mathcal{L}": "ℒ", "Delta": "Δ", "neq": "≠", "ell": "ℓ",
}
ESP = {",": "\u2009", ";": "\u2005", "quad": "\u2003", "qquad": "\u2003\u2003", " ": " ", "!": ""}
DELIM = {"(": "(", ")": ")", "[": "[", "]": "]", "\\{": "{", "\\}": "}", "|": "|", "\\lVert": "‖", "\\rVert": "‖",
         "\\lfloor": "⌊", "\\rfloor": "⌋", "\\lvert": "|", "\\rvert": "|", ".": ""}
FUNCS = {"log", "exp", "tanh", "min", "max", "var", "sinal"}


def _tok(s):
    out = []; i = 0
    while i < len(s):
        c = s[i]
        mt = re.match(r"\\(text|mathrm)\{([^{}]*)\}", s[i:])
        if mt:
            out += ["\\" + mt.group(1), "{", "§" + mt.group(2), "}"]; i += len(mt.group(0)); continue
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:]); out.append("\\" + m.group(1)); i += len(m.group(0))
        elif c.isspace():
            i += 1
        else:
            out.append(c); i += 1
    return out


class P:
    def __init__(self, s, tam=None):
        self.t = _tok(s); self.i = 0; self.tam = tam

    # ---------- elementos básicos ----------
    def run(self, txt, sty=None, nor=False):
        rp = ""; fonte = "Arial"
        if sty == "p":  # texto reto (funções, descritores): nor funciona no Word e no LibreOffice
            nor = True; sty = None; fonte = "Cambria Math"
        if nor:
            rp = '<m:rPr><m:nor/></m:rPr>'
        elif sty:
            rp = f'<m:rPr><m:sty m:val="{sty}"/></m:rPr>'
        wp = ""
        if nor:
            wp = f'<w:rFonts w:ascii="{fonte}" w:hAnsi="{fonte}" w:cs="{fonte}"/>'
        if self.tam:
            wp += f'<w:sz w:val="{int(self.tam*2)}"/>'
        wp = f"<w:rPr>{wp}</w:rPr>" if wp else ""
        return f'<m:r>{rp}{wp}<m:t xml:space="preserve">{escape(txt)}</m:t></m:r>'

    def e(self, x, tag="m:e"):
        return f"<{tag}>{x}</{tag}>"

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        v = self.t[self.i]; self.i += 1; return v

    def group(self):
        """lê {...} ou um único átomo"""
        if self.peek() == "{":
            self.next(); x = self.seq(fim="}"); self.next(); return x
        a = self.atom()
        return self.run(a[0]) if isinstance(a, tuple) else a

    # ---------- sequência ----------
    def seq(self, fim=None, corpo_soma=False):
        out = []; buf = ""; prof = 0
        def flush():
            nonlocal buf
            if buf:
                out.append(self.run(buf)); buf = ""
        while self.i < len(self.t):
            t = self.peek()
            if fim == "}" and t == "}":
                break
            if t in ("\\right", "\\\\") or (fim == "linha" and t == "\\\\"):
                break
            if corpo_soma:
                if t in ("[", "("): prof += 1
                elif t in ("]", ")"): prof -= 1
            if corpo_soma and prof <= 0 and (t in ("+", "-", "=", "\\quad", "\\qquad", "\\\\", "\\right", "}", "\\le", "\\ge") ):
                break
            a = self.atom_pos()
            if isinstance(a, tuple):  # caractere simples sem pós-fixos
                buf += a[0]
            else:
                flush(); out.append(a)
        flush()
        return "".join(out)

    def linhas(self):
        rows = [self.seq()]
        while self.peek() == "\\\\":
            self.next(); rows.append(self.seq())
        return rows

    # ---------- átomo com ^ _ ' ----------
    def atom_pos(self):
        base = self.atom()
        sub = sup = None
        while self.peek() in ("_", "^", "'"):
            op = self.next()
            if op == "'":
                sup = (sup or "") + self.run("′"); continue
            arg = self.group()
            if op == "_":
                sub = arg
            else:
                sup = (sup or "") + arg
        if sub is None and sup is None:
            return base
        if isinstance(base, tuple):
            base = self.run(base[0])
        if getattr(self, "_nary", None):
            self._nary = None
        if sub is not None and sup is not None:
            return f"<m:sSubSup>{self.e(base)}{self.e(sub,'m:sub')}{self.e(sup,'m:sup')}</m:sSubSup>"
        if sub is not None:
            return f"<m:sSub>{self.e(base)}{self.e(sub,'m:sub')}</m:sSub>"
        return f"<m:sSup>{self.e(base)}{self.e(sup,'m:sup')}</m:sSup>"

    def atom(self):
        t = self.next()
        if t == "{":
            x = self.seq(fim="}"); self.next(); return x
        if t[0] != "\\":
            return ("−" if t == "-" else t,)
        n = t[1:]
        if n in SIM:
            return (SIM[n],)
        if n in ESP:
            return self.run(ESP[n], nor=True) if ESP[n].strip(" ") != "" or n == " " else ("",)
        if n == "mathcal":
            g = self.group(); return (SIM.get("mathcal{L}", "ℒ"),)
        if n in ("{", "}"):
            return (n,)
        if n == "frac":
            a = self.group(); b = self.group()
            return f"<m:f>{self.e(a,'m:num')}{self.e(b,'m:den')}</m:f>"
        if n == "sqrt":
            a = self.group()
            return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/>{self.e(a)}</m:rad>'
        if n in ("hat", "tilde", "bar", "overrightarrow", "overleftarrow"):
            a = self.group()
            if n == "bar":
                return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr>{self.e(a)}</m:bar>'
            chr_ = {"hat": "\u0302", "tilde": "\u0303", "overrightarrow": "\u20d7", "overleftarrow": "\u20d6"}[n]
            return f'<m:acc><m:accPr><m:chr m:val="{chr_}"/></m:accPr>{self.e(a)}</m:acc>'
        if n in ("text", "mathrm"):
            self.next(); s = self.next()[1:]; self.next()
            return self.run(s, nor=(n == "text"), sty=("p" if n == "mathrm" else None))
        if n == "textsp":  # espaço literal dentro de \text
            return (" ",)
        if n == "sum":
            sub = sup = None
            while self.peek() in ("_", "^"):
                op = self.next(); g = self.group()
                if op == "_": sub = g
                else: sup = g
            corpo = self.seq(corpo_soma=True)
            ph = ""
            if sub is None: ph += '<m:subHide m:val="1"/>'
            if sup is None: ph += '<m:supHide m:val="1"/>'
            loc = '<m:limLoc m:val="undOvr"/>'
            return (f'<m:nary><m:naryPr><m:chr m:val="∑"/>{loc}{ph}</m:naryPr>'
                    f'{self.e(sub or "", "m:sub")}{self.e(sup or "", "m:sup")}{self.e(corpo)}</m:nary>')
        if n in ("min", "max", "log", "exp", "tanh", "mathrm_"):
            r = self.run(n, sty="p")
            if n in ("min", "max") and self.peek() == "_":
                self.next(); lim = self.group()
                return f"<m:limLow>{self.e(r)}{self.e(lim,'m:lim')}</m:limLow>"
            return r
        if n == "left":
            d = self.delim_tok(); corpo = self.seq(); 
            assert self.next() == "\\right"; d2 = self.delim_tok()
            return (f'<m:d><m:dPr><m:begChr m:val="{d}"/><m:endChr m:val="{d2}"/></m:dPr>{self.e(corpo)}</m:d>')
        if n == "lVert" or n == "rVert":
            return ("‖",)
        raise ValueError("comando LaTeX não suportado: " + t)

    def delim_tok(self):
        t = self.next()
        if t in DELIM:
            return DELIM[t]
        raise ValueError("delimitador: " + t)


def _wrap(corpo):
    return corpo


def para_omath(latex, tam=None):
    """Devolve (xml_oMath) — uma equação; \\\\ separa linhas empilhadas."""
    p = P(latex, tam); rows = p.linhas()
    if len(rows) == 1:
        inner = rows[0]
    else:
        inner = "<m:eqArr>" + "".join(f"<m:e>{r}</m:e>" for r in rows) + "</m:eqArr>"
    return f"<m:oMath {NS}>{inner}</m:oMath>"


def elemento(latex, tam=None, display=False):
    xml = para_omath(latex, tam)
    el = etree.fromstring(xml)
    if display:
        mp = etree.fromstring(f'<m:oMathPara {NS}><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr></m:oMathPara>')
        mp.append(el); return mp
    return el


if __name__ == "__main__":
    import sys
    print(para_omath(sys.argv[1]))
