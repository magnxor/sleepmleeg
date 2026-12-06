#!/usr/bin/env python3
"""Monta monografia_rascunho_v3.docx a partir dos .md desta pasta (ABNT NBR 14724 / guia UFMA)."""
import json, re, sys
from pathlib import Path
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from omml import elemento

AQUI = Path(__file__).resolve().parent
SAIDA = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI.parent / "monografia_rascunho_v3.docx"
PAGINAS = json.loads((AQUI / "paginas.json").read_text()) if (AQUI / "paginas.json").exists() else {}
FONTE = "Arial"
TITULO = "APLICAÇÃO DE MÉTODOS DE APRENDIZADO DE MÁQUINA NA CLASSIFICAÇÃO DE ESTADOS DE SONO USANDO SINAIS DE EEG"
AUTOR = "MATTHEUS MAGNO SANTOS CUNHA"
MARCAS = ("[REVISAR", "[AGUARDANDO", "[AWAITING", "[CONFERIR", "[INSERIR", "[DECIDIR", "[CONCLUSÃO PARCIAL", "[PREENCHER")

doc = Document()
st = doc.styles["Normal"]
st.font.name = FONTE; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONTE)
pf = st.paragraph_format
pf.line_spacing = 1.5; pf.space_before = Pt(0); pf.space_after = Pt(0)

for nome, tam, neg, maius in (("Heading 1", 12, True, True), ("Heading 2", 12, True, False), ("Heading 3", 12, False, False)):
    h = doc.styles[nome]
    h.font.name = FONTE; h.font.size = Pt(tam); h.font.bold = neg; h.font.italic = False
    h.font.all_caps = maius
    h.font.color.rgb = None
    rpr = h.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONTE)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    hp = h.paragraph_format
    hp.line_spacing = 1.5; hp.space_before = Pt(18 if nome != "Heading 1" else 0); hp.space_after = Pt(18)
    hp.keep_with_next = True; hp.first_line_indent = Cm(0); hp.alignment = WD_ALIGN_PARAGRAPH.LEFT

# v3.1: Arial em todos os estilos e nos padrões do documento (remove as fontes de tema, que davam Calibri/Cambria)
def forca_arial(rpr):
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for a in list(rf.attrib):
        del rf.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONTE)
for estilo in doc.styles.element.findall(qn("w:style")):
    forca_arial(estilo.get_or_add_rPr() if hasattr(estilo, "get_or_add_rPr") else estilo.find(qn("w:rPr")) if estilo.find(qn("w:rPr")) is not None else estilo.makeelement(qn("w:rPr"), {}))
dd = doc.styles.element.find(qn("w:docDefaults"))
if dd is not None:
    r = dd.find(qn("w:rPrDefault"))
    if r is not None and r.find(qn("w:rPr")) is not None:
        forca_arial(r.find(qn("w:rPr")))

sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin = sec.left_margin = Cm(3)
sec.bottom_margin = sec.right_margin = Cm(2)


def pg_start(section, n):
    pg = section._sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType"); section._sectPr.append(pg)
    pg.set(qn("w:start"), str(n))


def nova_secao(inicio=None):
    s = doc.add_section(WD_SECTION.NEW_PAGE)
    s.header.is_linked_to_previous = False
    pg = s._sectPr.find(qn("w:pgNumType"))
    if pg is not None:
        s._sectPr.remove(pg)
    if inicio is not None:
        pg_start(s, inicio)
    return s


def runs(p, texto, tam=None, negrito=False):
    """Escreve texto com **negrito**, matemática inline $...$ (OMML) e marcadores [..] destacados em amarelo."""
    for seg in re.split(r"(\$[^$]+\$)", texto):
        if not seg:
            continue
        if seg.startswith("$") and seg.endswith("$") and len(seg) > 2:
            p._p.append(elemento(seg[1:-1], tam=tam or 12)); continue
        seg = seg.replace(" ± ", "\u00a0±\u00a0")
        seg = re.sub(r"(\d) %", "\\1\u00a0%", seg)
        seg = re.sub(r"(\S) = ([−\-+<]?\d)", "\\1\u00a0=\u00a0\\2", seg)
        seg = re.sub(r"(\S) ([<>≤≥≈]) ([−\-+]?\d)", "\\1\u00a0\\2\u00a0\\3", seg)
        seg = re.sub(r"\[([-−]?[\d.,]+); ([-−]?[\d.,]+)\]", lambda m: f"[{m.group(1)};\u00a0{m.group(2)}]", seg)
        _runs_texto(p, seg, tam, negrito)
    return p


def _runs_texto(p, texto, tam=None, negrito=False):
    partes = re.split(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|\[[^\]]+\]|\^\{[^}]+\})", texto)
    for pt in partes:
        if not pt:
            continue
        if pt.startswith("**") and pt.endswith("**"):
            r = p.add_run(pt[2:-2]); r.bold = True
        elif pt.startswith("^{") and pt.endswith("}"):
            r = p.add_run(pt[2:-1]); r.font.superscript = True; r.bold = negrito
        elif pt.startswith("*") and pt.endswith("*") and len(pt) > 2:
            r = p.add_run(pt[1:-1]); r.italic = True; r.bold = negrito
        else:
            for r in add_runs_nbh(p, pt):
                r.bold = negrito
                if pt.startswith(MARCAS):
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW; r.bold = True
                if tam:
                    r.font.size = Pt(tam)
            continue
        if tam:
            r.font.size = Pt(tam)
    return p


def par(texto="", alin=WD_ALIGN_PARAGRAPH.JUSTIFY, recuo=True, tam=None, negrito=False, esp=1.5, antes=0, depois=0):
    p = doc.add_paragraph()
    _aplica_quebra(p)
    p.alignment = alin
    f = p.paragraph_format
    f.first_line_indent = Cm(1.25) if recuo else Cm(0)
    f.line_spacing = esp; f.space_before = Pt(antes); f.space_after = Pt(depois)
    runs(p, texto, tam, negrito)
    return p


QUEBRA = [False]


def quebra():
    """v3.3: marca quebra de página no próximo parágrafo (evita página em branco quando a anterior termina cheia)."""
    QUEBRA[0] = True


def _aplica_quebra(p):
    if QUEBRA[0]:
        p.paragraph_format.page_break_before = True
        QUEBRA[0] = False


def add_runs_nbh(p, txt):
    """Adiciona texto; o hífen de 'Fpz-Cz' vira hífen não separável (w:noBreakHyphen)."""
    rs = []
    partes = txt.split("Fpz-Cz")
    for k, pt in enumerate(partes):
        if pt:
            rs.append(p.add_run(pt))
        if k < len(partes) - 1:
            r = p.add_run("Fpz"); rs.append(r)
            r2 = p.add_run(); r2._r.append(OxmlElement("w:noBreakHyphen")); rs.append(r2)
            rs.append(p.add_run("Cz"))
    return rs


def titulo_sem_indicativo(t):
    p = par(t, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True, depois=18)
    p.paragraph_format.keep_with_next = True
    return p


def campo_pagina(section):
    hp = section.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run(); r.font.size = Pt(10)
    for tag, txt in (("begin", None), (None, "PAGE"), ("separate", None), (None, None), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); r._r.append(e)
        elif txt:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
        else:
            t = OxmlElement("w:t"); t.text = "1"; r._r.append(t)


def bordas(cel, **lados):
    tcPr = cel._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for lado in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{lado}")
        if lados.get(lado):
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:color"), "000000")
        else:
            e.set(qn("w:val"), "nil")
        b.append(e)


def legenda(texto):
    p = par(texto, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, tam=10, esp=1.0, antes=12, depois=3)
    p.paragraph_format.keep_with_next = True


def fonte_ilustr(texto):
    p = par(texto, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, tam=10, esp=1.0, antes=3, depois=12)
    p.paragraph_format.keep_together = True


def tabela(cab, fonte, linhas, quadro):
    m_l = re.search(r"\s*\{larg=([\d.;]+)\}", fonte)
    larg_man = [float(x) for x in m_l.group(1).split(";")] if m_l else None
    fonte = re.sub(r"\s*\{larg=[\d.;]+\}", "", fonte)
    legenda(cab)
    t = doc.add_table(rows=len(linhas), cols=len(linhas[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # v3: larguras proporcionais ao conteúdo (antes todas as colunas tinham a mesma largura)
    nc = len(linhas[0])
    from PIL import ImageFont
    tam_t = 8 if nc >= 8 else 10
    fr = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 100)
    fb = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 100)
    cm_de = lambda palavra, f: f.getlength(palavra) / 100 * tam_t / 28.35
    wmin, desej = [], []
    for j in range(nc):
        cel = [l[j].strip() for l in linhas if j < len(l)]
        junta = lambda c: re.sub(r" ([<>≤≥≈=]) ([−\-+]?\d)", "\u00a0\\1\u00a0\\2", c.replace(" ± ", "\u00a0±\u00a0").replace(" %", "\u00a0%"))  # v3.3: mesmos nbsp de runs()
        wm = max((cm_de(w2[:17] if '/' not in w else w2[:11], fb if k == 0 else fr) for k, c in enumerate(cel) for w in junta(c).split(" ") if w for w2 in w.split('/')), default=1) + 0.4
        wmin.append(wm)
        desej.append(max((len(c) for c in cel[1:]), default=4))
    num = re.compile(r"^[\s\d.,%±−+\-–()\[\];<>=ab]*$")
    texto_col = [sum(1 for l in linhas[1:] if j < len(l) and not (num.match(l[j].strip()) or re.fullmatch(r"\d+ de \d+", l[j].strip()))) > (len(linhas) - 1) / 2 for j in range(nc)]
    larg_total = 16.0
    sobra = max(larg_total - sum(wmin), 0)
    larg = [wm + sobra * min(d, 30) / sum(min(x, 30) for x in desej) for wm, d in zip(wmin, desej)]
    if sum(larg) > larg_total:
        larg = [x * larg_total / sum(larg) for x in larg]
    if larg_man:
        assert len(larg_man) == nc, (cab, larg_man)
        larg = larg_man
        for j in range(nc):
            if larg[j] < wmin[j] - 0.02:
                print(f"AVISO larg: {cab[:40]!r} col {j} = {larg[j]} < mínimo {wmin[j]:.2f}", file=sys.stderr)
    peso = larg
    if '--dbg' in sys.argv: print([round(x,2) for x in wmin], [round(x,2) for x in larg])
    t.autofit = False
    for j in range(nc):  # v3.3: larguras proporcionais em todas as tabelas
        wj = Cm(larg[j])
        t.columns[j].width = wj
        for c in t.columns[j].cells:
            c.width = wj
    for i, lin in enumerate(linhas):
        for j, val in enumerate(lin):
            c = t.cell(i, j); c.text = ""
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (texto_col[j] and i > 0) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0; p.paragraph_format.first_line_indent = Cm(0)
            runs(p, val.strip(), tam=(8 if len(linhas[0]) >= 8 else 10), negrito=(i == 0))
            p.paragraph_format.keep_with_next = True  # v3: tabela (e a fonte) não se partem entre páginas
            if quadro:
                bordas(c, top=1, bottom=1, left=1, right=1)
            else:
                bordas(c, top=(i <= 1), bottom=(i == 0 or i == len(linhas) - 1))
    fonte_ilustr(fonte)


eq_n = [0]


def equacao(txt):
    """Equação OMML centralizada, numeração (n) à direita (ABNT): tabela sem bordas de 3 colunas."""
    eq_n[0] += 1
    t = doc.add_table(rows=1, cols=3)
    t.autofit = False; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = t._tbl.tblPr
    larg = (Cm(1.5), Cm(13.0), Cm(1.5))
    row = t.rows[0]
    trPr = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trPr.append(cs)
    for c, w in zip(row.cells, larg):
        c.width = w
        tcPr = c._tc.get_or_add_tcPr()
        va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcPr.append(va)
    for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), larg):
        g.set(qn("w:w"), str(int(w.twips)))
    for c in row.cells:
        p = c.paragraphs[0]; f = p.paragraph_format
        f.first_line_indent = Cm(0); f.line_spacing = 1.0; f.space_before = Pt(6); f.space_after = Pt(6)
        f.keep_with_next = True
    pm = row.cells[1].paragraphs[0]; pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pm._p.append(elemento(txt, tam=12, display=False))
    pn = row.cells[2].paragraphs[0]; pn.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    pn.add_run(f"({eq_n[0]})")


def linha_lista(titulo, chave, nivel=0, negrito=False, caps=False):
    p = doc.add_paragraph(); f = p.paragraph_format
    f.first_line_indent = Cm(0); f.left_indent = Cm(0)
    f.tab_stops.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    for r in add_runs_nbh(p, titulo.upper() if caps else titulo): r.bold = negrito
    p.add_run("\t" + str(PAGINAS.get(chave, "00")))


def bloco_md(arquivo):
    linhas = (AQUI / arquivo).read_text(encoding="utf-8").split("\n")
    alinea = 0
    i = 0
    primeiro_cap = True
    while i < len(linhas):
        ln = linhas[i].rstrip()
        if not ln:
            alinea = 0; i += 1; continue
        if ln.startswith("# "):
            if not primeiro_cap or arquivo != "texto_cap1_2.md":
                quebra()
            primeiro_cap = False
            _aplica_quebra(doc.add_heading(ln[2:], level=1))
        elif ln.startswith("## "):
            doc.add_heading(ln[3:], level=2)
        elif ln.startswith("### "):
            doc.add_heading(ln[4:], level=3)
        elif ln.startswith("[EQ] "):
            equacao(ln[5:])
        elif ln.startswith("[MARCA] "):
            par(ln[8:], recuo=False, antes=6, depois=6)
        elif ln.startswith("[FIG] "):
            cam, cap, fon = [x.strip() for x in ln[6:].split("|")]
            p = par(cap, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, tam=10, esp=1.0, antes=12, depois=3)
            p.paragraph_format.keep_with_next = True; p.paragraph_format.keep_together = True
            p.add_run().add_break()
            larg = {"f01": 11, "f02": 8.5, "f07": 12, "f03": 14.5, "f09": 12, "f05": 12, "f04": 14}.get(Path(cam).name[:3], 15.5)
            p.add_run().add_picture(cam, width=Cm(larg))
            fonte_ilustr(fon)
        elif ln.startswith("[TAB] "):
            cap, fon = [x.strip() for x in ln[6:].split("|", 1)]
            rows = []
            i += 1
            while i < len(linhas) and linhas[i].strip():
                rows.append(linhas[i].split("|")); i += 1
            tabela(cap, fon, rows, quadro=cap.startswith("Quadro"))
            continue
        elif ln.startswith("- "):
            letra = "abcdefghijklmnop"[alinea]; alinea += 1
            p = par(f"{letra}) {ln[2:]}", recuo=False)
            p.paragraph_format.left_indent = Cm(1.25); p.paragraph_format.first_line_indent = Cm(-0.6)
        else:
            par(ln, recuo=not ln.startswith(("em que", "com ", "onde ")))
        i += 1


# ---------- CAPA ----------
for t in ("UNIVERSIDADE FEDERAL DO MARANHÃO", "CENTRO DE CIÊNCIAS EXATAS E TECNOLOGIA",
          "DEPARTAMENTO DE ENGENHARIA DE ELETRICIDADE", "CURSO DE ENGENHARIA ELÉTRICA"):
    par(t, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
for _ in range(5): par("", recuo=False)
par(AUTOR, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
for _ in range(6): par("", recuo=False)
par(TITULO, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
for _ in range(10): par("", recuo=False)
par("São Luís", WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
par("2026", WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)

NATUREZA = ("Monografia apresentada ao Curso de Engenharia Elétrica da Universidade Federal do Maranhão "
            "como requisito parcial para obtenção do grau de Bacharel em Engenharia Elétrica.")

# ---------- FOLHA DE ROSTO (pág. 1, não impressa) ----------
nova_secao(1)
par(AUTOR, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
for _ in range(8): par("", recuo=False)
par(TITULO, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
for _ in range(4): par("", recuo=False)
p = par(NATUREZA, recuo=False, esp=1.0); p.paragraph_format.left_indent = Cm(8)
par("", recuo=False)
p = par("Orientador: Prof. Dr. Allan Kardec Duailibe Barros Filho", recuo=False, esp=1.0); p.paragraph_format.left_indent = Cm(8)
for _ in range(9): par("", recuo=False)
par("São Luís", WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
par("2026", WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)

# ---------- VERSO: FICHA CATALOGRÁFICA ----------
nova_secao(1)
for _ in range(18): par("", recuo=False)
par("[PREENCHER: ficha catalográfica gerada pelo próprio autor no SIGAA (Portal do Discente > Biblioteca > Serviços ao Usuário). Imprimir no verso da folha de rosto; não conta na paginação.]",
    WD_ALIGN_PARAGRAPH.CENTER, recuo=False, tam=10, esp=1.0)
par("", recuo=False)

# ---------- FOLHA DE APROVAÇÃO (pág. 2) ----------
nova_secao(2)
par(AUTOR, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
par("", recuo=False)
par(TITULO, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
par("", recuo=False)
p = par(NATUREZA, recuo=False, esp=1.0); p.paragraph_format.left_indent = Cm(8)
par("", recuo=False)
par("Aprovada em: [PREENCHER: dia] de dezembro de 2026", recuo=False)
par("", recuo=False)
par("BANCA EXAMINADORA", WD_ALIGN_PARAGRAPH.CENTER, recuo=False, negrito=True)
for nome in ("Prof. Dr. Allan Kardec Duailibe Barros Filho (Orientador)\nUniversidade Federal do Maranhão",
             "[PREENCHER: membro da banca, DEEE/UFMA]\nUniversidade Federal do Maranhão",
             "[PREENCHER: membro da banca, DEEE/UFMA]\nUniversidade Federal do Maranhão"):
    par("", recuo=False); par("", recuo=False)
    par("_______________________________________________", WD_ALIGN_PARAGRAPH.CENTER, recuo=False, esp=1.0)
    for l in nome.split("\n"):
        par(l, WD_ALIGN_PARAGRAPH.CENTER, recuo=False, esp=1.0)

# ---------- RESUMO / ABSTRACT ----------
pre = (AQUI / "pretextual.md").read_text(encoding="utf-8")
for bloco in pre.split("@")[1:]:
    cab, corpo = bloco.split("\n", 1)
    quebra()
    titulo_sem_indicativo(cab.strip())
    for ln in [x for x in corpo.strip().split("\n") if x.strip()]:
        if ln.startswith(("Palavras-chave", "Keywords")):
            k, v = ln.split(":", 1)
            p = par("", recuo=False, esp=1.0, antes=12); r = p.add_run(k + ":"); r.bold = True; p.add_run(v)
        elif ln.startswith("["):
            par(ln, recuo=False, esp=1.0, depois=6)
        else:
            par(ln, recuo=False, esp=1.0)

# ---------- LISTAS ----------
quebra(); titulo_sem_indicativo("LISTA DE ILUSTRAÇÕES")
ilus = []
tabs = []
for arq in ("texto_cap1_2.md", "texto_cap3_5.md"):
    for ln in (AQUI / arq).read_text(encoding="utf-8").split("\n"):
        if ln.startswith("[FIG] "):
            ilus.append(ln.split("|")[1].strip())
        elif ln.startswith("[TAB] "):
            c = ln[6:].split("|")[0].strip()
            (ilus if c.startswith("Quadro") else tabs).append(c)
for c in ilus:
    linha_lista(c, c.split(" –")[0])
quebra(); titulo_sem_indicativo("LISTA DE TABELAS")
for c in tabs:
    linha_lista(c, c.split(" –")[0])

quebra(); titulo_sem_indicativo("LISTA DE ABREVIATURAS E SIGLAS")
SIGLAS = [("AASM", "American Academy of Sleep Medicine"), ("BiLSTM", "LSTM bidirecional"),
          ("CNN", "Rede neural convolucional (Convolutional Neural Network)"), ("EEG", "Eletroencefalograma"),
          ("EMG", "Eletromiograma"), ("EOG", "Eletro-oculograma"), ("FFT", "Transformada rápida de Fourier (Fast Fourier Transform)"),
          ("FIR", "Resposta finita ao impulso (Finite Impulse Response)"), ("GPU", "Unidade de processamento gráfico (Graphics Processing Unit)"), ("IC95%", "Intervalo de confiança de 95 %"), ("ReLU", "Unidade linear retificada (Rectified Linear Unit)"),
          ("LSTM", "Memória de longo e curto prazo (Long Short-Term Memory)"), ("N1, N2, N3", "Estágios 1, 2 e 3 do sono não REM (AASM)"),
          ("PSD", "Densidade espectral de potência (Power Spectral Density)"), ("RBF", "Função de base radial (Radial Basis Function)"),
          ("REM", "Movimentos oculares rápidos (Rapid Eye Movement)"), ("RF", "Random Forest"),
          ("SVM", "Máquina de vetores de suporte (Support Vector Machine)"), ("UFMA", "Universidade Federal do Maranhão"), ("W", "Vigília (Wake)")]
for s, d in SIGLAS:
    p = par("", recuo=False); p.paragraph_format.tab_stops.add_tab_stop(Cm(3))
    r = p.add_run(s); p.add_run("\t" + d)

quebra(); titulo_sem_indicativo("SUMÁRIO")
for arq in ("texto_cap1_2.md", "texto_cap3_5.md"):
    for ln in (AQUI / arq).read_text(encoding="utf-8").split("\n"):
        m = re.match(r"^(#{1,3}) (.+)$", ln)
        if m:
            n = len(m.group(1)); t = m.group(2)
            linha_lista(t, t, negrito=(n <= 2), caps=(n == 1))
linha_lista("REFERÊNCIAS", "REFERÊNCIAS", negrito=True)
linha_lista("APÊNDICE A – TRECHO PRINCIPAL DO CÓDIGO", "APÊNDICE A", negrito=True)

# ---------- TEXTUAIS (numeração visível) ----------
s = nova_secao()
campo_pagina(s)
bloco_md("texto_cap1_2.md")
bloco_md("texto_cap3_5.md")

quebra()
titulo_sem_indicativo("REFERÊNCIAS")
for ln in (AQUI / "referencias.md").read_text(encoding="utf-8").split("\n"):
    if ln.strip():
        p = par(ln.strip(), WD_ALIGN_PARAGRAPH.LEFT, recuo=False, esp=1.0, depois=12)

# ---------- APÊNDICE ----------
ap = (AQUI / "apendice.md").read_text(encoding="utf-8").split("\n")
codigo = False
for ln in ap:
    if ln.startswith("@"):
        quebra(); titulo_sem_indicativo(ln[1:].strip()); continue
    if ln.startswith("```"):
        codigo = not codigo; continue
    if codigo:
        p = doc.add_paragraph(); f = p.paragraph_format
        f.left_indent = Cm(0.8); f.first_line_indent = Cm(-0.8); f.line_spacing = 1.0; f.space_after = Pt(0)
        f.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(ln if ln else " "); r.font.name = "Courier New"; r.font.size = Pt(8)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
    elif ln.startswith("A."):
        p = par(ln, WD_ALIGN_PARAGRAPH.LEFT, recuo=False, negrito=True, antes=12, depois=6)
    elif ln.strip():
        par(ln, WD_ALIGN_PARAGRAPH.LEFT if "http" in ln else WD_ALIGN_PARAGRAPH.JUSTIFY, recuo=(not ln.startswith("[")), depois=6)

doc.core_properties.title = "Aplicação de métodos de aprendizado de máquina na classificação de estados de sono usando sinais de EEG (rascunho v3.7)"
doc.core_properties.author = "Mattheus Magno Santos Cunha"
doc.save(SAIDA)
print("salvo:", SAIDA)
