#!/usr/bin/env python3
"""Varredura dos números da monografia contra resultados/.
Não inventa valor: só compara o texto com os arquivos de resultado.
Saída: resultados/v371/varredura_numeros.json e um relatório em stdout.
"""
from __future__ import annotations
import csv, json, math, re
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parent.parent
RES, TXT = R / "resultados", R / "monografia" / "trabalho_v3"
OUT = RES / "v371"
OUT.mkdir(exist_ok=True)

def br(x, n):
    s = f"{x:.{n}f}".replace(".", ",")
    return s

def variants(x):
    """Representações que o texto costuma usar."""
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return set()
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return set()
    out = set()
    if abs(x - round(x)) < 1e-12 and abs(x) >= 1:
        out.add(str(int(round(x))))
        # thousands with dot
        if abs(x) >= 1000:
            out.add(f"{int(round(x)):,}".replace(",", "."))
    # decimal forms
    for n in (2, 3, 4, 5):
        out.add(br(x, n))
        out.add(f"{x:.{n}f}")
    # percent with 1 decimal if in 0-1 range and used as percent
    if 0 < abs(x) <= 1:
        out.add(br(x * 100, 1) + " %")
        out.add(br(x * 100, 1) + "%")
        out.add(br(x * 100, 0) + " %")
    return out

# ---------- catalog from result files ----------
catalog = []  # list of {valor, fonte, chave}

def add(val, fonte, chave):
    if isinstance(val, bool) or val is None:
        return
    if isinstance(val, (int, float)):
        catalog.append({"valor": float(val), "fonte": fonte, "chave": chave})

def walk(obj, fonte, pre=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, fonte, f"{pre}.{k}" if pre else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            walk(v, fonte, f"{pre}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        add(obj, fonte, pre)

# JSON
for p in RES.rglob("*.json"):
    rel = str(p.relative_to(RES))
    if any(s in rel for s in ("kaggle/seed", "dois_resolucao")):
        continue
    if p.stat().st_size > 5_000_000:
        continue
    try:
        walk(json.loads(p.read_text()), rel)
    except Exception:
        pass

# CSV numeric columns
for p in RES.rglob("*.csv"):
    rel = str(p.relative_to(RES))
    if p.stat().st_size > 2_000_000:
        continue
    try:
        rows = list(csv.DictReader(p.open()))
    except Exception:
        continue
    for i, row in enumerate(rows):
        for k, v in row.items():
            if v is None or v == "":
                continue
            s = v.strip().replace(",", ".")
            # skip intervals like 0.7747 ± 0.0261 later
            m = re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s)
            if m:
                add(float(s), rel, f"[{i}].{k}")

# index by rounded forms
by_token = defaultdict(list)
for item in catalog:
    for tok in variants(item["valor"]):
        by_token[tok].append(item)

print(f"catálogo: {len(catalog)} valores de arquivos de resultado")

# ---------- parse monograph tables ----------
md = "\n".join((TXT / f).read_text() for f in ("texto_cap1_2.md", "texto_cap3_5.md", "apendice.md", "pretextual.md"))

# Our experimental tables (not literature)
# We'll compare specific known tables against sources.

def parse_tab_rows(block):
    rows = []
    for ln in block.strip().splitlines():
        if ln.startswith("[TAB]") or ln.startswith("Modelo") or ln.startswith("Métrica") or ln.startswith("Comparação") or ln.startswith("Trabalho") or ln.startswith("Dobra") or "Fonte:" in ln:
            continue
        if "|" in ln:
            rows.append([c.strip() for c in ln.split("|")])
    return rows

def num(s):
    s = s.strip().replace(" ", "")
    s = s.replace("×10⁻", "e-").replace("×10-", "e-")
    s = s.replace(".", "").replace(",", ".") if s.count(",") == 1 and s.count(".") > 1 else s.replace(",", ".")
    # scientific already
    s = re.sub(r"×10\^?[-−]?(\d+)", r"e-\1", s)
    s = s.replace("−", "-")
    s = re.sub(r"^[<≤≥>]", "", s)
    try:
        return float(s)
    except Exception:
        return None

# Map table 4,5,7,9,12,16,17 from markdown vs CSVs
checks = []

def close(a, b, nd=3):
    if a is None or b is None:
        return False
    return abs(a - b) <= 0.5 * 10 ** (-nd) + 1e-12

# --- Table 4 RF Sleep-EDF-20 (3 decimals) ---
src = list(csv.DictReader(open(RES / "semana1/metricas_resumo.csv")))
# Table in md
t35 = (TXT / "texto_cap3_5.md").read_text()

def table_after(md, title_prefix):
    i = md.find("[TAB] " + title_prefix) if not title_prefix.startswith("[TAB]") else md.find(title_prefix)
    if i < 0:
        return None
    rest = md[i:]
    # take until blank line after rows or next ## or [FIG] or [TAB]
    lines = []
    started = False
    for ln in rest.splitlines():
        if ln.startswith("[TAB]"):
            started = True
            continue
        if not started:
            continue
        if ln.startswith("[") or ln.startswith("##") or (started and lines and not ln.strip()):
            break
        if ln.strip():
            lines.append(ln)
    return lines

def parse_named(lines):
    header = None
    rows = []
    for ln in lines:
        parts = [c.strip() for c in ln.split("|")]
        if header is None:
            header = parts
            continue
        rows.append(dict(zip(header, parts)))
    return header, rows

# Helper to compare a markdown table identified by [TAB] title against a list of dicts with keys
comparacoes = []

def cmp_metric_row(tabela, modelo_txt, modelo_src, row_txt, src, decimals, campos):
    for campo, chave in campos:
        if campo not in row_txt:
            comparacoes.append({"tabela": tabela, "modelo": modelo_txt, "campo": campo, "status": "campo ausente no texto"})
            continue
        a = num(row_txt[campo])
        b = float(src[chave])
        ok = close(a, b, decimals)
        comparacoes.append({
            "tabela": tabela, "modelo": modelo_txt, "campo": campo,
            "texto": row_txt[campo], "arquivo": b, "arredondado": br(b, decimals),
            "status": "ok" if ok else "DIVERGE",
        })

# Table 4
lines = table_after(t35, "Tabela 4 –")
h, rows = parse_named(lines)
rf = {r["modelo"]: r for r in src}
# Modelo names: 'RF baseline (19)', 'RF + contexto (95)'
# CSV rounded already to 4 decimals in file; text uses 3
map4 = {
    "RF baseline (19)": "RF_baseline",
    "RF + contexto (95)": "RF_contexto_pm2",
}
campos = [("Acurácia","acuracia"),("F1-macro","f1_macro"),("κ","kappa"),("F1 W","f1_W"),("F1 N1","f1_N1"),("F1 N2","f1_N2"),("F1 N3","f1_N3"),("F1 REM","f1_REM")]
byname = {r[h[0]]: r for r in rows}
for nome, key in map4.items():
    srcrow = next(r for r in src if r["modelo"]==key)
    cmp_metric_row("Tabela 4", nome, key, byname[nome], srcrow, 3, campos)

# Table 5 SVMs
src5 = list(csv.DictReader(open(RES / "semana2/metricas_resumo.csv")))
lines = table_after(t35, "Tabela 5 –")
h, rows = parse_named(lines)
byname = {r[h[0]]: r for r in rows}
map5 = {
    "SVM linear (19)": "SVM_linear_baseline",
    "SVM RBF (19)": "SVM_RBF_baseline",
    "SVM linear + contexto (95)": "SVM_linear_contexto_pm2",
    "SVM RBF + contexto (95)": "SVM_RBF_contexto_pm2",
}
for nome, key in map5.items():
    srcrow = next(r for r in src5 if r["modelo"]==key)
    cmp_metric_row("Tabela 5", nome, key, byname[nome], srcrow, 3, campos)

# Table 7 networks — 3 decimals vs 4 in csv
src7 = list(csv.DictReader(open(RES / "semana2/kaggle/resultados_semana2/metricas_cnn_lstm.csv")))
lines = table_after(t35, "Tabela 7 –")
h, rows = parse_named(lines)
byname = {r[h[0]]: r for r in rows}
map7 = {"CNN por época": "CNN_epoca", "CNN+LSTM": "LSTM_seq_cnn"}
for nome, key in map7.items():
    srcrow = next(r for r in src7 if r["modelo"]==key)
    cmp_metric_row("Tabela 7", nome, key, byname[nome], srcrow, 3, campos)

# Table 9 — mix of 3 decimals
# RF and SVM from metricas, CNN from cnn csv
lines = table_after(t35, "Tabela 9 –")
h, rows = parse_named(lines)
byname = {r[h[0]]: r for r in rows}
# campos without all classes
campos9 = [("Acurácia","acuracia"),("F1-macro","f1_macro"),("κ","kappa"),("F1 N1","f1_N1")]
map9 = {
    "RF baseline": ("semana2/metricas_resumo.csv", "RF_baseline"),
    "RF + contexto": ("semana2/metricas_resumo.csv", "RF_contexto_pm2"),
    "SVM RBF baseline": ("semana2/metricas_resumo.csv", "SVM_RBF_baseline"),
    "SVM RBF + contexto": ("semana2/metricas_resumo.csv", "SVM_RBF_contexto_pm2"),
    "CNN por época": ("semana2/kaggle/resultados_semana2/metricas_cnn_lstm.csv", "CNN_epoca"),
    "CNN+LSTM": ("semana2/kaggle/resultados_semana2/metricas_cnn_lstm.csv", "LSTM_seq_cnn"),
}
for nome, (f, key) in map9.items():
    srcrows = list(csv.DictReader(open(RES / f)))
    srcrow = next(r for r in srcrows if r["modelo"]==key)
    cmp_metric_row("Tabela 9", nome, key, byname[nome], srcrow, 3, campos9)

# Table 12 Sleep-EDF-78 — 4 decimals
src12 = list(csv.DictReader(open(RES / "sleepedf78/tabela_modelos_sleepedf78.csv")))
lines = table_after(t35, "Tabela 12 –")
h, rows = parse_named(lines)
byname = {r[h[0]]: r for r in rows}
# need to see exact model names in the table
# I'll print if mismatch of keys
map12 = {
    "RF baseline": "RF_baseline",
    "RF + contexto ±2": "RF_contexto_pm2",
    "SVM RBF baseline": "SVM_RBF_baseline",
    "SVM RBF + contexto ±2": "SVM_RBF_contexto_pm2",
    "SVM linear baseline": "SVM_linear_baseline",
    "SVM linear + contexto ±2": "SVM_linear_contexto_pm2",
    "CNN por época (semente 42)": "CNN_s42",
    "CNN+LSTM (semente 42)": "CNN+LSTM_s42",
    "CNN+LSTM (semente 43)": "CNN+LSTM_s43",
    "CNN+LSTM (semente 44)": "CNN+LSTM_s44",
}
# discover actual names
# print('TAB12 keys', list(byname))
campos12 = [("Acurácia","acuracia"),("F1-macro","f1_macro"),("κ","kappa"),("F1 W","f1_W"),("F1 N1","f1_N1"),("F1 N2","f1_N2"),("F1 N3","f1_N3"),("F1 REM","f1_REM")]
for nome, key in map12.items():
    if nome not in byname:
        comparacoes.append({"tabela":"Tabela 12","modelo":nome,"status":"nome não encontrado no texto","presentes":list(byname)})
        continue
    srcrow = next((r for r in src12 if r["modelo"]==key), None)
    if not srcrow:
        comparacoes.append({"tabela":"Tabela 12","modelo":nome,"status":"modelo ausente no csv"})
        continue
    cmp_metric_row("Tabela 12", nome, key, byname[nome], srcrow, 4, campos12)

# Table 16 sensitivity 20 — 4 decimals
lines = table_after(t35, "Tabela 16 –")
h, rows = parse_named(lines)
# columns: Modelo, Contexto, Acurácia, F1-macro, κ, F1 N1
# I'll compare known json files
sens_map = {
    ("Random Forest", "±2"): (RES/"semana1/metricas_resumo.csv", "RF_contexto_pm2"),
    ("Random Forest", "±7"): (RES/"sensibilidade_contexto/global_RF_ctx7_base20.json", None),
    ("SVM linear", "±2"): (RES/"semana2/metricas_resumo.csv", "SVM_linear_contexto_pm2"),
    ("SVM linear", "±7"): (RES/"sensibilidade_contexto/global_SVM_linear_ctx7_base20.json", None),
    ("SVM RBF", "±2"): (RES/"semana2/metricas_resumo.csv", "SVM_RBF_contexto_pm2"),
    ("SVM RBF", "±7"): (RES/"sensibilidade_contexto/global_SVM_RBF_ctx7_base20.json", None),
    ("CNN+LSTM", "15 épocas"): (RES/"semana2/kaggle/resultados_semana2/metricas_cnn_lstm.csv", "LSTM_seq_cnn"),
}
# parse rows
header16 = [c.strip() for c in lines[0].split("|")]
for ln in lines[1:]:
    r = dict(zip(header16, [c.strip() for c in ln.split("|")]))
    key = (r.get("Modelo"), r.get("Contexto"))
    if key not in sens_map:
        comparacoes.append({"tabela":"Tabela 16","modelo":str(key),"status":"sem mapeamento"})
        continue
    path, modelo = sens_map[key]
    if path.suffix == ".json":
        srcrow = json.loads(path.read_text())
    else:
        srcrow = next(x for x in csv.DictReader(open(path)) if x["modelo"]==modelo)
    campos16 = [("Acurácia","acuracia"),("F1-macro","f1_macro"),("κ","kappa"),("F1 N1","f1_N1")]
    cmp_metric_row("Tabela 16", f"{key[0]} {key[1]}", str(key), r, srcrow, 4, campos16)

# Table 17 central window
j = json.loads((RES/"v35/janela_central.json").read_text())
lines = table_after(t35, "Tabela 17 –")
header17 = [c.strip() for c in lines[0].split("|")]
rows17 = [dict(zip(header17, [c.strip() for c in ln.split("|")])) for ln in lines[1:]]
# expected mapping
map17 = {
    "CNN+LSTM agregada (forma das demais tabelas)": j["agregada_todas"],
    "CNN+LSTM só a previsão central": j["central_todas"],
    "Random Forest ±7": json.loads((RES/"sensibilidade_contexto/global_RF_ctx7_base20.json").read_text()),
    "SVM linear ±7": json.loads((RES/"sensibilidade_contexto/global_SVM_linear_ctx7_base20.json").read_text()),
    "SVM RBF ±7": json.loads((RES/"sensibilidade_contexto/global_SVM_RBF_ctx7_base20.json").read_text()),
}
for r in rows17:
    nome = r[header17[0]]
    if nome not in map17:
        comparacoes.append({"tabela":"Tabela 17","modelo":nome,"status":"sem mapeamento"})
        continue
    cmp_metric_row("Tabela 17", nome, nome, r, map17[nome], 4, [("Acurácia","acuracia"),("F1-macro","f1_macro"),("κ","kappa"),("F1 N1","f1_N1")])

# Table 3 class distribution
src3 = list(csv.DictReader(open(RES/"semana1/distribuicao_classes.csv")))
# text table
lines = table_after(t35, "Tabela 3 –")
# may have Estágio | n | %
if lines:
    header3 = [c.strip() for c in lines[0].split("|")]
    for ln in lines[1:]:
        r = dict(zip(header3, [c.strip() for c in ln.split("|")]))
        # find n and percent columns
        # typical: Estágio | Épocas | Percentual
        est = r[header3[0]]
        if est in ("Total", "total"):
            continue
        srcrow = next((x for x in src3 if x["rotulo"]==est), None)
        if not srcrow:
            comparacoes.append({"tabela":"Tabela 3","modelo":est,"status":"classe não encontrada no csv"})
            continue
        # try each numeric col
        for col in header3[1:]:
            a = num(r[col].replace("%",""))
            # match n_epocas or percentual
            if "n_epocas" in srcrow and close(a, float(srcrow["n_epocas"]), 0):
                comparacoes.append({"tabela":"Tabela 3","modelo":est,"campo":col,"texto":r[col],"arquivo":float(srcrow["n_epocas"]),"status":"ok"})
            elif "percentual" in srcrow and (close(a, float(srcrow["percentual"]), 2) or close(a, float(srcrow["percentual"]), 1)):
                comparacoes.append({"tabela":"Tabela 3","modelo":est,"campo":col,"texto":r[col],"arquivo":float(srcrow["percentual"]),"status":"ok"})
            else:
                # don't flag if it's a label
                if a is not None:
                    comparacoes.append({"tabela":"Tabela 3","modelo":est,"campo":col,"texto":r[col],"status":"verificar","src":srcrow})

# Table 10 statistical tests Sleep-EDF-20
te = json.loads((RES/"estatistica/teste_estatistico.json").read_text())
# markdown table 10
lines = table_after(t35, "Tabela 10 –")
if lines:
    header10 = [c.strip() for c in lines[0].split("|")]
    metric_map = {"Acurácia":"acuracia","F1-macro":"f1_macro","κ de Cohen":"kappa","F1 do N1":"f1_N1"}
    for ln in lines[1:]:
        r = dict(zip(header10, [c.strip() for c in ln.split("|")]))
        met = r[header10[0]]
        key = metric_map.get(met)
        if not key:
            comparacoes.append({"tabela":"Tabela 10","modelo":met,"status":"métrica não mapeada"})
            continue
        d = te["por_dobra"][key]
        b = te["bootstrap_sujeito"][key]
        # diferença média nas dobras — text often 3 decimals
        pairs = [
            ("Diferença média nas dobras", d["media_dif"], 3),
            ("Wilcoxon (p)", d["wilcoxon_p"], 4 if d["wilcoxon_p"]>=0.1 else 4),
            ("t pareado (p)", d["t_p"], 3),
            ("Diferença global", b["dif_observada"], 3),
        ]
        for campo, srcv, nd in pairs:
            # find column loosely
            col = next((c for c in header10 if campo.split()[0].lower() in c.lower() or campo in c), None)
            if campo.startswith("Wilcoxon"):
                col = next((c for c in header10 if "Wilcoxon" in c), None)
            elif campo.startswith("t pareado"):
                col = next((c for c in header10 if "pareado" in c.lower() or c.startswith("t ")), None)
            elif campo.startswith("Diferença global"):
                col = next((c for c in header10 if "global" in c.lower()), None)
            elif campo.startswith("Diferença média"):
                col = next((c for c in header10 if "média" in c.lower() or "media" in c.lower() or "Diferença média" in c), None)
            if not col or col not in r:
                comparacoes.append({"tabela":"Tabela 10","modelo":met,"campo":campo,"status":"coluna não encontrada","header":header10})
                continue
            a = num(r[col])
            ok = close(a, srcv, nd) or close(a, srcv, 4)
            # p=0.625 vs 0,625; p=1.000 vs 1
            if campo.startswith("Wilcoxon") and a is not None:
                ok = close(a, srcv, 4) or close(a, srcv, 3)
            comparacoes.append({"tabela":"Tabela 10","modelo":met,"campo":campo,"texto":r[col],"arquivo":srcv,"status":"ok" if ok else "DIVERGE"})
        # IC
        col_ic = next((c for c in header10 if "IC" in c or "ic" in c), None)
        if col_ic:
            m = re.findall(r"[-−]?\d+,\d+", r[col_ic])
            if len(m)>=2:
                lo, hi = num(m[0]), num(m[1])
                ic = b["ic95"]
                ok = close(lo, ic[0], 3) and close(hi, ic[1], 3)
                comparacoes.append({"tabela":"Tabela 10","modelo":met,"campo":"IC95%","texto":r[col_ic],"arquivo":ic,"status":"ok" if ok else "DIVERGE"})

# counts / times / params / lacunas — specific claims
claims = []
def claim(label, texto_val, arquivo_val, nd=0, fonte=""):
    ok = close(texto_val, arquivo_val, nd) if texto_val is not None else False
    claims.append({"claim":label,"texto":texto_val,"arquivo":arquivo_val,"fonte":fonte,"status":"ok" if ok else "DIVERGE"})

# epoch counts
s1 = json.loads((RES/"semana1/resultados.json").read_text())
claim("Sleep-EDF-20 épocas", 42307, s1["n_epocas"], 0, "semana1/resultados.json")
claim("tempo RF script s", 66.1, s1["tempo_execucao_s"], 1, "semana1/resultados.json")
s2 = json.loads((RES/"semana2/resultados.json").read_text())
claim("tempo SVMs s", 290.9, s2["tempo_execucao_s"], 1, "semana2/resultados.json")
d78 = json.loads((RES/"sleepedf78/dados_sleepedf78.json").read_text())
claim("Sleep-EDF-78 épocas", 195462, d78["n_epocas"], 0, "dados_sleepedf78.json")
claim("Sleep-EDF-78 noites", 153, d78["n_noites"], 0, "dados_sleepedf78.json")
claim("Sleep-EDF-78 sujeitos", 78, d78["n_sujeitos"], 0, "dados_sleepedf78.json")
for k,v in d78["epocas_por_classe"].items():
    claim(f"78 épocas {k}", v, v, 0, "dados_sleepedf78.json")  # filled later from text
# filter
fir = json.loads((RES/"v36/filtro_fir.json").read_text())
claim("FIR amostras", 1101, fir["comprimento_amostras"], 0, "filtro_fir.json")
claim("FIR duração s", 11.01, fir["duracao_s"], 2, "filtro_fir.json")
# lacunas
lac = json.loads((RES/"v36/conta_lacunas.json").read_text())
# list of two bases
for item in lac:
    if item["base"]=="Sleep-EDF-20":
        claim("lacunas 20 movimento", 61, item["descartadas_interior"]["movimento"], 0, "conta_lacunas.json")
        claim("lacunas 20 trechos", 57, item["trechos"], 0, "conta_lacunas.json")
    else:
        claim("lacunas 78 movimento", 128, item["descartadas_interior"]["movimento"], 0, "conta_lacunas.json")
        claim("lacunas 78 sem pontuação", 160, item["descartadas_interior"]["sem_pontuacao"], 0, "conta_lacunas.json")
        claim("lacunas 78 trechos", 140, item["trechos"], 0, "conta_lacunas.json")
sensl = json.loads((RES/"v36/sensibilidade_lacunas.json").read_text())
claim("previsões afetadas ±14", 1514, sensl["n_afetadas_pm14"], 0, "sensibilidade_lacunas.json")
claim("fração afetadas", 0.0358, sensl["fracao_afetadas_pm14"], 4, "sensibilidade_lacunas.json")
# params
par = json.loads((RES/"v371/conta_parametros.json").read_text())
claim("CNN params", 299845, par["cnn_total"], 0, "conta_parametros.json")
claim("CNN sem cls", 299200, par["cnn_sem_classificador"], 0, "conta_parametros.json")
claim("LSTM params", 660741, par["lstm_total"], 0, "conta_parametros.json")
claim("efetivo CNN+LSTM", 959941, par["efetivo_inferencia_cnn_sem_cls_mais_lstm"], 0, "conta_parametros.json")
# times CNN from kaggle json
cnnj = json.loads((RES/"semana2/kaggle/resultados_semana2/resultados_cnn_lstm.json").read_text())
if "tempos_s" in cnnj:
    claim("tempos_s registro", None, cnnj["tempos_s"], 1, "resultados_cnn_lstm.json")
    print("tempos_s:", cnnj["tempos_s"])

# Holm table 14 — spot check a few
holm = json.loads((RES/"v35/holm.json").read_text())

# Extract text mentions of 1514, 959.941, 66,1, 290,9, 511,2 and verify presence
text_all = md
def present_br(n, as_int=False, decimals=None):
    if as_int:
        s = f"{int(n):,}".replace(",", ".")
        return s in text_all or str(int(n)) in text_all
    if decimals is not None:
        return br(n, decimals) in text_all
    return any(br(n, d) in text_all for d in (1,2,3,4))

# Report
div_tab = [c for c in comparacoes if c.get("status")=="DIVERGE"]
ver_tab = [c for c in comparacoes if c.get("status")=="verificar"]
ok_tab = [c for c in comparacoes if c.get("status")=="ok"]
other = [c for c in comparacoes if c.get("status") not in ("ok","DIVERGE","verificar")]
div_claim = [c for c in claims if c["status"]=="DIVERGE" and c["texto"] is not None]

print("\n==== TABELAS ====")
print(f"ok={len(ok_tab)}  DIVERGE={len(div_tab)}  verificar={len(ver_tab)}  outros={len(other)}")
for c in div_tab + other + ver_tab:
    print(c)
print("\n==== CLAIMS ====")
for c in claims:
    if c["texto"] is None:
        print("INFO", c)
    elif c["status"]!="ok":
        print(c)
print("claims ok", sum(1 for c in claims if c["status"]=="ok"), "/", sum(1 for c in claims if c["texto"] is not None))

# Check key text numbers exist
print("\n==== PRESENÇA NO TEXTO ====")
for label, s in [
    ("42307", "42.307" in text_all),
    ("195462", "195.462" in text_all),
    ("959941", "959.941" in text_all),
    ("299845", "299.845" in text_all),
    ("660741", "660.741" in text_all),
    ("1514", "1.514" in text_all),
    ("66,1 s", "66,1" in text_all),
    ("290,9 s", "290,9" in text_all),
    ("tag v3.7.1", "v3.7.1" in text_all),
    ("7a2052b leftover", "7a2052b" in text_all),
]:
    print(label, s)

out = {"tabelas": comparacoes, "claims": claims, "n_ok": len(ok_tab), "n_diverge": len(div_tab)}
json.dump(out, open(OUT/"varredura_numeros.json","w"), indent=1, ensure_ascii=False, default=str)
print("\nescrito", OUT/"varredura_numeros.json")
