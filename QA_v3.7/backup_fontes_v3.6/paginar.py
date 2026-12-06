import json, re, subprocess, sys
from pathlib import Path
pdf = sys.argv[1]
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
pags = [subprocess.run(["pdftotext", "-layout", "-f", str(i), "-l", str(i), pdf, "-"], capture_output=True, text=True).stdout for i in range(1, n + 1)]
norm = lambda s: re.sub(r"\s+", " ", s).strip()
# começa depois da página do SUMÁRIO
ini = max(i for i, p in enumerate(pags) if re.search(r"^\s*SUMÁRIO\s*$", p, re.M)) + 1
chaves = []
for arq in ("texto_cap1_2.md", "texto_cap3_5.md"):
    for ln in Path(arq).read_text(encoding="utf-8").split("\n"):
        m = re.match(r"^#{1,3} (.+)$", ln)
        if m: chaves.append(m.group(1))
        if ln.startswith(("[FIG] ", "[TAB] ")):
            cap = ln.split("|")[1] if ln.startswith("[FIG]") else ln[6:].split("|")[0]
            chaves.append(cap.strip().split(" –")[0])
chaves += ["REFERÊNCIAS", "APÊNDICE A"]
res = {}
for k in chaves:
    alvo = norm(k)[:60]
    if re.match(r"^(Figura|Tabela|Quadro) \d+$", k): alvo = k + " –"  # só a legenda, não a citação no texto
    for i in range(ini, n):
        linhas = [norm(x) for x in pags[i].split("\n") if "....." not in x]
        if any(l.startswith(alvo) for l in linhas):
            res[k] = i + 1 - 2  # menos capa e ficha (verso)
            break
    else:
        res[k] = "??"
res["_total_fisico"] = n
res["_pagina_introducao_fisica"] = res["1 INTRODUÇÃO"] + 2 if isinstance(res["1 INTRODUÇÃO"], int) else None
Path("paginas.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False))
