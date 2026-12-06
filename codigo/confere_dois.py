#!/usr/bin/env python3
"""v3.7: resolve de fato cada DOI de referencias.md (doi.org, seguindo redirecionamentos) e consulta os metadados no Crossref
(título, ano, periódico, volume, páginas). Saída: resultados/v37/dois_resolucao.json"""
import json, re, sys, time
from pathlib import Path
import requests
R = Path(__file__).resolve().parent.parent
txt = (R / "monografia/trabalho_v3/referencias.md").read_text()
dois = sorted(set(re.findall(r"https://doi\.org/(\S+?)\.?(?:\s|$)", txt, re.M)))
H = {"User-Agent": "tcc-ufma-conferencia/1.0 (mailto:matheusmagno@example.invalid)"}
out = {}
for d in dois:
    r = {"doi": d}
    try:
        u = requests.get("https://doi.org/" + d, headers={"User-Agent": H["User-Agent"]}, allow_redirects=True, timeout=30)
        r["doi_org_status_final"] = u.status_code; r["url_final"] = u.url[:140]
    except Exception as e:
        r["doi_org_erro"] = str(e)[:100]
    try:
        c = requests.get("https://api.crossref.org/works/" + d, headers=H, timeout=30)
        r["crossref_status"] = c.status_code
        if c.ok:
            m = c.json()["message"]
            r["titulo"] = (m.get("title") or [""])[0][:130]
            r["ano"] = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
            r["periodico"] = (m.get("container-title") or [""])[0]
            r["volume"] = m.get("volume"); r["numero"] = m.get("issue"); r["paginas"] = m.get("page"); r["artigo"] = m.get("article-number")
    except Exception as e:
        r["crossref_erro"] = str(e)[:100]
    out[d] = r
    print(d, r.get("doi_org_status_final"), r.get("crossref_status"), "|", r.get("titulo", "")[:70], r.get("ano"), r.get("volume"), r.get("paginas") or r.get("artigo"))
    time.sleep(0.3)
(R / "resultados/v37").mkdir(exist_ok=True)
json.dump(out, open(R / "resultados/v37/dois_resolucao.json", "w"), indent=1, ensure_ascii=False)
