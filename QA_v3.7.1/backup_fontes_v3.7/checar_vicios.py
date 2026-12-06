#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Procura vícios típicos de texto com cara de IA em arquivos .txt ou .md.

Uso:
    python3 checar_vicios.py caminho/do/texto.txt
    python3 checar_vicios.py --lang en texto.txt
    python3 checar_vicios.py --lang pt texto.md
    python3 checar_vicios.py --lang auto a.txt b.txt

Sem bibliotecas externas. --lang auto (padrão) escolhe pt ou en por
stopwords. A busca ignora maiúsculas e, nos padrões literais, acentos.
Blocos entre ``` não são vasculhados.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import unicodedata
from pathlib import Path

# (categoria, sugestão, frases literais separadas por |)

DADOS_PT = [
    (
        "expressões-clichê",
        "Corte a fórmula e comece pelo fato.",
        "é importante ressaltar|é importante destacar|é importante salientar|"
        "é importante mencionar|é importante notar|é importante observar|"
        "é importante frisar|importa ressaltar|vale ressaltar|vale destacar|"
        "vale salientar|vale lembrar|vale mencionar|vale frisar|vale dizer|"
        "cabe ressaltar|cabe destacar|cabe salientar|cabe mencionar|"
        "cumpre ressaltar|cumpre destacar|cumpre salientar|convém ressaltar|"
        "convém destacar|merece destaque|merece ser mencionado|digno de nota|"
        "não se pode deixar de mencionar|faz-se necessário|"
        "torna-se imprescindível|torna-se necessário",
    ),
    (
        "expressões-clichê",
        "Troque o cenário genérico pelo recorte concreto (ano, dado, caso).",
        "no cenário atual|no atual cenário|no contexto atual|na era digital|"
        "na era da informação|no mundo cada vez mais|em um mundo cada vez mais|"
        "num mundo cada vez mais|na sociedade contemporânea|"
        "com o avanço da tecnologia|com os avanços tecnológicos|"
        "desde os primórdios|desde os tempos",
    ),
    (
        "expressões-clichê",
        "Diga o que o objeto faz, com número ou exemplo, em vez do elogio vazio.",
        "desempenha um papel crucial|desempenha um papel fundamental|"
        "desempenha um papel essencial|desempenha um papel importante|"
        "papel de destaque|verdadeiro divisor de águas|divisor de águas|"
        "preenche uma lacuna|preencher uma lacuna|lança luz sobre|"
        "joga luz sobre|põe em evidência|traz à tona|abre novas perspectivas|"
        "de suma importância|de extrema relevância|de grande relevância|"
        "tema de grande relevância|ganha cada vez mais destaque|"
        "vem ganhando espaço|vem se destacando|sem sombra de dúvida|"
        "indubitavelmente|é inegável que|é sabido que|como é de conhecimento|"
        "mergulhar no|mergulhar neste|mergulhar nessa|de forma holística|"
        "de maneira holística|de forma abrangente|de maneira abrangente|"
        "de maneira ímpar|de forma ímpar",
    ),
    (
        "conectivos de enfeite",
        "Apague o conectivo e una os parágrafos pela ideia. Causa, contraste "
        "ou condição podem aparecer numa frase curta, sem o bordão.",
        "nesse sentido|neste sentido|nesse diapasão|diante do exposto|"
        "tendo em vista o exposto|com base no exposto|à luz do exposto|"
        "à luz disso|sob essa ótica|sob essa perspectiva|nessa perspectiva|"
        "neste contexto|nesse contexto|a partir dessa premissa|assim sendo|"
        "sendo assim|em suma|em síntese|em linhas gerais|em última análise|"
        "por conseguinte|outrossim|destarte|mister se faz|de igual modo|"
        "frisa-se|salienta-se|destaca-se que|ressalta-se que|observa-se que|"
        "verifica-se que|constata-se que|pode-se afirmar que|"
        "é possível concluir que|fica evidente que|fica claro que|"
        "torna-se evidente|conclui-se que|conclui-se, portanto",
    ),
    (
        "verbos e adjetivos inflados",
        "Troque o verbo inflado por um verbo preciso (medir, comparar, "
        "reduzir, treinar). Adjetivo de valor só cabe se o número já apareceu.",
        "potencializar|potencializa|potencializam|potencializando|"
        "alavancar|alavanca|alavancam|alavancando|alavancou|"
        "impactar positivamente|impacta positivamente|impactam positivamente|"
        "impactar negativamente|impacta negativamente|"
        "contribuir significativamente|contribui significativamente|"
        "avanço significativo|de forma significativa|solução inovadora|"
        "abordagem inovadora|solução holística|caráter holístico|disruptivo|"
        "multifacetado",
    ),
    (
        "anglicismos",
        "Use o equivalente em português quando ele existir e for o termo usual "
        "da área. Termos técnicos consagrados (dataset, overfitting, baseline) "
        "podem ficar. 'Fazer sentido' também fica.",
        "endereçar um problema|endereçar o problema|endereçar essa questão|"
        "endereçar esta questão|endereçar este desafio|endereçar esse desafio|"
        "endereçar o desafio|endereçar um desafio|performar|performa|"
        "performam|performando|no final do dia|no fim do dia|entregar valor|"
        "gerar valor|takeaway|mindset|skillset|insights|insight",
    ),
    (
        "aberturas e fechamentos",
        "Abra com o conteúdo (o que foi feito, com qual dado). Feche com o "
        "achado, não com uma sentença que só reafirma o parágrafo.",
        "neste capítulo será abordado|neste capítulo será abordada|"
        "neste capítulo serão abordados|neste capítulo serão abordadas|"
        "neste capítulo será apresentado|neste capítulo será apresentada|"
        "neste capítulo será discutido|neste capítulo será descrito|"
        "no presente capítulo|o presente trabalho tem como objetivo|"
        "o presente trabalho|o presente artigo|"
        "espera-se que este trabalho contribua|espera-se que o presente|"
        "como será visto mais adiante|conforme mencionado anteriormente|"
        "conforme será demonstrado",
    ),
    (
        "hedging excessivo",
        "Um qualificativo cabe quando a evidência é limitada. Empilhar "
        "'talvez', 'é possível' e 'eventualmente' na mesma frase esvazia o que "
        "você quer dizer.",
        "é possível sugerir|pode-se sugerir que|talvez seja possível|"
        "possa, eventualmente|pode, eventualmente|em certa medida|"
        "em alguma medida|de certa forma, talvez",
    ),
    (
        "estruturas",
        "Evite o molde 'por um lado... por outro' quando você já tem uma "
        "posição. Diga a posição e, se houver limite, declare o limite.",
        "por um lado",
    ),
]

ADJ_PT = (
    r"r[aá]pido|robusto|eficiente|eficaz|preciso|[aá]gil|inovador|"
    r"abrangente|flex[ií]vel|escal[aá]vel|intuitivo|din[aâ]mico|"
    r"hol[ií]stico|significativo|relevante|fundamental|essencial|"
    r"crucial|completo|moderno|poderoso|acess[ií]vel|seguro|"
    r"transparente|objetivo|claro"
)

REGEX_PT = [
    (
        r"n[aã]o\s+(s[oó]|apenas|somente)\b.{0,80}?\bmas(\s+tamb[eé]m)?\b",
        "estruturas",
        "Diga as duas coisas em sequência, sem a fórmula 'não só X, mas também Y'.",
    ),
    (
        r"neste\s+cap[ií]tulo\s+ser[aá]o?\s+"
        r"(abordad[oa]s?|apresentad[oa]s?|discutid[oa]s?|descrit[oa]s?)",
        "aberturas e fechamentos",
        "Abra o capítulo com o conteúdo. Se precisar apresentar, use uma frase curta e específica.",
    ),
    (
        rf"\b({ADJ_PT})\s*,\s*({ADJ_PT})\s+e\s+({ADJ_PT})\b",
        "estruturas",
        "Corte a tríade de adjetivos. Fique com o atributo que você consegue justificar, ou troque por um fato.",
    ),
]

DADOS_EN = [
    (
        "clichés",
        "Drop the stock phrase and start with the fact, the number, or the case.",
        "it's worth noting|it is worth noting|it is important to note|"
        "it's important to note|it should be noted that|"
        "it is important to highlight|it is important to emphasize|"
        "in today's fast-paced world|in today's world|"
        "in the ever-evolving|in the rapidly evolving|since the dawn of|"
        "in the world of|plays a crucial role|play a crucial role|"
        "plays a vital role|play a vital role|plays a pivotal role|"
        "play a pivotal role|a testament to|testament to|shed light on|"
        "sheds light on|paving the way|pave the way|game-changer|"
        "game changer|paradigm shift|cutting-edge|groundbreaking|"
        "actionable insights|at its core|at the end of the day|"
        "moving forward|needless to say|it goes without saying|"
        "one cannot overstate|it is imperative|a comprehensive overview|"
        "holistic approach|in this blog post|let's dive in|let us dive in|"
        "dive deep|deep dive|a tapestry of|rich tapestry|"
        "plethora of|myriad of|landscape|realm",
    ),
    (
        "inflated verbs and adjectives",
        "Use a precise verb (measure, compare, reduce, train). Keep an "
        "evaluative adjective only if the number is already on the page. "
        "'Robust' stays when it is a technical term (robust control, robust "
        "statistic); drop it when it just means 'good'.",
        "delve into|delves into|delving into|embark on a journey|embark on|"
        "embarks on|embarking on|navigate the|navigating the|leverage|"
        "leverages|leveraged|leveraging|unlock the potential|"
        "unlock your potential|elevate|elevates|elevating|foster|fosters|"
        "fostering|underscore|underscores|underscoring|harness|harnesses|"
        "harnessing|revolutionize|revolutionizes|revolutionizing|"
        "in the realm of|the landscape of|in the landscape of|unpack the|"
        "seamless|seamlessly|multifaceted|utilize|utilizes|utilizing",
    ),
    (
        "padding connectives",
        "Delete the connective and join the paragraphs by the idea. If the "
        "link is cause, contrast, or condition, say that in a short clause.",
        "furthermore|moreover|that being said|with that said|"
        "having said that|in this regard|as such",
    ),
    (
        "openings and closings",
        "Open with the substance (what was done, on which data). Close with "
        "the finding, not a sentence that only restates the paragraph.",
        "in conclusion|to summarize|in summary|in this paper we will|"
        "in this paper, we will|this paper aims to|this chapter will discuss|"
        "this chapter will present|this chapter will address|"
        "I hope this helps|let me know if you have any questions|"
        "let me know if you need|if you have any further questions|"
        "as mentioned earlier|as previously mentioned|as will be shown later|"
        "the rest of this paper is organized",
    ),
    (
        "excessive hedging",
        "One qualifier is fine when the evidence is limited. Stacking "
        "'perhaps', 'it is possible' and 'potentially' in the same sentence "
        "empties the claim.",
        "it could be argued that|it may be possible that|might potentially|"
        "it is possible that perhaps|to some extent, perhaps",
    ),
    (
        "structures",
        "If you already have a position, do not stage a fake 'on the one "
        "hand... on the other'. State the position; if there is a limit, "
        "state the limit.",
        "on the one hand",
    ),
]

ADJ_EN = (
    r"robust|seamless|pivotal|crucial|comprehensive|innovative|efficient|"
    r"effective|scalable|flexible|holistic|cutting-edge|groundbreaking|"
    r"powerful|reliable|intuitive|dynamic|essential|fundamental|"
    r"significant|remarkable|outstanding|unparalleled|unprecedented|"
    r"transformative|actionable|streamlined"
)

REGEX_EN = [
    (
        r"\bnot\s+only\b.{0,80}?\bbut(\s+also)?\b",
        "structures",
        "State the two things in sequence, without the 'not only X, but also Y' frame.",
    ),
    (
        rf"\b({ADJ_EN})\s*,\s*({ADJ_EN})\s+and\s+({ADJ_EN})\b",
        "structures",
        "Drop the adjective triad. Keep the one attribute you can justify, or replace it with a fact.",
    ),
]

FECHO = {
    "pt": re.compile(
        r"^\s*(assim|assim sendo|sendo assim|dessa forma|desta forma|"
        r"deste modo|desse modo|dessa maneira|portanto|diante do exposto|"
        r"em suma|em s[ií]ntese|por conseguinte|neste sentido|nesse sentido|"
        r"fica evidente|conclui-se|destarte|em [uú]ltima an[aá]lise|"
        r"logo, fica)\b",
        re.IGNORECASE,
    ),
    "en": re.compile(
        r"^\s*(in conclusion|to summarize|in summary|thus|therefore|"
        r"as such|taken together|overall|in short|all in all|"
        r"it is clear that|these results clearly|hence|i hope this helps)\b",
        re.IGNORECASE,
    ),
}

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001F6FF\U0001F700-\U0001FAFF"
    "\U00002700-\U000027BF\U00002600-\U000026FF]+"
)

ABREV = {
    "dr", "dra", "prof", "profa", "sr", "sra", "etc", "fig", "tab", "eq",
    "p", "pp", "cf", "vs", "vol", "art", "cap", "ed", "al", "ref", "sec",
    "eg", "ie", "mr", "ms", "approx", "no", "nos",
}

# Stopwords mais distintivas (evita palavras de 1 letra comuns aos dois).
PT_STOP = {
    "que", "nao", "uma", "para", "com", "mais", "como", "dos", "das",
    "pelo", "pela", "pelos", "pelas", "tambem", "esse", "essa", "este",
    "esta", "isso", "isto", "foi", "sao", "quando", "muito", "entre",
    "sobre", "mas", "seu", "sua", "seus", "suas", "nos", "nas", "aos",
    "ate", "ja", "ele", "ela", "eles", "elas", "sem", "mesmo", "depois",
    "ainda", "apenas", "porque", "pois", "onde", "qual", "quais", "todos",
    "todas", "outro", "outra", "pode", "deve", "cada", "trabalho", "sao",
    "estamos", "foi", "ser", "ter", "tem", "hao", "nao", "voce", "voces",
}

EN_STOP = {
    "the", "this", "that", "with", "from", "which", "were", "have", "has",
    "their", "these", "those", "also", "than", "into", "through", "would",
    "could", "should", "however", "therefore", "because", "about", "after",
    "before", "between", "during", "without", "among", "other", "more",
    "most", "such", "only", "over", "when", "where", "what", "there",
    "been", "being", "they", "them", "its", "our", "can", "will", "not",
    "but", "and", "for", "are", "was", "his", "her", "she", "who", "we",
}

_GRUPOS = {
    "a": "aáàâãä", "e": "eéèêë", "i": "iíìîï", "o": "oóòôõö",
    "u": "uúùûü", "c": "cç", "n": "nñ", "y": "yýÿ",
}


def _dobrar(palavra: str) -> str:
    nfd = unicodedata.normalize("NFD", palavra.lower())
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def flexibilizar(frase: str) -> str:
    partes = []
    i, n = 0, len(frase)
    while i < n:
        ch = frase[i]
        if ch.isspace():
            partes.append(r"\s+")
            while i < n and frase[i].isspace():
                i += 1
            continue
        if ch in "'’`":
            partes.append(r"['’']")
            i += 1
            continue
        base = unicodedata.normalize("NFD", ch)[0].lower()
        if base in _GRUPOS:
            c = _GRUPOS[base]
            partes.append("[" + c + c.upper() + "]")
        else:
            partes.append(re.escape(ch))
        i += 1
    return r"\b" + "".join(partes) + r"\b"


def _compilar(dados, regex_extra):
    out = []
    for cat, sug, bloco in dados:
        for frase in bloco.split("|"):
            frase = frase.strip()
            if frase:
                out.append(
                    (re.compile(flexibilizar(frase), re.IGNORECASE), cat, sug, frase)
                )
    for padrao, cat, sug in regex_extra:
        out.append((re.compile(padrao, re.IGNORECASE), cat, sug, padrao))
    return out


VICIOS = {
    "pt": _compilar(DADOS_PT, REGEX_PT),
    "en": _compilar(DADOS_EN, REGEX_EN),
}


def detectar_idioma(texto: str) -> str:
    palavras = re.findall(r"[A-Za-zÀ-ÿ']+", texto)
    norm = [_dobrar(w) for w in palavras]
    pt = sum(1 for w in norm if w in PT_STOP)
    en = sum(1 for w in norm if w in EN_STOP)
    if pt == 0 and en == 0:
        return "pt"
    return "pt" if pt >= en else "en"


def ler(caminho: Path) -> str:
    dados = caminho.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return dados.decode(enc)
        except UnicodeDecodeError:
            continue
    return dados.decode("utf-8", errors="replace")


def linhas_uteis(texto: str):
    out, dentro = [], False
    for i, linha in enumerate(texto.splitlines(), 1):
        if linha.strip().startswith("```"):
            dentro = not dentro
            continue
        if not dentro:
            out.append((i, linha))
    return out


def texto_util(texto: str) -> str:
    return "\n".join(ln for _, ln in linhas_uteis(texto))


def _sem_sobrepostos(achados):
    achados = sorted(
        achados, key=lambda a: (a["linha"], a["inicio"], -len(a["trecho"]))
    )
    kept = []
    for a in achados:
        fim = a["inicio"] + len(a["trecho"]) - 1
        coberto = False
        for k in kept:
            if k["linha"] != a["linha"]:
                continue
            kfim = k["inicio"] + len(k["trecho"]) - 1
            if a["inicio"] >= k["inicio"] and fim <= kfim:
                coberto = True
                break
        if not coberto:
            kept.append(a)
    return kept


def varrer(texto: str, lang: str):
    achados = []
    for num, linha in linhas_uteis(texto):
        for rx, cat, sug, original in VICIOS[lang]:
            for m in rx.finditer(linha):
                achados.append(
                    {
                        "linha": num,
                        "inicio": m.start() + 1,
                        "trecho": m.group(0),
                        "categoria": cat,
                        "sugestao": sug,
                        "padrao": original,
                    }
                )
        for m in EMOJI_RE.finditer(linha):
            achados.append(
                {
                    "linha": num,
                    "inicio": m.start() + 1,
                    "trecho": m.group(0),
                    "categoria": "emoji",
                    "sugestao": (
                        "Em texto acadêmico ou profissional corrido, tire o emoji."
                        if lang == "pt"
                        else "Drop the emoji in running academic or professional prose."
                    ),
                    "padrao": "emoji",
                }
            )
    return _sem_sobrepostos(achados)


def sentencas(texto: str):
    texto = re.sub(r"\s+", " ", texto).strip()
    if not texto:
        return []
    bruta = re.split(r"(?<=[.!?])\s+", texto)
    junta = []
    for pedaco in bruta:
        pedaco = pedaco.strip()
        if not pedaco:
            continue
        if junta:
            fim = re.search(r"\b(\w+)\.$", junta[-1])
            if fim and (fim.group(1).lower() in ABREV or len(fim.group(1)) <= 1):
                junta[-1] = junta[-1] + " " + pedaco
                continue
        junta.append(pedaco)
    return junta


def n_palavras(frase: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÿ0-9]+(?:[-'][A-Za-zÀ-ÿ0-9]+)*", frase))


def media_desvio(valores):
    if not valores:
        return 0.0, 0.0
    m = sum(valores) / len(valores)
    if len(valores) == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in valores) / (len(valores) - 1)
    return m, math.sqrt(var)


def paragrafos(texto: str):
    return [b.strip() for b in re.split(r"\n\s*\n", texto) if b.strip()]


def _ultima_sentenca(paragrafo: str) -> str:
    fr = sentencas(paragrafo)
    while fr:
        ultimo = fr[-1].strip()
        so_simbolo = EMOJI_RE.sub("", ultimo)
        so_simbolo = re.sub(r"[\W_]+", "", so_simbolo, flags=re.UNICODE)
        if so_simbolo:
            return ultimo
        fr.pop()
    return ""


def metricas(texto: str, lang: str) -> dict:
    corpo = texto_util(texto)
    trav = len(re.findall(r"—|–|\s--\s", corpo))
    negrito = len(re.findall(r"\*\*[^*]+\*\*|__[^_]+__", corpo))
    listas = sum(
        1 for ln in corpo.splitlines() if re.match(r"\s*([-*+]|\d+[.)])\s+", ln)
    )
    frs = sentencas(corpo)
    tamanhos = [n_palavras(f) for f in frs if n_palavras(f) > 0]
    media, desvio = media_desvio(tamanhos)
    pars = paragrafos(corpo)
    fechos = 0
    rx_fecho = FECHO[lang]
    for p in pars:
        ultima = _ultima_sentenca(p)
        if ultima and rx_fecho.search(ultima):
            fechos += 1
    pct = (100.0 * fechos / len(pars)) if pars else 0.0
    return {
        "travessoes": trav,
        "negrito": negrito,
        "listas": listas,
        "frases": len(tamanhos),
        "media": media,
        "desvio": desvio,
        "paragrafos": len(pars),
        "fechos": fechos,
        "pct_fechos": pct,
    }


def imprimir(caminho: Path, texto: str, lang: str, origem_lang: str) -> None:
    achados = varrer(texto, lang)
    met = metricas(texto, lang)
    print(f"{caminho}")
    print(f"idioma: {lang} ({origem_lang})")
    print("-" * 72)
    if not achados:
        msg = (
            "Nenhum vício da lista foi encontrado."
            if lang == "pt"
            else "No listed tells were found."
        )
        print(msg)
    else:
        rotulo = "ocorrência(s)" if lang == "pt" else "occurrence(s)"
        print(f"{len(achados)} {rotulo}:\n")
        for a in achados:
            trecho = a["trecho"].replace("\n", " ")
            if len(trecho) > 80:
                trecho = trecho[:77] + "..."
            if lang == "pt":
                print(f"L{a['linha']:>4}  [{a['categoria']}]")
                print(f"      achado:   {trecho}")
                print(f"      sugestão: {a['sugestao']}")
            else:
                print(f"L{a['linha']:>4}  [{a['categoria']}]")
                print(f"      found:    {trecho}")
                print(f"      try:      {a['sugestao']}")
            print()
    print("-" * 72)
    if lang == "pt":
        print("Métricas")
        print(f"  travessões (— ou – ou ' -- '): {met['travessoes']}")
        print(f"  marcações de negrito: {met['negrito']}")
        print(f"  linhas de lista: {met['listas']}")
        print(f"  frases: {met['frases']}")
        print(
            "  palavras por frase (média ± desvio): "
            f"{met['media']:.1f} ± {met['desvio']:.1f}"
        )
        print(f"  parágrafos: {met['paragrafos']}")
        print(
            "  parágrafos com fechamento-resumo "
            f"('Assim,', 'Dessa forma,' etc.): {met['fechos']} "
            f"({met['pct_fechos']:.0f}%)"
        )
        if met["frases"] >= 4 and met["desvio"] < 4 and met["media"] >= 12:
            print(
                "  aviso: frases com tamanho muito parecido; varie o ritmo "
                "(uma curta, outra mais longa)."
            )
        if met["travessoes"] >= 4:
            print(
                "  aviso: muitos travessões. Prefira vírgula, ponto ou parênteses."
            )
        if met["pct_fechos"] >= 30 and met["paragrafos"] >= 2:
            print(
                "  aviso: fração alta de parágrafos que fecham com frase-resumo. "
                "Termine com o fato, não com a recapitulada."
            )
    else:
        print("Metrics")
        print(f"  em dashes (— or – or ' -- '): {met['travessoes']}")
        print(f"  bold markers: {met['negrito']}")
        print(f"  list lines: {met['listas']}")
        print(f"  sentences: {met['frases']}")
        print(
            "  words per sentence (mean ± stdev): "
            f"{met['media']:.1f} ± {met['desvio']:.1f}"
        )
        print(f"  paragraphs: {met['paragrafos']}")
        print(
            "  paragraphs ending in a summary sentence "
            f"('In conclusion', 'Thus,' etc.): {met['fechos']} "
            f"({met['pct_fechos']:.0f}%)"
        )
        if met["frases"] >= 4 and met["desvio"] < 4 and met["media"] >= 12:
            print(
                "  note: sentences are very even in length; vary the rhythm "
                "(a short one, then a longer one)."
            )
        if met["travessoes"] >= 4:
            print(
                "  note: many em dashes. Prefer a comma, a period, or parentheses."
            )
        if met["pct_fechos"] >= 30 and met["paragrafos"] >= 2:
            print(
                "  note: a high share of paragraphs close with a summary sentence. "
                "End on the fact, not the recap."
            )
    print()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="checar_vicios.py",
        description="Procura vícios de escrita com cara de IA (pt/en).",
    )
    parser.add_argument("arquivos", nargs="*", help="Arquivos .txt ou .md")
    parser.add_argument(
        "--lang",
        choices=["pt", "en", "auto"],
        default="auto",
        help="Idioma dos padrões (auto = detectar por stopwords).",
    )
    args = parser.parse_args(argv)
    if not args.arquivos:
        print(__doc__.strip())
        return 1
    status = 0
    for raw in args.arquivos:
        caminho = Path(raw)
        if not caminho.is_file():
            print(f"Arquivo não encontrado: {caminho}", file=sys.stderr)
            status = 1
            continue
        if caminho.suffix.lower() not in {".txt", ".md", ".markdown", ""}:
            print(
                f"Aviso: extensão {caminho.suffix!r} não é .txt/.md; "
                "seguindo mesmo assim.",
                file=sys.stderr,
            )
        texto = ler(caminho)
        if args.lang == "auto":
            lang = detectar_idioma(texto_util(texto))
            origem = "detectado"
        else:
            lang = args.lang
            origem = "--lang"
        imprimir(caminho, texto, lang, origem)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
