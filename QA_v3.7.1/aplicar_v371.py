#!/usr/bin/env python3
"""Aplica os retoques da v3.7.1. Cada âncora precisa ocorrer exatamente uma vez."""
from pathlib import Path
AQUI = Path("/workspace/tcc-ufma/monografia/trabalho_v3")

def sub(path, old, new, label):
    p = AQUI / path
    t = p.read_text()
    n = t.count(old)
    if n != 1:
        raise SystemExit(f"FALHOU {label}: {n} ocorrências em {path}\nÂNCORA: {old[:200]!r}")
    p.write_text(t.replace(old, new, 1))
    print("ok", label)

C12, C35, REF, DOC = "texto_cap1_2.md", "texto_cap3_5.md", "referencias.md", "construir_docx.py"

sub(C12,
    "Um classificador automático reduz o tempo de análise de uma polissonografia e oferece uma segunda leitura, sempre igual para o mesmo sinal, que pode ser revisada pelo técnico.",
    "Um classificador automático pode vir a apoiar a análise de uma polissonografia, ou a reduzir o tempo de revisão, e oferece uma segunda leitura, sempre igual para o mesmo sinal, que o técnico pode revisar. A redução de tempo não foi medida neste trabalho.",
    "justificativa tempo")

sub(C12,
    "Os testes $t$ pareado e de Wilcoxon aplicados às dobras pressupõem que as diferenças $d_i$ sejam independentes. Na validação cruzada isso não se cumpre por completo: os conjuntos de teste não se sobrepõem, mas os de treino compartilham a maior parte dos sujeitos (BENGIO; GRANDVALET, 2004). Isso pode tornar os valores-p por dobra um pouco otimistas.",
    "Os testes $t$ pareado e de Wilcoxon aplicados às dobras pressupõem que as diferenças $d_i$ sejam independentes. Na validação cruzada isso não se cumpre por completo: os conjuntos de teste não se sobrepõem, mas os de treino compartilham a maior parte dos sujeitos (BENGIO; GRANDVALET, 2004). Isso pode tornar os valores-p por dobra um pouco otimistas. A mesma ressalva vale para o Wilcoxon aplicado às diferenças por sujeito: as pessoas não compartilham épocas, mas as previsões vêm de modelos cujos conjuntos de treino se sobrepõem, e os sujeitos da mesma dobra são avaliados pelo mesmo modelo treinado.",
    "dependência Wilcoxon sujeito 2.12")

sub(C35,
    "Esse teste é separado do Wilcoxon por dobra (n = 10) e tem valor-p próprio.",
    "Esse teste é separado do Wilcoxon por dobra (n = 10) e tem valor-p próprio. A ressalva da seção 2.12 sobre a dependência das diferenças, que vem da sobreposição dos treinos na validação cruzada, também se aplica a ele.",
    "dependência Wilcoxon sujeito 3.9")

sub(C35,
    "O commit correspondente a esta versão da monografia é o 7a2052b (https://github.com/magnxor/sleepmleeg/tree/7a2052b).",
    "Esta versão da monografia corresponde à tag v3.7.1 do repositório (https://github.com/magnxor/sleepmleeg/tree/v3.7.1).",
    "commit 3.10 tag")

sub(REF,
    "Disponível em: https://github.com/magnxor/sleepmleeg/tree/7a2052b. Commit 7a2052b, correspondente à monografia v3.6. Acesso em: 6 dez. 2026.",
    "Disponível em: https://github.com/magnxor/sleepmleeg/tree/v3.7.1. Tag v3.7.1, correspondente à monografia v3.7.1. Acesso em: 6 dez. 2026.",
    "ref Cunha tag")

sub(C35,
    "O acréscimo de contexto de ±2 épocas melhorou os modelos nas comparações principais (acurácia, F1-macro e κ). Isso não vale para todas as métricas nem para todos os tamanhos de janela: no Random Forest, passar de ±2 para ±7 baixou o F1-macro e o F1 do N1 (seção 4.11).",
    "O acréscimo de contexto de ±2 épocas melhorou os modelos clássicos nas comparações principais (acurácia, F1-macro e κ). Isso não vale para todas as métricas nem para todos os tamanhos de janela: no Random Forest, passar de ±2 para ±7 baixou o F1-macro e o F1 do N1 (seção 4.11). A BiLSTM não usa essa janela de ±2: ela recebe sequências de 15 épocas e, no modo agregado, combina previsões que chegam a 14 épocas de cada lado.",
    "contexto ±2 clássicos")

# título do docx
p = AQUI / DOC
t = p.read_text()
old = 'rascunho v3.7"'
if t.count(old) != 1:
    raise SystemExit(f"FALHOU título docx: {t.count(old)}")
p.write_text(t.replace(old, 'rascunho v3.7.1"', 1))
print("ok título docx")
