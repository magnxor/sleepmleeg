#!/usr/bin/env python3
"""Gera semana2_cnn_lstm_kaggle.ipynb a partir do notebook do Colab (mesma metodologia).

Mudanças: sem coisas do Colab; dados lidos do Dataset privado do Kaggle (sinal já
pré-processado no box com o MESMO código da Semana 1), com plano B de baixar a
Sleep-EDF via MNE; saídas em /kaggle/working; registro de ambiente (Python, PyTorch,
GPU via nvidia-smi), métricas por dobra e número de parâmetros.
"""
import json
from pathlib import Path

AQUI = Path(__file__).resolve().parent
nb = json.loads((AQUI / "semana2_cnn_lstm_colab.ipynb").read_text())
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"])

def setc(i, texto):
    texto = texto.strip("\n")
    linhas = texto.split("\n")
    cells[i]["source"] = [l + "\n" for l in linhas[:-1]] + [linhas[-1]]
    if cells[i]["cell_type"] == "code":
        cells[i]["outputs"] = []; cells[i]["execution_count"] = None

def rep(i, old, new, count=1):
    s = src(i)
    assert s.count(old) == count, (i, old[:60], s.count(old))
    setc(i, s.replace(old, new))

# 0 — introdução
setc(0, """
# TCC UFMA — Semana 2: CNN e LSTM no Kaggle (modelos separados)

**Aluno:** Mattheus Magno Santos Cunha · **Orientador:** Prof. Dr. Allan Kardec Duailibe Barros Filho

Versão para o **Kaggle** do notebook do Colab, com **a mesma metodologia**:

- mesmas 39 noites (20 sujeitos) da Sleep-EDF Expanded, Sleep Cassette, canal **EEG Fpz-Cz**, filtro 0,3–35 Hz, épocas de 30 s, corte de 30 min de vigília, 5 classes AASM;
- **as mesmas 5 dobras por sujeito** da Semana 1 (GroupKFold, semente 42);
- **CNN por época** (sinal cru, 3.000 amostras) e **LSTM bidirecional** sobre os vetores (embeddings) de 128 números da CNN, em janelas de 15 épocas;
- perda ponderada por classe, early stopping no F1-macro de 2 sujeitos de validação (tirados do treino), semente 42.

**De onde vêm os dados:** o sinal já pré-processado (épocas de 30 s) foi gerado no computador do projeto com o **mesmo código** da Semana 1 (`preparar_sinal_bruto.py` → `pipeline_semana1.carregar_epocas`) e enviado como **Dataset privado** do Kaggle. Isso garante as mesmas 42.307 épocas usadas pelo RF e pelo SVM. Se o Dataset não estiver anexado, o notebook baixa a Sleep-EDF do PhysioNet e refaz o pré-processamento (plano B).

**Saídas:** tudo vai para `/kaggle/working/resultados_semana2` (métricas globais e por dobra, matrizes de confusão, hipnograma, tempos, número de parâmetros e o ambiente: Python, PyTorch, GPU).
""")

setc(1, """
## 0. Seletor — o que rodar
Para o resultado oficial: `RODAR = "ambas"` e `N_FOLDS = 5` (as mesmas 5 dobras da Semana 1). Não mude para a execução da monografia.
""")

setc(3, """
## 1. Ambiente (registrado para a monografia)
Versões de Python e PyTorch e o modelo da GPU (`nvidia-smi`). Esses dados entram na seção de metodologia: com eles, o experimento pode ser repetido.
""")

setc(4, """
import sys, platform, subprocess, json, torch
AMBIENTE = {
    "plataforma": "Kaggle Notebooks",
    "python": platform.python_version(),
    "pytorch": torch.__version__,
    "cuda_pytorch": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    "cuda_disponivel": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "n_gpus": torch.cuda.device_count(),
}
try:
    AMBIENTE["nvidia_smi"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30).stdout.strip()
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout)
except Exception as e:
    AMBIENTE["nvidia_smi"] = f"indisponível: {e}"
import numpy, sklearn, pandas
AMBIENTE.update({"numpy": numpy.__version__, "sklearn": sklearn.__version__, "pandas": pandas.__version__})
print(json.dumps(AMBIENTE, indent=2, ensure_ascii=False))
if not torch.cuda.is_available():
    print("ATENÇÃO: sem GPU. Ative o acelerador GPU nas configurações do notebook.")
""")

# 6 — importações sem mne obrigatório; caminhos do Kaggle
s6 = src(6)
s6 = s6.replace("import mne\n", "").replace("from mne.datasets.sleep_physionet.age import fetch_data\n", "")
s6 = s6.replace('mne.set_log_level("ERROR")\n', "")
s6 = s6.replace('RAIZ = Path("/content/tcc")\nDADOS = RAIZ / "dados"\nSAIDA = RAIZ / "resultados" / "semana2"',
                'RAIZ = Path("/kaggle/working")\nDADOS = RAIZ / "dados"\nSAIDA = RAIZ / "resultados_semana2"\nDADOS.mkdir(parents=True, exist_ok=True)')
assert "/kaggle/working" in s6 and "mne" not in s6
setc(6, s6)

setc(7, """
## 2. Dados: Dataset privado (preferido) ou download do PhysioNet (plano B)
Procura o arquivo `epocas_brutas_semana2.npz` em `/kaggle/input`. Se não achar, instala o MNE e baixa os mesmos 20 sujeitos.
""")
setc(8, """
import glob
achados = sorted(glob.glob("/kaggle/input/**/epocas_brutas_semana2.npz", recursive=True))
print("npz encontrado:", achados)
FONTE_DADOS = None
pares = None
if achados:
    NPZ = Path(achados[0])
    FONTE_DADOS = f"Dataset privado do Kaggle ({NPZ})"
else:
    print("Dataset não anexado: plano B (download do PhysioNet via MNE).")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mne", "pooch"], check=True)
    import mne
    from mne.datasets.sleep_physionet.age import fetch_data
    mne.set_log_level("ERROR")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pares = fetch_data(subjects=list(range(N_SUJEITOS)), recording=[1, 2],
                           path=str(DADOS), on_missing="warn")
    print(len(pares), "noites baixadas")
    NPZ = DADOS / "epocas_brutas_semana2.npz"
    FONTE_DADOS = "download do PhysioNet dentro do kernel (MNE)"
print("fonte dos dados:", FONTE_DADOS)
""")

setc(9, """
## 3. Funções do protocolo (iguais às da Semana 1)
`carregar_epocas` só é usada no plano B. As demais montam as dobras, a validação e as janelas da LSTM.
""")
# 10 — carregar_epocas usa mne só quando chamada: importar dentro
rep(10, 'def carregar_epocas(psg, hyp):\n', 'def carregar_epocas(psg, hyp):\n    import mne\n')

setc(11, """
## 4. Carregar as épocas (sinal cru)
O total tem de ser **42.307** épocas, o mesmo do RF e do SVM.
""")
s12 = src(12)
s12 = s12.replace('cache = DADOS / "epocas_brutas_semana2.npz"\nif cache.exists():\n    z = np.load(cache, allow_pickle=True)',
                  'cache = NPZ\nif cache.exists():\n    z = np.load(cache, allow_pickle=True)')
assert "cache = NPZ" in s12
s12 = s12.replace('assert Xz.shape[1] == 3000', 'assert Xz.shape[1] == 3000\nAMBIENTE["fonte_dados"] = FONTE_DADOS\nAMBIENTE["n_epocas_carregadas"] = int(len(y))')
setc(12, s12)

# 14 — contar parâmetros
rep(14, 'print("CNN params:", sum(p.numel() for p in EpocaCNN().parameters()) / 1e3, "mil")\nprint("LSTM params:", sum(p.numel() for p in SeqLSTM().parameters()) / 1e3, "mil")',
    'N_PARAMS = {\n    "cnn": int(sum(p.numel() for p in EpocaCNN().parameters())),\n    "lstm_somente": int(sum(p.numel() for p in SeqLSTM().parameters())),\n}\nN_PARAMS["cnn_mais_lstm"] = N_PARAMS["cnn"] + N_PARAMS["lstm_somente"]\nprint("parâmetros:", N_PARAMS)')

# 16 — salvar só tipos simples; torch.load compatível com torch>=2.6
s16 = src(16)
s16 = s16.replace('torch.save({"modelo": modelo.state_dict(), "f1_val": f1, "epoca": ep}, caminho)',
                  'torch.save({"modelo": modelo.state_dict(), "f1_val": float(f1), "epoca": int(ep)}, caminho)')
s16 = s16.replace('modelo.load_state_dict(torch.load(caminho, map_location=DEVICE)["modelo"])',
                  'modelo.load_state_dict(carregar_ckpt(caminho)["modelo"])')
s16 = 'def carregar_ckpt(caminho):\n    try:\n        return torch.load(caminho, map_location=DEVICE, weights_only=False)\n    except TypeError:\n        return torch.load(caminho, map_location=DEVICE)\n\n\n' + s16
assert s16.count("carregar_ckpt(caminho)[") == 2
setc(16, s16)

# 18 — guardar métricas por dobra e tempos
s18 = src(18)
s18 = s18.replace('suj_teste_usados = []', 'suj_teste_usados = []\nPOR_DOBRA = {"CNN_epoca": [], "LSTM_seq_cnn": []}')
s18 = s18.replace('cnn.load_state_dict(torch.load(cnn_path, map_location=DEVICE)["modelo"])',
                  'cnn.load_state_dict(carregar_ckpt(cnn_path)["modelo"])')
s18 = s18.replace('''        print(f"  CNN teste: acc={m['acuracia']:.3f}  F1={m['f1_macro']:.3f}  kappa={m['kappa']:.3f}")''',
'''        print(f"  CNN teste: acc={m['acuracia']:.3f}  F1={m['f1_macro']:.3f}  kappa={m['kappa']:.3f}")
        POR_DOBRA["CNN_epoca"].append({"fold": k, "sujeitos_teste": FOLDS_TESTE[k], "sujeitos_validacao": suj_va,
            "n_epocas_teste": int(len(idx_te)), "tempo_treino_s": float(tempos["cnn"][-1]) if precisa_cnn else None,
            "epocas_treinadas": len(hist_cnn[k]), "melhor_f1_val": max([h["f1_val"] for h in hist_cnn[k]], default=None), **m})''')
s18 = s18.replace('''        print(f"  LSTM teste: acc={m['acuracia']:.3f}  F1={m['f1_macro']:.3f}  kappa={m['kappa']:.3f}  cobertura={msk.sum()}/{te.sum()}")''',
'''        print(f"  LSTM teste: acc={m['acuracia']:.3f}  F1={m['f1_macro']:.3f}  kappa={m['kappa']:.3f}  cobertura={msk.sum()}/{te.sum()}")
        POR_DOBRA["LSTM_seq_cnn"].append({"fold": k, "sujeitos_teste": FOLDS_TESTE[k], "sujeitos_validacao": suj_va,
            "n_epocas_teste": int(te.sum()), "n_epocas_cobertas": int(msk.sum()), "tempo_treino_s": float(tempos["lstm"][-1]),
            "epocas_treinadas": len(hist_lstm[k]), "melhor_f1_val": max([h["f1_val"] for h in hist_lstm[k]], default=None), **m})''')
assert s18.count("POR_DOBRA[") == 2
setc(18, s18)

# 20 — tabela com média ± desvio por dobra
rep(20, 'tabela = pd.DataFrame(linhas)',
'''for linha in linhas:
    pd_ = POR_DOBRA.get(linha["modelo"], [])
    for met in ("acuracia", "f1_macro", "kappa"):
        vals = [d[met] for d in pd_]
        linha[f"{met}_media_dobras"] = float(np.mean(vals)) if vals else None
        linha[f"{met}_dp_dobras"] = float(np.std(vals)) if vals else None
    vals = [d["f1_por_classe"]["N1"] for d in pd_]
    linha["f1_N1_media_dobras"] = float(np.mean(vals)) if vals else None
    linha["f1_N1_dp_dobras"] = float(np.std(vals)) if vals else None
tabela = pd.DataFrame(linhas)
pd.DataFrame([{"modelo": nm, **{kk: vv for kk, vv in d.items() if kk != "f1_por_classe"},
               **{f"f1_{c}": d["f1_por_classe"][c] for c in CLASSES}}
              for nm, lst in POR_DOBRA.items() for d in lst]).to_csv(
    SAIDA / "metricas_por_dobra_cnn_lstm.csv", index=False, float_format="%.4f")''')

setc(23, """
## 7. Salvar tudo em /kaggle/working e imprimir o resumo
O JSON `resultados_cnn_lstm.json` guarda métricas globais, por dobra, tempos, parâmetros e o ambiente.
""")
s24 = src(24)
s24 = s24.replace('    "resultados": resultados,\n}',
'''    "resultados": resultados,
    "por_dobra": POR_DOBRA,
    "n_parametros": N_PARAMS,
    "ambiente": AMBIENTE,
    "hiperparametros": {"max_epocas": MAX_EPOCAS, "paciencia": PACIENCIA, "batch": BATCH, "lr": LR,
                        "emb": EMB, "seq_len": SEQ_LEN, "otimizador": "Adam", "amp": True},
}''')
s24 = s24.replace('zip_path = shutil.make_archive("/content/resultados_semana2_redes", "zip", SAIDA)',
                  'zip_path = shutil.make_archive("/kaggle/working/resultados_semana2_redes", "zip", SAIDA)')
s24 = s24.replace('print(f"RODAR={RODAR}  N_FOLDS={N_FOLDS}  oficial_5_dobras={oficial}  GPU={DEVICE}")',
                  'print(f"RODAR={RODAR}  N_FOLDS={N_FOLDS}  oficial_5_dobras={oficial}  GPU={AMBIENTE.get(\'gpu\')}")\nprint(f"python={AMBIENTE[\'python\']}  pytorch={AMBIENTE[\'pytorch\']}  params={N_PARAMS}")')
assert "/kaggle/working/resultados_semana2_redes" in s24 and '"ambiente": AMBIENTE' in s24
setc(24, s24)

# varredura: nada de Colab
txt = "\n".join("".join(c["source"]) for c in cells)
for proibido in ("google.colab", "/content", "drive.mount"):
    assert proibido not in txt, proibido
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = AQUI / "kaggle_kernel" / "semana2_cnn_lstm_kaggle.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
(AQUI / "semana2_cnn_lstm_kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("ok", out, len(cells), "células")
