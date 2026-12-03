#!/usr/bin/env python3
"""Gera o script do Kaggle para a Sleep-EDF-78 a partir do MESMO notebook executado no experimento de 20 sujeitos
(semana2_cnn_lstm_kaggle.ipynb). Só muda: dados (78 sujeitos), dobras (GroupKFold 10 fixo em folds78.json),
semente (parâmetro), pasta de saída e o salvamento das previsões por época. Arquitetura e hiperparâmetros: iguais."""
import json, sys
from pathlib import Path
AQUI = Path(__file__).resolve().parent
nb = json.loads((AQUI / "semana2_cnn_lstm_kaggle.ipynb").read_text())
cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
def troca(txt, a, b, n=1):
    assert txt.count(a) == n, (a, txt.count(a)); return txt.replace(a, b)
c2 = cells[2]
c2 = troca(c2, "N_FOLDS = 5 ", "N_FOLDS = 10 "); c2 = troca(c2, "SEED = 42", "SEED = int(sys.argv[1])")
c2 = troca(c2, "N_SUJEITOS = 20 ", "N_SUJEITOS = 78 ")
c6 = cells[6]
c6 = troca(c6, 'SAIDA = RAIZ / "resultados_semana2"', 'SAIDA = RAIZ / f"seed{SEED}"')
i0 = c6.index("FOLDS_TESTE = {"); i1 = c6.index("}", i0) + 1
c6 = c6[:i0] + ('import glob as _g\nFOLDS_TESTE = {int(k): v for k, v in json.loads(Path(sorted(_g.glob('
               '"/kaggle/input/**/folds78.json", recursive=True))[0]).read_text()).items()}\nassert len(FOLDS_TESTE) == 10') + c6[i1:]
c8 = ('import glob\nachados = sorted(glob.glob("/kaggle/input/**/epocas_brutas_78.npz", recursive=True))\n'
      'print("npz encontrado:", achados)\nassert achados, "dataset magnomatth/tcc-ufma-sleep-edf-78 não anexado"\n'
      'NPZ = Path(achados[0]); FONTE_DADOS = f"Dataset privado do Kaggle ({NPZ})"; pares = None\n')
c12 = troca(cells[12], 'z = np.load(cache, allow_pickle=True)', 'z = np.load(cache, allow_pickle=True)')
c20 = troca(cells[20], "oficial = (N_FOLDS == 5)", "oficial = (N_FOLDS == 10)")
c20 = c20.replace("from IPython.display import display\n", "display = print\n")
c24 = cells[24].replace("oficial_5_dobras", "oficial_10_dobras").replace(
    '"/kaggle/working/resultados_semana2_redes"', 'f"/kaggle/working/resultados78_seed{SEED}"').replace(
    "teste = dobras da Semana 1", "teste = GroupKFold(10) fixo em folds78.json")
salvar = ('\nnp.savez_compressed(SAIDA / "predicoes_oof.npz", registro=registro, idx_epoca=idx_epoca, sujeito=sujeito, y=y,'
          ' pred_cnn=pred_cnn, pred_lstm=pred_lstm, ok_lstm=ok_lstm)\nprint("previsões por época salvas")\n')
partes = ["import sys, os, matplotlib\nmatplotlib.use('Agg')\n", c2, cells[4], c6, c8, cells[10], c12, cells[14], cells[16],
          cells[18], salvar, c20, cells[22], c24]
nucleo = "\n\n".join(partes).replace("oficial_5_dobras", "oficial_10_dobras").replace("N_FOLDS != 5", "N_FOLDS != 10")
(AQUI / "redes78_nucleo.py").write_text(nucleo)
compile(nucleo, "redes78_nucleo.py", "exec")
SEEDS = [int(s) for s in sys.argv[1].split(",")]; nome = sys.argv[2]
runner = f'''# Kaggle runner: Sleep-EDF-78, CNN e CNN+LSTM, sementes {SEEDS}. Gerado por gerar_script_kaggle78.py
import subprocess, sys, time, json
from pathlib import Path
NUCLEO = {nucleo!r}
Path("/kaggle/working/redes78_nucleo.py").write_text(NUCLEO)
t0 = time.time(); estado = {{}}
for s in {SEEDS}:
    if time.time() - t0 > 8.5 * 3600:
        estado[s] = "não iniciada (limite de tempo)"; continue
    print("=" * 30, "SEMENTE", s, "=" * 30, flush=True)
    r = subprocess.run([sys.executable, "-u", "/kaggle/working/redes78_nucleo.py", str(s)])
    estado[s] = {{"returncode": r.returncode, "fim_s": time.time() - t0}}
    Path("/kaggle/working/estado_sementes.json").write_text(json.dumps(estado, indent=1))
print(estado)
'''
d = AQUI / "kaggle_kernel78" / nome; d.mkdir(parents=True, exist_ok=True)
(d / "redes78.py").write_text(runner)
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": f"magnomatth/tcc-ufma-sleepedf78-{nome}", "title": f"TCC UFMA SleepEDF78 {nome}", "code_file": "redes78.py",
    "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
    "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["magnomatth/tcc-ufma-sleep-edf-78"],
    "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=2))
print("ok", d)
