"""Build the portable notebook from exactly the local training source."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = []


def cell(source: str, kind: str = "code") -> None:
    entry = {
        "cell_type": kind,
        "metadata": {},
        "id": f"sentinel-{len(CELLS):02d}",
        "source": source.strip().splitlines(keepends=True),
    }
    if kind == "code":
        entry.update(execution_count=None, outputs=[])
    CELLS.append(entry)


cell(
    """# Sentinel • Elliptic Bitcoin
**Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçip sırayla çalıştırın.
Bu defter bağımsızdır. Kaynak kodu içerir ve açık Elliptic v1 arşivini Kaggle'dan indirir.
Veri kaynağı: [Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
(CC BY-NC-ND 4.0), [Weber ve arkadaşları, 2019](https://arxiv.org/abs/1908.02591).
Dağıtım için ham veri veya tahmin dosyalarını paylaşmayın. Bu bir araştırma demosudur.
""",
    "markdown",
)
cell("""import sys, subprocess, torch
from pathlib import Path
print('CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'T4 GPU çalışma zamanı seçin.'
gpu = torch.cuda.get_device_name(0)
print(gpu)
assert 'T4' in gpu, 'Bu defter T4 için hazırlandı. Çalışma zamanı seçimini kontrol edin.'
work = Path('/content/aml-gnn-sentinel')
(work / 'src').mkdir(parents=True, exist_ok=True)
""")
cell("""subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'torch-geometric>=2.6,<3', 'xgboost>=2.1,<4'], check=True)""")
cell(
    """## Eğitim kaynakları
Her çalıştırmada bu projeye ait eğitim modülleri /content altında yenilenir.
Önceden hesaplanmış 72 komşuluk özelliği kullanılmaz. Etiketsiz düğümler mesaj iletir.
""",
    "markdown",
)
for name in ("__init__.py", "data_generator.py", "gnn_model.py"):
    source = (ROOT / "src" / name).read_text(encoding="utf-8")
    cell(f"(work / 'src' / '{name}').write_text(" + "r'''" + source + "''', encoding='utf-8')")
cell(
    """## Zaman ayrımı
1–29 eğitim, 30–34 doğrulama, 35–49 test. En iyi ağırlıklar doğrulama AP ile seçilir.
F1 eşiği doğrulamada seçilir. Ayrı 0,80 eşiği panelin inceleme kuyruğunu temsil eder.
""",
    "markdown",
)
cell("""import os
os.chdir(work)
cmd = [sys.executable, '-u', '-m', 'src.gnn_model', '--device', 'cuda', '--epochs', '100']
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait() != 0:
        raise RuntimeError('Eğitim tamamlanamadı. Yukarıdaki çıktıyı kontrol edin.')""")
cell("""import json, pandas as pd
summary = json.loads((work / 'models/metrics.json').read_text())
print('Device:', summary['device'], 'Best epoch:', summary['best_epoch'])
print('SHA256:', summary['sha256'])
print(pd.DataFrame({m: summary[m]['test'] for m in ('graphsage','xgboost')}).T.to_string())
print('GNN > 0.80', summary['graphsage']['test_080'])""")
cell("""# İsteğe bağlı. Yerel panel için indirilecek özel dosya. Bu hücre otomatik indirme başlatmaz.
import shutil
archive = shutil.make_archive(str(work / 'sentinel-private'), 'zip', root_dir=work, base_dir='models')
print(archive)
# from google.colab import files
# files.download(archive)""")
notebook = {
    "cells": CELLS,
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    },
}
(ROOT / "notebooks" / "train_gnn_colab.ipynb").write_text(
    json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
)
