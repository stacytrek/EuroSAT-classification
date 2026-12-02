# Класифікація супутникових знімків EuroSAT: три моделі різної складності

Лабораторна робота: порівняння Random Forest, невеликої CNN з нуля та попередньо навченої ConvNeXt-Tiny на датасеті EuroSAT (RGB, 64x64, 10 класів, 27 000 знімків).

Повний звіт: `report/Zvit_EuroSAT.docx` (та `.pdf`).

## Структура

| Файл / папка | Призначення |
|---|---|
| `common.py` | завантаження EuroSAT, фіксований стратифікований спліт 70/15/15, seed, метрики |
| `train_rf.py` | модель 1: Random Forest (100 дерев) на пікселях 32x32 |
| `train_nn.py` | моделі 2 і 3: `--model cnn`, `--model convnext_tiny` (запасна: `resnet18`) |
| `compare.py` | зведена таблиця, графіки порівняння, матриці помилок |
| `extra_analysis.py` | криві навчання, accuracy по seed, precision/recall по класах |
| `colab/eurosat_colab.ipynb` | блокнот для запуску в Google Colab (GPU T4) |
| `results/` | результати запуску, описаного у звіті (5 seed) |
| `report/` | звіт (.docx, .pdf) |
| `requirements.txt` | залежності (версії не зафіксовані) |

## Запуск

```
pip install -r requirements.txt
python train_rf.py --seeds 323 101 202 303 404
python train_nn.py --model cnn --epochs 12 --seeds 323 101 202 303 404
python train_nn.py --model convnext_tiny --epochs 12 --seeds 323 101 202 303 404
python compare.py
python extra_analysis.py results
```

- Без `--epochs` CNN навчається 15 епох, ConvNeXt-Tiny 5. Для відтворення звіту вказуйте `--epochs 12`.
- Датасет (~90 МБ) завантажується автоматично в `data/` при першому запуску.
- Для ConvNeXt-Tiny потрібен GPU (звіт отримано в Google Colab, GPU T4). Якщо не вистачає пам'яті: `--batch 32` або `--model resnet18`.
- Перед запуском з іншими seed очистіть `results/`, інакше `compare.py` об'єднає старі й нові файли.
- Швидка перевірка: `--seeds 101 --epochs 1`.

## Головні результати (тест, середнє за 5 seed)

| Модель | Accuracy | F1 macro | Параметри | Навчання, с |
|---|---|---|---|---|
| Random Forest | 0.6695 | 0.6534 | - | 87.3 (CPU) |
| CNN з нуля | 0.9285 | 0.9260 | 242 826 | 28.5 (T4) |
| ConvNeXt-Tiny | 0.9860 | 0.9857 | 27 827 818 | 484.1 (T4) |

Деталі, обмеження й обговорення: у звіті.