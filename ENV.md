# ENV.md — Lab 3 LayerNorm

## Версии

| Компонент | Версия  |
|-----------|---------|
| Python    | 3.11+   |
| torch     | 2.15.0  |
| triton    | 3.9.0   |
| pytest    | 9.2.0   |
| pytest-cov| 7.1.0   |

## Запуск на CPU (WSL Ubuntu)

```bash
/mnt/d/Labs/Semester3/Chernobaev/venv/bin/python -m pytest \
    -v --cov=src --cov-report=term-missing tests/
```

GPU-тест `test_triton_layernorm_cuda_matches_torch` будет пропущен через `pytest.skip`.

## GPU в Colab / Kaggle

1. Включите GPU-акселератор (Runtime → Change runtime type → T4 / V100).
2. Установите зависимости:

```bash
pip install torch==2.15.0 triton==3.9.0 pytest==9.2.0 pytest-cov==7.1.0
git clone https://github.com/<repo>/Lab3.git
cd Lab3
```

3. Запустите тесты:

```bash
python -m pytest -v --cov=src --cov-report=xml coverage.xml tests/
```

4. Выгрузка результатов:
   - **coverage.xml** — скачайте из директории проекта как артефакт покрытия.
   - **logs/run.json** — JSON с долями покрытых строк и флагом `gpu_passed`.
   - **logs/last_run.log** — полный лог pytest.

Всё содержимое `/logs/` доступно для выгрузки через интерфейс ноутбука
(Colab Files panel → Download / Kaggle Artifacts).

## CUDA

Тритон-ядро требует CUDA ≥ 12.2; сборка с `cu132`.
Интеграция Triton Inference Server не требуется.
