# ENV.md — Lab 3 LayerNorm

## Версии

| Компонент   | Версия   |
|-------------|----------|
| Python      | 3.14.4   |
| torch       | 2.15.0   |
| triton      | 3.9.0    |
| pytest      | 9.2.0    |
| pytest-cov  | 7.1.0    |

Средная среда: WSL Ubuntu, venv на `/mnt/d/Labs/Semester3/Chernobaev/venv/bin/python`.
GPU: RTX 3070 Ti, CUDA toolkit `cu132` (torch 2.15.0+cu132).

---

## Запуск на CPU (WSL Ubuntu)

```bash
/mnt/d/Labs/Semester3/Chernobaev/venv/bin/python -m pytest \
    -v --cov=src --cov-report=term-missing --cov-report=json:logs/run.json \
    --cov-report=xml:coverage.xml tests/ > logs/last_run.log 2>&1
```

GPU-тест `test_triton_layernorm_cuda_matches_torch` будет пропущен через `pytest.skip`,
поскольку CUDA-устройство отсутствует.

### Сборка Docker (CPU)

```bash
docker build -t lab3-layernorm:cpu .
docker run --rm lab3-layernorm:cpu
```

---

## GPU в Colab / Kaggle

### Colab

1. Меню → Runtime → Change runtime type → Hardware accelerator: **T4 / V100**.
2. Установите зависимости и клонируйте репозиторий:

```bash
pip install torch==2.15.0+cu132 triton==3.9.0 pytest==9.2.0 pytest-cov==7.1.0 --index-url https://download.pytorch.org/whl/cu132
git clone <repo_url>
cd Lab3
```

3. Запустите тесты:

```bash
python -m pytest -v --cov=src --cov-report=xml:coverage.xml \
    --cov-report=json:logs/run.json tests/ > logs/last_run.log 2>&1
```

4. Выгрузка результатов:
   - Откройте панель Files (📁 слева), скачайте `coverage.xml`, `logs/run.json`, `logs/last_run.log`.

### Kaggle

1. Settings → Accelerator: **GPU T4 x2**.
2. В New Notebook выполните те же команды установки и запуска, что для Colab.
3. Скачайте артефакты через tab Output → Files → Download.

---

## Что сохраняется в `/logs/`

| Файл           | Описание                                          |
|----------------|---------------------------------------------------|
| `logs/run.json`    | JSON с line-rate, branch-rate, долями покрытия для каждого файла, флаг `gpu_passed`. |
| `logs/last_run.log`| Полный stdout/stderr pytest.                      |
| `coverage.xml`     | Coverage в формате Cobertura (для CI/CD).         |

---

## CUDA

Тритон-ядро требует CUDA ≥ 12.2; используется сборка `cu132` (torch 2.15.0).
Интеграция Triton Inference Server не требуется.
