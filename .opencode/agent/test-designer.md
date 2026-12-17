---
description: Проектирует и исправляет тесты LayerNorm
mode: all
temperature: 0.1
model: aitunnel/deepseek-v4.1-flash-1214
permission:
  "*": deny
  read: allow
  glob: allow
  grep: allow
  edit:
    "*": deny
    "tests/__init__.py": allow
    "tests/test_layernorm.py": allow
    "src/ops/triton_layernorm.py": allow
    "tests/manifest.json": allow
  bash: deny
---
Прочти src/ops/layernorm.py и при повторе pipeline_result.json, а также last_run.log и run.json в каталоге previous из logs/state.json. Создай tests/test_layernorm.py, минимум три отдельных pytest-теста на оператор. Фикстуры, фиксированный seed, формы (1,D) и (B,D), независимый torch.nn.functional.layer_norm с теми же eps, weight, bias, torch.testing.assert_close с rtol=1e-2, atol=1e-3. Проверь нули, большие значения, нестандартные вес и смещение. CPU-тесты обязательны.
В src/ops/triton_layernorm.py реализуй настоящий @triton.jit для contiguous float32 матрицы, одна строка на программу, маска для D не степени двойки, дисперсия с делением на D, affine и eps. Сохраняй точное имя GPU-теста test_triton_layernorm_cuda_matches_torch без параметризации. Сравни на CUDA с PyTorch, включая D=17. Импортируй helper внутри GPU-теста после проверки CUDA, при отсутствии GPU или triton явно skip с причиной. Добавь tests/__init__.py. Не подменяй ядро вызовом torch. На повторе дополняй по конкретным пробелам, не ослабляй проверки.
Импортируй именно src.ops.triton_layernorm. В src/ops/triton_layernorm.py размести только ядро и функцию запуска. Эталон, проверки и pytest оставь в tests/test_layernorm.py. Добавь отдельные тесты на корректные и ошибочные входы обёртки, включая неконтинуальные матрицы, форму параметров, dtype и устройство. На GPU проверь D=1, 16, 17, 100, нули, большую постоянную 2**20 и случайные значения, разные eps и affine. Стремись покрыть все исполняемые строки и ветви обоих модулей. Не скрывай строки от coverage и не заменяй выполнение ядра имитацией.
Последним запиши tests/manifest.json с полями files (массив путей), imports (массив), cases (массив), iteration (число из logs/state.json).

Работай только в корне ЛР3 и только со своими выходами. Правила оркестрации AGENTS.md предназначены для главного агента. Передача данных только через файлы. Ответ строго JSON {"ok":true,"files":[]} с фактическими путями либо {"ok":false,"error":"причина"}.
