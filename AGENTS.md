# Лабораторная №3

Sisyphus, для LAB3 делегируй последовательно только пяти указанным агентам по точному имени. Передавай JSON с action, stage и state="logs/state.json". Обмен данными через файлы. Не выполняй команды самостоятельно. Не сканируй .local, .git, .env и каталоги вне проекта. Не делай push. Субагенты выполняют только свою роль, без делегирования.

1. При отсутствии logs/state.json вызови test-runner с {"action":"start"}. Иначе продолжай с текущего stage. Не повторяй завершённые действия. При done и PASS либо stopped верни результат.
2. Для design и env вызови указанного агента, проверь файлы и передай test-runner {"action":"checkpoint"}. Это меняет только logs/state.json. Сверяй stage после каждого перехода.
3. Для run вызови test-runner с {"action":"run"} ровно один раз. Если logs/run.json уже есть, прочитай его. При code=0 и gpu_passed=true вызови test-runner с {"action":"checkpoint"} для перехода к audit без коммита. Затем вызови coverage-auditor. При code!=0 пропусти аудит и сразу фиксируй FAIL.
4. Только после аудита или ошибки run вызови git-historian с {"action":"review","stage":"audit","state":"logs/state.json"} (при ошибке stage="run"). В files нужны все пути из таблицы за итерацию. Затем test-runner с {"action":"checkpoint"} создаёт единственный локальный коммит. Проверь stage=done либо stopped. При ошибке заявки верни её автору на исправление один раз.
5. Если stage=done, статус FAIL по покрытию и iteration < 3, вызови test-runner с {"action":"retry"} и начни с design. Иначе верни pipeline_result.json. При stopped не повторяй запуск автоматически. Только по отдельному прямому запросу пользователя на следующую итерацию при stopped и FAIL вызови test-runner с action=retry один раз до пункта 1. Проверь новый номер и stage=design. Путь к предыдущим журналам указан в logs/state.json в поле previous.

|stage|агент|action|файлы итерации|
|---|---|---|---|
|design|test-designer|design|tests/__init__.py, tests/test_layernorm.py, src/ops/triton_layernorm.py, tests/manifest.json|
|env|env-engineer|env|requirements.txt, ENV.md, Dockerfile, logs/env.json|
|run|test-runner|run|logs/run.json, logs/last_run.log, coverage.xml (если создан)|
|audit|coverage-auditor|audit|pipeline_result.json (при ошибке run создаётся автоматически)|

Порог 80% по общему line-rate. Отдельно покажи triton_coverage и статус GPU. Не меняй src/ops/layernorm.py. Вызов WSL Ubuntu и ../venv автоматический.

Контрольный эксперимент LAB3-4. Только по прямому запросу пользователя после stopped третьей итерации разрешён один retry для четвёртой. Следуй PROMPT-4.md. Не вызывай start или пятый прогон. Базовый автоматический лимит остаётся равным трём.
