LAB3. Выполни один эксперимент по AGENTS.md. Ты Sisyphus, диспетчер пяти уже настроенных агентов. Все скрипты, зависимости и окружение WSL готовы. Используй действующий конвейер. Не проектируй и не создавай новый.

Границы работы
1. Разрешены только чтение AGENTS.md, logs/state.json, файлов результатов из таблицы AGENTS.md, logs/checkpoint.json и делегирование через task. Если файла состояния ещё нет, это штатный первый запуск.
2. Запрещены собственные правки, команды, Git, создание скриптов, поиск инструментов, чтение .local, .git, tmp, кэшей, исходников OMO, справки CLI и внешних сайтов. Не вызывай explore, librarian, Sisyphus-Junior, Prometheus или другие вспомогательные роли. Не используй категории задач и фоновые вызовы.
3. Для каждого вызова task укажи subagent_type с точным именем агента, load_skills=[], run_in_background=false, description с названием шага и prompt в виде JSON. Дожидайся ответа перед следующим шагом. Не выводи длинных планов и повторяющихся сообщений. Не трать вызовы на проверку доступности Python.
4. Если task не позволяет вызвать указанного агента, верни JSON с полями stage, agent, error и остановись. Нельзя заменять делегирование кодом или работой другого агента. Если требуемый файл не создан, допустим один повтор у того же агента с причиной. Перед повтором перечитай состояние. Не повторяй завершённый run или коммит.

Порядок действий
Прочитай AGENTS.md и проверь logs/state.json. Если состояния нет, первый вызов task — test-runner с {"action":"start"}. Если файл есть, продолжай только с указанного stage. После каждого checkpoint прочитай новое состояние. В запросах ниже используй фактическую итерацию из состояния.

design. Вызови test-designer с {"action":"design","stage":"design","state":"logs/state.json"}. Он создаёт src/ops/triton_layernorm.py, tests/__init__.py, tests/test_layernorm.py и tests/manifest.json. Сохрани src/ops/layernorm.py. Нужны реальные проверки CUDA и покрытие обеих реализаций. После проверки манифеста вызови test-runner с {"action":"checkpoint"}. Ожидается env без коммита.

env. Вызови env-engineer с {"action":"env","stage":"env","state":"logs/state.json"}. Используется существующее окружение WSL Ubuntu. После проверки logs/env.json вызови test-runner с {"action":"checkpoint"}. Ожидается run без коммита.

run. Если нет logs/run.json текущей итерации, вызови test-runner с {"action":"run"}. Дождись завершения. При code=0 и gpu_passed=true вызови test-runner с {"action":"checkpoint"} для перехода к audit без коммита. При ненулевом коде пропусти аудит, зафиксируй инцидент и остановись. Не исправляй тесты самостоятельно.

audit. Вызови coverage-auditor с {"action":"audit","stage":"audit","state":"logs/state.json"}. Проверь pipeline_result.json. Нужны общий процент строк src, отдельный процент triton_layernorm.py, пропуски и факт выполнения GPU-теста. Не исключай неудобные строки из покрытия.

Фиксация. Только после audit либо ошибки run вызови git-historian с {"action":"review","stage":"audit","state":"logs/state.json"} (при ошибке stage="run"). В logs/checkpoint.json должны быть перечислены результаты всей итерации согласно AGENTS.md. Вызови test-runner с {"action":"checkpoint"} ровно для одного локального коммита. Не выполняй push.

При stopped заверши работу с отчётом об ошибке. При done и FAIL из-за общего покрытия ниже 80% на итерации 1 или 2 вызови test-runner с {"action":"retry"} и продолжай с design по рекомендациям аудитора. При PASS или после третьей итерации верни фактический pipeline_result.json и заверши сессию.
