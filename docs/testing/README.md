# Материалы проверки
[Глава 3](../report/chapter3.md) · [План](plan.md) · [Сценарии](scenarios.md) · [Тест-кейсы](test_cases.md) · [Покрытие проекта](pytest.txt) · [Покрытие ml_core](coverage_ml.txt) · [Отклик](performance.md) · [Валидация](validation.md) · [Юзабилити](usability.md)


## Повторение
Выполнить в корне проекта после установки requirements.txt. Нужна PostgreSQL с правом создания тестовой базы. Для тестов используются отдельные временные загрузки. При запуске через Docker результаты измерений сохраняются в /tmp контейнера.
```powershell
docker compose up -d --build --wait
docker compose exec -T -e COVERAGE_FILE=/tmp/coverage web python -m pytest -q --cov=. --cov-report=term-missing --cov-fail-under=60
docker compose exec -T -e COVERAGE_FILE=/tmp/coverage web python -m coverage report --include="ml_core/*" --fail-under=80
docker compose exec -T -e CHECK_DIR=/tmp/measurements web python -m pytest -s -q scripts/measure_checkpoint.py
docker compose cp web:/tmp/measurements ../measurements
```
Замеры запускаются отдельно, чтобы сбор покрытия не влиял на время. При работе без Docker переменная CHECK_DIR задаёт каталог для новых измерений. По умолчанию файлы замеров и графики будут обновлены в docs/testing/. Таблицы Markdown содержат снимок первого эксперимента, при замене данных их следует обновить.
