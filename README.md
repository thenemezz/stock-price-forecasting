# Предсказание движения цен акций по текстовым данным

Годовой проект группы 132. Проверяем, помогают ли новости и обсуждения инвесторов предсказывать рост или падение цен акций.

## Команда

- Агеева Ксения Артемовна – https://github.com/ksuysshaa
- Карпиевич Сергей Алексеевич – https://github.com/thenemezz

Куратор: Алексеев Леонид.

## Что сделано

Подготовлен общий EDA по трём источникам:

- новости – 842 347 публикаций за 1 января – 12 октября 2026 года, из них 16 993 новости
  с упоминаниями семи компаний: SBER, GAZP, LKOH, ROSN, GMKN, NVTK и YDEX;
- комментарии инвесторов с форума Smart-Lab – 986 188 сообщений по 209 акциям
  за 8 ноября 2021 – 8 ноября 2026 года;
- дневные котировки MOEX по этим семи акциям и индексу IMOEX.

Проверены пропуски, ошибки, повторы и выбросы в каждом источнике. Цель – направление
цены от открытия до закрытия следующей торговой сессии. Новости и комментарии сведены
в таблицу «акция × торговый день» и сопоставлены с целью. В третьем чекпойнте
оценили классические модели и сравнили TF-IDF с эмбеддингами заголовков Laya.

## Чекпойнт 4. Сервис на FastAPI

Сервис принимает заголовки по одной акции перед торговой сессией и прогнозирует,
будет ли цена закрытия выше (`up`) или ниже (`down`) цены открытия.
Тикер нужен для истории. На прогноз влияют только переданные заголовки.

В `POST /forward` можно выбрать модель из раздела 13 `ML.ipynb`.

| Поле `model` | Как обрабатываются заголовки | Balanced accuracy на тесте |
|---|---|---|
| `tfidf` (по умолчанию) | TF-IDF по объединённому тексту | 0,5032 |
| `laya` | [Laya](https://huggingface.co/convaiinnovations/laya-multilingual) кодирует каждый заголовок отдельно, затем сервис усредняет векторы | 0,5351 |

В обоих случаях направление предсказывает логистическая регрессия. При сборке
`train.py` обучает два классификатора на 964 примерах из `train`. Для Laya он
использует готовые эмбеддинги из архива чекпойнта 3. Сама нейросеть заморожена.
При запросе она обрабатывает новые заголовки локально на CPU. Результаты на
210 тестовых примерах близки к постоянному прогнозу (0,5). Это учебный сервис.

### Запуск

Нужны Docker Compose v2 и OpenSSL. При первой сборке Docker скачает CPU-версию
PyTorch и файлы Laya (около 678 МБ) с Hugging Face. Версия Laya и контрольные
суммы SHA-256 взяты из отчёта чекпойнта 3. Для запуска сервиса после сборки
доступ к Hugging Face не нужен. Запустите сервис из корня проекта.

```bash
if [ ! -f .env ]; then
  (umask 077 && printf 'JWT_SECRET=%s\nPOSTGRES_PASSWORD=%s\n' \
    "$(openssl rand -hex 32)" "$(openssl rand -hex 24)" > .env)
fi
docker compose up -d --build --wait
```

Переменные для Compose перечислены в `.env.example`. При каждом старте
контейнер API выполняет `alembic upgrade head` перед запуском Uvicorn.
Первая миграция сохраняет пользователей и прогнозы из предыдущих версий
сервиса. Записям без поля `model` она присваивает `tfidf`.
Проверить текущую ревизию можно командой `docker compose exec api alembic current`.
При запуске без Docker задайте `DATABASE_URL` в окружении и выполните
`alembic upgrade head` из корня проекта до запуска приложения.

Откройте [Swagger UI](http://127.0.0.1:8000/docs). Создайте пользователя через
`POST /register`, затем отправьте те же данные в `POST /login`. В **Authorize**
вставьте только значение `access_token`. JWT действует один час.
В `POST /forward` укажите `"model": "laya"` или `"model": "tfidf"`. Если пропустить
поле, сервис применит TF-IDF. В `GET /info` перечислены доступные модели и тикеры.

### Пример через curl

Для примера нужны curl с поддержкой `--json` и Python 3 для чтения токена.

```bash
API=http://127.0.0.1:8000
curl -fsS "$API/health"
curl -fsS "$API/info"

CREDS=$(printf '{"username":"demo_%s","password":"%s"}' "$(openssl rand -hex 4)" "$(openssl rand -hex 12)")
curl -fsS "$API/register" --json "$CREDS"
TOKEN=$(curl -fsS "$API/login" --json "$CREDS" | python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')

curl -fsS "$API/forward" -H "Authorization: Bearer $TOKEN" \
  --json '{"ticker":"SBER","model":"tfidf","headlines":["Сбербанк увеличил чистую прибыль за квартал"]}'
curl -fsS "$API/forward" -H "Authorization: Bearer $TOKEN" \
  --json '{"ticker":"SBER","model":"laya","headlines":["Сбербанк увеличил чистую прибыль за квартал"]}'
curl -fsS "$API/history?ticker=SBER&model=laya&limit=5&offset=0" -H "Authorization: Bearer $TOKEN"
curl -fsS "$API/stats"
```

В ответе на прогноз будут `id`, `ticker`, `model`, время `created_at`, направление `direction`
и оценка вероятности роста `probability_up`. По `GET /history/{id}` доступны также
исходные заголовки. История видна только владельцу и отсортирована от новых записей
к старым. Фильтры `ticker` и `model` можно сочетать или пропустить. Параметр
`limit` задаёт размер страницы (1–100), `offset` — сколько записей пропустить.

Публичный `GET /stats` возвращает общую статистику за всё время сбора.
В `total_requests` входят успешные ответы и перенаправления (`successful_requests`),
а также ошибки 4xx и 5xx (`failed_requests`). Запросы к `/health`, `/stats` и
документации не учитываются. Среднее время ответа (`avg_ms`) и квантили
`p50_ms`, `p95_ms`, `p99_ms` указаны в миллисекундах. До первого запроса
эти четыре поля равны `null`. Для статистики в PostgreSQL сохраняются
только HTTP-статус и длительность каждого запроса.

`DELETE /history` безвозвратно удаляет прогнозы текущего пользователя по всем
тикерам и моделям. Для проверки используйте токен демо-аккаунта из примера.
После двух успешных прогнозов первый запрос вернёт `{"deleted_count":2}`,
второй — пустой список. Повторное удаление вернёт `{"deleted_count":0}`.

```bash
curl -fsS -X DELETE "$API/history" -H "Authorization: Bearer $TOKEN"
curl -fsS "$API/history" -H "Authorization: Bearer $TOKEN"
```

### Проверка сервиса и запуск тестов

Из корня проекта после запуска сервиса выполните

```bash
docker compose ps
docker compose exec api id -u
docker compose exec api alembic current
docker compose exec api alembic check
docker compose run --rm --build checks
```

Оба сервиса должны быть `healthy`. Контейнер API работает с UID `10001`.
Текущая ревизия — `0002 (head)`. Команда `alembic check` проверяет, что
ORM-модели соответствуют схеме базы. Последняя команда запускает Ruff,
mypy и pytest в отдельном контейнере. Инструменты разработки не входят
в образ сервиса.

Тесты API через TestClient используют отдельную временную схему PostgreSQL
для каждого теста. Alembic создаёт таблицы в ней, а после теста схема удаляется.
В этих тестах модель возвращает фиксированный прогноз. Два отдельных теста
проверяют реальные TF-IDF и Laya на контрольных примерах из чекпойнта 3.

Для локальной проверки без Docker в отдельном окружении Python 3.12 выполните

```bash
python -m pip install -r requirements-api.txt -r requirements-dev.txt
ruff check .
mypy
python -m pytest -q -rs
```

Без `TEST_DATABASE_URL` используется временная SQLite и тест квантилей
PostgreSQL пропускается. Без обученных файлов `*.joblib` пропускаются
соответствующие проверки моделей. Для полного прогона используйте Compose.

Чтобы сверить обе модели с контрольным примером из чекпойнта 3, выполните
`docker compose run --rm --no-deps -T api python - < tests/test_models.py`.

Остановить сервис можно командой `docker compose down`. История сохранится
в томе PostgreSQL. Сохраните локальный `.env` для следующих запусков.

### Структура сервиса

| Модуль | Назначение |
|---|---|
| `app/main.py` | Создание приложения, загрузка моделей и подключение маршрутов |
| `app/routes/` | HTTP-маршруты авторизации, прогнозов, истории, статистики и проверки готовности |
| `app/services/` | Регистрация, проверка JWT, создание прогнозов и управление историей |
| `app/repositories/` | Чтение и запись прогнозов, сохранение измерений и расчёт квантилей в PostgreSQL |
| `app/ml/` | Загрузка TF-IDF и Laya, обработка заголовков и расчёт вероятности роста |
| `app/middleware.py` | Измерение времени ответа и запись HTTP-статуса |
| `app/schemas.py` | Схемы запросов и ответов Pydantic |
| `app/database.py` | ORM-модели SQLAlchemy и сессии базы данных |

FastAPI передаёт сессию БД и текущего пользователя в обработчики через `Depends`.

## Файлы

- `EDA.ipynb` – анализ данных и подготовка цели.
- `ML.ipynb` – классические модели с исправленной очисткой комментариев и
  сравнение с нейросетевыми признаками из заголовков.
- `prices.csv` – дневные котировки MOEX.
- `practical_value.pdf` – практическая ценность проекта.

## Воспроизведение раздела Сергея на CPU

Для раздела 13 скачайте [архив воспроизведения](checkpoint3-laya-repro.tar.gz?raw=true)
и [контрольную сумму SHA-256](checkpoint3-laya-repro.tar.gz.sha256?raw=true).
Оба файла включены в репозиторий; после `git clone` они уже находятся рядом
с `ML.ipynb`.

Архив содержит готовые эмбеддинги и выборку
(`laya_embeddings.npz`, `sessions.jsonl`), отчёты подготовки и извлечения
(`prep_receipt.json`, `laya_extraction_receipt.json`), зафиксированный выбор
параметров и его метрики (`selection_frozen.json`, `validation_grid.csv`),
прогнозы и результаты (`predictions_validation.csv`, `predictions_test.csv`,
`comparison.csv`, `experiment_run.json`), зависимости (`cpu_requirements.txt`)
и код обучения (`checkpoint3_laya_eval.py`).

Команды рассчитаны на Linux с Python 3.12. Выполняйте их в каталоге с `ML.ipynb`.

```bash
sha256sum -c checkpoint3-laya-repro.tar.gz.sha256
tar -xzf checkpoint3-laya-repro.tar.gz
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r cpu_requirements.txt
```

Откройте `ML.ipynb` в Jupyter или VS Code, выберите ядро из `.venv` и
выполните кодовые ячейки раздела **«13. Нейросетевые признаки из заголовков —
Сергей»** по порядку. Рабочий каталог ядра должен совпадать с каталогом
ноутбука и распакованных файлов. Раздел запускается самостоятельно на готовых
эмбеддингах, поэтому для него не нужны исходные архивы текстов, веса Laya и GPU.
Ноутбук обучает логистическую регрессию с зафиксированными настройками и
сверяет пересчитанные прогнозы и метрики с сохранёнными результатами.

## Запуск EDA и классической части

1. Создать окружение в папке проекта и установить библиотеки:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install pandas numpy matplotlib seaborn scipy ipykernel scikit-learn nbformat nbconvert
   ```
2. Скачать с [Яндекс Диска](https://disk.360.yandex.ru/d/droYmMaRYbTZ5Q) архив новостей
   `papernews-FINAL-840k-2026-01-01_2026-10-12.jsonl.gz` и положить рядом с ноутбуком
   (распаковывать не нужно).
3. Скачать с [Яндекс Диска](https://disk.360.yandex.ru/d/l6HiQTYgogGf7A) архив комментариев
   `smartlab_comments_5y.csv.gz` и тоже положить рядом с ноутбуком без распаковки.
   Большие файлы в Git не хранятся.
4. Открыть `EDA.ipynb` или разделы 1–12 `ML.ipynb` в Jupyter, VS Code,
   PyCharm или Colab, выбрать ядро из `.venv` и выполнить ячейки по порядку.
