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

При сборке Docker проверяет SHA-256 архива из чекпойнта 3 и запускает `train.py`.
Скрипт обучает TF-IDF и логистическую регрессию на 964 строках `train` с настройками
из раздела 13 `ML.ipynb`. FastAPI загружает модель один раз при старте.
Для новых заголовков достаточно CPU. На тесте balanced accuracy составила 0,5032,
что близко к постоянному прогнозу (0,5). Это учебный пример.

### Запуск

Нужны Docker Compose v2 и OpenSSL. В корне проекта выполните команды
для создания локальных секретов и запуска API с PostgreSQL.

```bash
if [ ! -f .env ]; then
  (umask 077 && printf 'JWT_SECRET=%s\nPOSTGRES_PASSWORD=%s\n' \
    "$(openssl rand -hex 32)" "$(openssl rand -hex 24)" > .env)
fi
docker compose up -d --build --wait
```

Откройте [Swagger UI](http://127.0.0.1:8000/docs). Создайте пользователя через
`POST /register`, затем отправьте те же данные в `POST /login`. В **Authorize**
вставьте только значение `access_token`. JWT действует один час.
Теперь можно выполнить `POST /forward` и открыть свои результаты в `GET /history`.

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
  --json '{"ticker":"SBER","headlines":["Сбербанк увеличил чистую прибыль за квартал"]}'
curl -fsS "$API/history?ticker=SBER&limit=5&offset=0" -H "Authorization: Bearer $TOKEN"
```

В ответе на прогноз будут `id`, `ticker`, время `created_at`, направление `direction`
и оценка вероятности роста `probability_up`. По `GET /history/{id}` доступны также
исходные заголовки. История видна только владельцу и отсортирована от новых записей
к старым. Фильтр `ticker` необязателен, `limit` задаёт размер страницы (1–100),
`offset` — сколько записей пропустить.

Остановить сервис можно командой `docker compose down`. История сохранится
в томе PostgreSQL. Сохраните локальный `.env` для следующих запусков.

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
