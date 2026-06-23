# План: MRZ для RussianDocsOCR

Рабочий репозиторий библиотеки: [VictorDohod/RussianDocsOCR](https://github.com/VictorDohod/RussianDocsOCR)  
Оригинал (upstream): [protei300/RussianDocsOCR](https://github.com/protei300/RussianDocsOCR)

API-обёртка: `project_passport` (FastAPI, без дублирования логики MRZ в `app/`).

---

## Нормативная база

См. **[docs/MRZ_RF_NORMATIVE.md](docs/MRZ_RF_NORMATIVE.md)** — правила МЧЗ для всех актуальных паспортов РФ.

## Цель

Добавить в библиотеку выделение зоны **машиночитаемой записи (МЧЗ)** и парсинг для **внутреннего паспорта РФ** по приказу ФМС № 279 / МВД № 773 (формат **PN**, 2 строки × 44 символа).

**В scope:** `intpassport_2011` (паспорт с 01.07.2011, МЧЗ на 3-й странице).  
**Вне scope:** `intpassport_1997` (МЧЗ нет), `extpassport_*` (другой формат — ICAO TD3, отдельный парсер).

---

## Git-настройка

### 1. Переключить локальный `RussianDocsOCR` на форк

```bash
cd RussianDocsOCR
git remote -v
git remote rename origin upstream   # если origin ещё указывает на protei300
git remote add origin https://github.com/VictorDohod/RussianDocsOCR.git
git fetch origin
git checkout main
git branch --set-upstream-to=origin/main main
```

### 2. Ветка для разработки

```bash
git checkout -b feature/mrz
```

### 3. Установка в проект

```bash
cd ..
source .venv/bin/activate
pip install -e ./RussianDocsOCR
```

Коммиты MRZ — в форк. При необходимости синхронизация с upstream:

```bash
git fetch upstream
git merge upstream/main
```

---

## Архитектура

```
Изображение
  → Angle90
  → DocType
  → (если intpassport_2011) DocDetector
  → MRZ Detector      ← новый этап
  → MRZ OCR           ← новый этап
  → MRZ Parser        ← новый этап
  → TextFields + OCR  ← существующий пайплайн
  → full_report + ключ "MRZ"
```

Новые модули (внутри библиотеки):

```
russian_docs_ocr/document_processing/processing/
  mrz_detector.py   # выделение зоны MRZ на выровненном документе
  mrz_reader.py     # OCR строк MRZ
  mrz_parser.py     # парсинг формата PN (внутренний паспорт) + КЦ 7-3-1
```

Изменения в существующих файлах:

- `pipeline/pipeline.py` — этап `_mrz`, флаг `read_mrz=True`, свойство `mrz` в `PipelineResults`, ключ `"MRZ"` в `full_report`
- `tests/` — юнит- и интеграционные тесты

Изменения в API (`project_passport`):

- `app/schemas.py` — поле `mrz` в `OCRResponse`
- `app/main.py` — прокинуть `report.get("MRZ")`

---

## Этапы

### Этап 0. Подготовка

- [ ] Переключить `remote` на форк VictorDohod
- [ ] Создать ветку `feature/mrz`
- [ ] Собрать тестовые фото загранпаспортов (10–20 шт., разное качество)
- [ ] Зафиксировать целевой формат ответа (см. ниже)

**Целевой JSON:**

```json
{
  "MRZ": {
    "raw": [
      "PNRUSIVANOV<<IVAN<SERGEEVICH<<<<<<<<<<<<<<",
      "4601234561RUS9001012M<<<<<<1100620770120<34"
    ],
    "parsed": {
      "document_type": "PN",
      "country": "RUS",
      "surname": "ИВАНОВ",
      "given_names": "ИВАН СЕРГЕЕВИЧ",
      "passport_series": "4601",
      "passport_number": "123456",
      "birth_date": "1990-01-01",
      "sex": "M",
      "issue_date": "2010-06-20",
      "department_code": "770120"
    },
    "checksum_valid": true
  }
}
```

---

### Этап 1. Парсер МЧЗ внутреннего паспорта (без картинок)

**Файл:** `mrz_parser.py`  
**Норматив:** [docs/MRZ_RF_NORMATIVE.md](docs/MRZ_RF_NORMATIVE.md) § 2

- [ ] Парсинг 2 строк по 44 символа (формат `PN`)
- [ ] Обратная транслитерация ФИО (модернизированный клер)
- [ ] Извлечение: серия/номер, дата рождения, пол, дата выдачи, код подразделения
- [ ] Проверка 5 контрольных цифр (веса 7-3-1, mod 10)
- [ ] Заключительная КЦ по позициям 1–10, 14–20, 22–28, 29–43

**Тесты:** `tests/test_mrz_parser.py` — пример из приказа ФМС № 279 (`4601234561RUS5105092M...`).

**Критерий готовности:** тесты парсера зелёные, без зависимости от изображений.

---

### Этап 2. Выделение зоны MRZ

**Файл:** `mrz_detector.py`

**Подход (итеративно):**

1. **MVP:** обрезка нижних 12–18% выровненного изображения после `DocDetector`
2. **Улучшение:** OpenCV — бинаризация, морфология, поиск 2 горизонтальных полос похожей ширины
3. **Опционально позже:** отдельная ML-модель или `passporteye` для локализации

- [ ] Функция `detect_mrz_zone(image: np.ndarray) -> np.ndarray | None`
- [ ] Возврат crop-а с 2 строками MRZ (или `None` если не найдено)

**Тесты:** `tests/test_mrz_detector.py` — на тестовых фото из `samples/` или локальной папки `testdata/`.

**Критерий готовности:** на большинстве тестовых фото зона MRZ вырезается корректно.

---

### Этап 3. OCR MRZ

**Файл:** `mrz_reader.py`

- [ ] Разбить crop на 2 строки
- [ ] Распознать текст (варианты: `OCREngNums` из библиотеки / Tesseract OCR-B / `passporteye`)
- [ ] Постобработка символов: `O→0`, `I/l→1`, `S→5`, `B→8`, удаление пробелов
- [ ] Приведение к 44 символам на строку (дополнение `<`)

**Тесты:** `tests/test_mrz_reader.py` — на синтетических crop-ах и реальных фото.

**Критерий готовности:** `raw` строки читаются с допустимой точностью для последующего парсинга.

---

### Этап 4. Интеграция в Pipeline

**Файл:** `pipeline/pipeline.py`

- [ ] Параметр `read_mrz: bool = True` в `Pipeline.__call__`
- [ ] Запуск `_mrz` только для `intpassport` после `DocDetector`
- [ ] Свойство `PipelineResults.mrz`
- [ ] Ключ `"MRZ"` в `full_report`
- [ ] Замер времени в `Timings` (например, `mrz`)

**Тесты:** `tests/test_mrz_integration.py` — полный прогон пайплайна на тестовом изображении.

**Критерий готовности:** `result.full_report["MRZ"]` возвращается для загранпаспорта.

---

### Этап 5. API

**Файлы:** `app/schemas.py`, `app/main.py`

- [ ] Поле `mrz: Optional[Dict[str, Any]]` в `OCRResponse`
- [ ] Прокинуть из `report.get("MRZ")` без дополнительной обработки

**Критерий готовности:** `POST /api/v1/recognize` возвращает блок `mrz` для загранпаспорта.

---

### Этап 6. Доработка и сверка

- [ ] Сравнить поля MRZ с полями обычного OCR (`Licence_number`, `Birth_date`, `Last_name_en` и т.д.)
- [ ] Добавить в ответ флаг `mrz_ocr_match` (совпадает ли номер/дата с визуальным OCR)
- [ ] Обработка ошибок: MRZ не найден / checksum невалиден — не падать, возвращать `null` или `error` в блоке MRZ
- [ ] Обновить README форка — раздел про MRZ

---

## Зависимости (решить на этапе 3)

| Вариант | Плюсы | Минусы |
|---------|-------|--------|
| Свой OCR + парсер | Минимум зависимостей, полный контроль | Больше кода |
| `passporteye` | Locate + OCR + parse из коробки | Тяжёлая зависимость |
| `readmrz` | Только парсинг | Нужен свой детектор/OCR |

**Рекомендация:** этап 1 — свой парсер; этап 3 — начать с `OCREngNums`, при низком качестве подключить `passporteye`.

---

## Порядок работ (кратко)

| # | Этап | Оценка |
|---|------|--------|
| 0 | Git + тестовые данные | 0.5 дня |
| 1 | Парсер TD3 + тесты | 1 день |
| 2 | Детектор зоны MRZ | 1–2 дня |
| 3 | OCR MRZ | 1 день |
| 4 | Интеграция в Pipeline | 1 день |
| 5 | API | 0.5 дня |
| 6 | Сверка и полировка | 1 день |

**Следующий шаг:** Этап 0 (remote на форк) → Этап 1 (парсер TD3).

---

## Чеклист перед merge в main форка

- [ ] Все тесты `pytest tests/` проходят
- [ ] MRZ не ломает обработку других типов документов
- [ ] Нет регрессии существующего OCR
- [ ] README обновлён
- [ ] Коммиты в ветке `feature/mrz`, PR в свой `main`
