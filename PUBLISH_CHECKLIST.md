# Publish Checklist

## 1. Подготовка репозитория

- [ ] Репозиторий создан: `iglakovma/model-debugger`
- [ ] Добавлены `Topics` (пример):
  - `machine-learning`
  - `mlops`
  - `model-debugging`
  - `fairness`
  - `calibration`
  - `python`
  - `scikit-learn`
  - `pytorch`
- [ ] Заполнено `About` (короткое описание + website)
- [ ] Настроена Social preview image

## 2. Проверки качества

- [ ] `ruff check .`
- [ ] `pytest -q`
- [ ] Smoke-run CLI
- [ ] CI workflow зелёный в `Actions`

## 3. Публикация

- [ ] Создан тег `v0.1.0`
- [ ] Создан GitHub Release с release notes
- [ ] В README актуальные бейджи и ссылки

## 4. После публикации

- [ ] Пост в LinkedIn/Telegram с gif/скриншотами отчётов
- [ ] Сбор фидбэка через `Feature request`
- [ ] План v0.2.0 в milestone
