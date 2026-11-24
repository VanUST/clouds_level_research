# Архив v1 (`archive/v1/`)

**Заморозка:** тег `v1-frozen-2026-11-24` на коммите
`d6d675da5b3a4be3df86c7f72000216438639011` — это v1 в прежнем виде: `src/clouds` лежал в
корне, документация и эксперименты — рядом. Перенос в `archive/v1/` — следующий коммит; тег
не переставлен намеренно, он фиксирует v1 до переноса.

## Что где лежит

| путь | что |
|---|---|
| `archive/v1/src/clouds/` | пакет v1 как есть (config, sources, matching, geometry, clustering, estimation, pipeline, provenance) |
| `archive/v1/main.py` | точка входа v1 |
| `archive/v1/tools/` | CLI v1 (`evaluate.py`, `run_info.py`, `compare_calibrations.py`, `matchers.py`, `sample_archives.py`, `dataset_dates.py`) |
| `archive/v1/configs/` | конфиги и реестр калибровок (`configs/calib/*.json`) |
| `archive/v1/experiments/` | все эксперименты v1, кроме `gt/` |
| `archive/v1/docs/results/`, `docs/runbooks/`, `docs/report/`, `docs/plan/w1-calibration.md` | документация v1 |

Осталось в корне репозитория и к архиву не относится: `experiments/gt/` (исследования
этой сессии), `docs/research/`, `docs/data/`, `docs/plan/` (кроме `w1-calibration.md`),
`docs/` (briefing, deprecation-map, repro, review, README), `paper/`, `papers/`, `references/`.

## Как запустить v1 из архива

```
$ cd archive/v1
$ python main.py --help                      # rc=0: путь к src вычисляется от __file__
$ python main.py --config configs/paper_dlcp2026_roll.yaml --task <task>
$ pip install -e ../..                       # из корня репозитория: pyproject -> archive/v1/src
$ python -c "import clouds.pipeline.analyze, clouds.matching.matchers, clouds.sources.archive, \
    clouds.sources.ceilometer, clouds.config.load; print('ok')"   # rc=0 после установки
```

Пакет объявлен в корневом `pyproject.toml`: `packages = [{ include = "clouds", from =
"archive/v1/src" }]`. Без установки импорт работает через `PYTHONPATH=src` из `archive/v1`;
`main.py` и `tools/*` добавляют `src` в `sys.path` сами.

## Что переиспользует новый конвейер

Пути — относительно `archive/v1/`:

| что | где | зачем |
|---|---|---|
| поиск и спаривание кадров | `src/clouds/sources/images.py:51` — `find_pairs_in_window` | пары по ближайшей метке, допуск ±2 s |
| распаковка архивов | `src/clouds/sources/archive.py:345` — `materialize`; `:394` — `discover_archives` | 7z по дням, окно UTC |
| матчер | `src/clouds/matching/matchers.py:1001` — `create_matcher` | RoMa и kornia LoFTR как есть |
| разбор DOL-2 | `src/clouds/sources/ceilometer.py:73` — `parse_ceilometer_log` | оба диалекта файлов |
| конфиг | `src/clouds/config/load.py:73` — `load_config` | чтение YAML |

## Что не переиспользуется

- `clouds.pipeline` — выбор числа из распределения;
- `clouds.clustering` — кластеризация в пространстве смещений;
- `clouds.geometry.triangulation` — прямая триангуляция без модели поля;
- `clouds.estimation` — скалярные оценки высоты.

Новый код — `src/cbh/`; импорт из `clouds` разрешён только по таблице выше.

## Граница

`archive/v1/src/clouds/` не получает функциональных изменений. Разрешены только исправления,
без которых перестают воспроизводиться числа `archive/v1/docs/results/README.md`. Если правка
меняет хотя бы одно число — это новая версия, ей место в `src/cbh/`.

## Проверка

```
$ cd archive/v1 && python main.py --help                     # rc=0
$ python -c "import clouds.pipeline.analyze, clouds.matching.matchers; print('ok')"   # ok
$ git rev-parse v1-frozen-2026-11-24                        # d6d675d… (до переноса)
```
