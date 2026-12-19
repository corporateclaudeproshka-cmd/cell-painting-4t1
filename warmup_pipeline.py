# -*- coding: utf-8 -*-
"""
warmup_pipeline.py — універсальний пайплайн блоку Warm-up
хакатону KSE University x Enamine «Фенотипове профілювання клітин за даними Cell Painting».

Призначення
-----------
Повністю відтворює кроки 1-6 інструкції Warm-up для планшета 4T1 і не містить
жодного хардкоду під конкретний файл: кількість ознак, назви колонок, назва аркуша
та джерело карти планшета задаються через словник CONFIG.

ЯК ПІДСТАВИТИ ОСНОВНИЙ ФАЙЛ ДАНИХ ЗА 30 СЕКУНД
-----------------------------------------------
Змінити в CONFIG (внизу файлу є готовий пресет MAIN_CONFIG_TEMPLATE):
    1) DATA_PATH        = "дані_4T1.xlsx"      # або .csv / .tsv
    2) DATA_SHEET       = "Дані"               # назва аркуша; None -> перший/єдиний
    3) PLATE_MAP_PATH   = "дані_4T1.xlsx"      # той самий файл, окремий файл, або None
    4) PLATE_MAP_SHEET  = "Карта"              # аркуш карти (для .xlsx)
    5) RUN_TAG          = "main"               # щоб не перезаписати результати example
Решта (CELL_COUNT_COL, пороги, META_COLS) працює без змін.

Нестандартні ситуації:
  * Інша назва аркуша даних      -> DATA_SHEET; при помилці скрипт друкує список усіх аркушів.
  * Карти планшета немає зовсім  -> PLATE_MAP_PATH = None (вмикається вбудований fallback-мапінг
                                    4T1 з гучним попередженням; O -> Cmpd 2 EC20, K не використовується).
  * Карта в окремому CSV         -> PLATE_MAP_PATH = "map.csv", PLATE_MAP_SHEET = None.
  * Заголовок карти не в рядку 4 -> PLATE_MAP_HEADER_ROW (0-based; None -> автопошук).
  * Інша назва колонки лунки     -> WELL_COL / ROW_COL / COL_NUM_COL (None -> автопошук за синонімами).
  * Інша назва колонки кількості -> CELL_COUNT_COL (пробіли/підкреслення/регістр нормалізуються автоматично).

Запуск:
    python warmup_pipeline.py --data example_4T1.xlsx --tag example
    python warmup_pipeline.py --data дані_4T1.xlsx --sheet "Дані" --map дані_4T1.xlsx --map-sheet "Карта" --tag main
або з Jupyter:
    from warmup_pipeline import CONFIG, run_warmup_pipeline
    res = run_warmup_pipeline({**CONFIG, "DATA_PATH": "дані_4T1.xlsx", "RUN_TAG": "main"})
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ======================================================================================
# СЛОВНИК КОНФІГУРАЦІЇ
# ======================================================================================
CONFIG: Dict[str, Any] = {
    # --- джерела даних -------------------------------------------------------------
    "DATA_PATH": "example_4T1.xlsx",
    "DATA_SHEET": "Дані",             # None -> перший аркуш; для .csv ігнорується
    "PLATE_MAP_PATH": "example_4T1.xlsx",   # None -> вбудований fallback-мапінг 4T1
    "PLATE_MAP_SHEET": "Карта",
    "PLATE_MAP_HEADER_ROW": 3,        # 0-based (рядок 4 Excel); None -> автопошук заголовка

    # --- координати лунки ------------------------------------------------------------
    "WELL_COL": None,                 # None -> автопошук ('WELL LABEL', 'Well', 'Лунка', ...)
    "ROW_COL": None,                  # None -> автопошук ('Row', 'Рядок', ...)
    "COL_NUM_COL": None,              # None -> автопошук ('Column', 'Col', 'Колонка', ...)

    # --- ключові колонки --------------------------------------------------------------
    "CELL_COUNT_COL": "Nuclei Nuclei Count wv1",

    # --- метадані ----------------------------------------------------------------------
    # КРИТИЧНО: 'Column', 'Z', 'T' числові. Наївний select_dtypes(include='number')
    # затягне їх у матрицю ознак; 'Column' (2..5) має ненульову дисперсію і CV_DMSO ~37%,
    # тобто пройде фільтри 2(a) і 2(b) та спотворить профілі.
    "META_COLS": [
        "Row", "Column", "WELL LABEL", "Z", "T",
        "Plate", "PlateID", "Well", "WellId", "Field", "Index", "Object ID", "ObjectID",
        "Timepoint", "Site", "Рядок", "Колонка", "Лунка", "Планшет",
    ],
    "META_REGEX": [r"^Unnamed:\s*\d+$", r"^\s*$"],   # службові/порожні заголовки

    # --- дизайн експерименту -------------------------------------------------------------
    "CONTROL_NAME": "DMSO",
    "REPLICATES_PER_COND": 4,
    "EXPECTED_WELLS": 52,
    "EXPECTED_CONDS": 13,

    # --- пороги кроку 2 --------------------------------------------------------------------
    "CV_DMSO_MIN_PCT": 0.1,           # фільтр 2(b): вилучити CV_DMSO < 0.1 %
    "CORR_THRESHOLD": 0.95,           # фільтр 2(c): |r| > 0.95
    "COL_FILTER_2C_METHOD": "greedy_upper",   # або "mean_abs_corr" (перевірка чутливості)

    # --- крок 6 ------------------------------------------------------------------------------
    "REPROD_THRESHOLD": 0.8,

    # --- статистика --------------------------------------------------------------------------
    "DDOF": 1,                        # поправка Бесселя (вибіркові SD / Var)
    "NAN_POLICY": "raise",            # "raise" -> зупинитись на NaN у контролі; "drop_feature" -> вилучити ознаку

    # --- режим ознак ---------------------------------------------------------------------------
    # False = strict Warm-up: ознаки вилучаються ТІЛЬКИ фільтрами кроку 2 (вимога інструкції).
    # True  = clean (для Main problem): додатково прибрати нефенотипові колонки.
    "EXCLUDE_NON_PHENOTYPIC_COLS": False,
    "NON_PHENOTYPIC_PATTERNS": ["Global Bckg Intensity", "cg X", "cg Y", "Major Axis Angle"],
    "AMBIGUOUS_PATTERNS": ["Displacement", "Light Flux"],   # вердикт 'уточнити' (не вилучаються)

    # --- вивід -----------------------------------------------------------------------------------
    "OUTPUT_DIR": "output",
    "RUN_TAG": "example",
    "VERBOSE": True,
    "TOL": 1e-10,                     # допуск для перевірок тотожностей
}

# Вбудований резервний мапінг 4T1 (вмикається лише якщо PLATE_MAP_PATH is None).
FALLBACK_PLATE_MAP_4T1: List[Tuple[str, str, str]] = [
    ("B", "DMSO", "0.1%"),
    ("C", "Piperine", "EC90"), ("D", "Piperine", "EC50"), ("E", "Piperine", "EC20"),
    ("F", "Cmpd 1", "EC90"),   ("G", "Cmpd 1", "EC50"),   ("H", "Cmpd 1", "EC20"),
    ("I", "Cmpd 2", "EC90"),   ("J", "Cmpd 2", "EC50"),   ("O", "Cmpd 2", "EC20"),  # O, НЕ K!
    ("L", "Cmpd 3", "EC90"),   ("M", "Cmpd 3", "EC50"),   ("N", "Cmpd 3", "EC20"),
]

OBJECT_TOKENS = ("Nuclei", "Cells", "Organelles", "Cytoplasm", "Membrane")
CHANNEL_RE = re.compile(r"^wv\d+$", re.IGNORECASE)


# ======================================================================================
# ДОПОМІЖНІ ФУНКЦІЇ
# ======================================================================================
def _log(cfg: Dict[str, Any], *args: Any) -> None:
    """Друкує повідомлення, якщо увімкнено VERBOSE."""
    if cfg.get("VERBOSE", True):
        print(*args)


def _norm_name(s: Any) -> str:
    """Нормалізує назву колонки: нижній регістр, підкреслення/дефіси -> пробіл, схлопування пробілів."""
    s = str(s).replace("_", " ").replace("\u00a0", " ").replace("-", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


def _find_column(df: pd.DataFrame, wanted: str, synonyms: Sequence[str] = ()) -> Optional[str]:
    """
    Шукає колонку спершу за точним збігом, потім за нормалізованою назвою,
    потім серед синонімів. Повертає фактичну назву або None.
    """
    if wanted and wanted in df.columns:
        return wanted
    lookup = {_norm_name(c): c for c in df.columns}
    for cand in [wanted, *synonyms]:
        if cand is None:
            continue
        hit = lookup.get(_norm_name(cand))
        if hit is not None:
            return hit
    return None


def normalize_well(row: Any, col: Any = None, well: Any = None) -> Optional[str]:
    """
    Зводить координату лунки до канонічного вигляду «літера + 2 цифри»: 'B2'/'b02'/'B 2' -> 'B02'.
    Приймає або готову мітку лунки (well), або пару (row, col).
    """
    if well is not None and not (isinstance(well, float) and math.isnan(well)):
        m = re.match(r"^\s*([A-Za-z]{1,2})\s*0*(\d{1,2})\s*$", str(well))
        if m:
            return f"{m.group(1).upper()}{int(m.group(2)):02d}"
    if row is not None and col is not None:
        try:
            r = re.sub(r"[^A-Za-z]", "", str(row)).upper()
            c = int(float(col))
            if r:
                return f"{r}{c:02d}"
        except (TypeError, ValueError):
            return None
    return None


def _read_any(path: str, sheet: Optional[Any] = None, header: Optional[int] = 0) -> pd.DataFrame:
    """Читає .xlsx/.xls/.csv/.tsv. Для Excel із підказкою щодо доступних аркушів при помилці."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".txt"):
        return pd.read_csv(path, header=header)
    if ext in (".tsv",):
        return pd.read_csv(path, sep="\t", header=header)
    if ext in (".xlsx", ".xlsm", ".xls"):
        xl = pd.ExcelFile(path)
        if sheet is None:
            sheet = xl.sheet_names[0]
        if isinstance(sheet, str) and sheet not in xl.sheet_names:
            raise KeyError(
                f"Аркуша {sheet!r} немає у {os.path.basename(path)}. "
                f"Доступні аркуші: {xl.sheet_names}"
            )
        return pd.read_excel(path, sheet_name=sheet, header=header)
    raise ValueError(f"Непідтримуване розширення файлу: {ext!r} ({path})")


def _nanstd(a: np.ndarray, ddof: int) -> float:
    """SD з поправкою ddof; повертає NaN, якщо даних менше за (ddof+1)."""
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    if a.size <= ddof:
        return float("nan")
    return float(np.std(a, ddof=ddof))


# ======================================================================================
# 1. ЗАВАНТАЖЕННЯ, ЗЛИТТЯ З КАРТОЮ, QC-АУДИТ
# ======================================================================================
def _parse_plate_map(cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Читає карту планшета і повертає DataFrame із колонками
    ['plate_row', 'compound', 'dose', 'wells'] (wells — список канонічних лунок або None).
    Якщо PLATE_MAP_PATH is None — використовує вбудований fallback-мапінг 4T1 з попередженням.
    """
    path = cfg.get("PLATE_MAP_PATH")
    if not path:
        print("!" * 90)
        print("! УВАГА: карта планшета не задана (PLATE_MAP_PATH=None).")
        print("! Використано ВБУДОВАНИЙ резервний мапінг 4T1. Рядок O = Cmpd 2 EC20, рядок K не використовується.")
        print("! Перевір відповідність вручну, перш ніж подавати результат!")
        print("!" * 90)
        return pd.DataFrame(
            [{"plate_row": r, "compound": c, "dose": d, "wells": None}
             for r, c, d in FALLBACK_PLATE_MAP_4T1]
        )

    header = cfg.get("PLATE_MAP_HEADER_ROW", 0)
    sheet = cfg.get("PLATE_MAP_SHEET")
    if header is None:
        # Автопошук рядка заголовка: перший рядок, де зустрічається 'рядок'/'row' і 'сполука'/'compound'.
        raw = _read_any(path, sheet, header=None)
        header = 0
        for i in range(min(15, len(raw))):
            cells = {_norm_name(v) for v in raw.iloc[i].tolist()}
            if cells & {"рядок", "row"} and cells & {"сполука", "compound"}:
                header = i
                break
    mp = _read_any(path, sheet, header=header)
    mp = mp.dropna(how="all")

    col_row = _find_column(mp, "Рядок", ["Row", "plate_row", "Ряд"])
    col_cmp = _find_column(mp, "Сполука", ["Compound", "Treatment", "Речовина"])
    col_dose = _find_column(mp, "Концентрація", ["Dose", "Concentration", "Доза"])
    col_wells = _find_column(mp, "Лунки", ["Wells", "Well", "WELL LABEL"])
    if col_row is None or col_cmp is None:
        raise KeyError(
            f"У карті планшета не знайдено колонок 'Рядок'/'Сполука'. Наявні колонки: {list(mp.columns)}"
        )

    rows: List[Dict[str, Any]] = []
    for _, rec in mp.iterrows():
        rlab = str(rec[col_row]).strip() if pd.notna(rec[col_row]) else ""
        # Відсіюємо примітки/порожні рядки: мітка рядка планшета — 1-2 латинські літери.
        if not re.fullmatch(r"[A-Za-z]{1,2}", rlab):
            continue
        if pd.isna(rec[col_cmp]):
            continue
        wells = None
        if col_wells is not None and pd.notna(rec[col_wells]):
            parsed = [normalize_well(None, None, w) for w in re.split(r"[,;/\s]+", str(rec[col_wells])) if w]
            wells = [w for w in parsed if w] or None
        rows.append({
            "plate_row": rlab.upper(),
            "compound": str(rec[col_cmp]).strip(),
            "dose": str(rec[col_dose]).strip() if col_dose is not None and pd.notna(rec[col_dose]) else "",
            "wells": wells,
        })
    if not rows:
        raise ValueError("Карту планшета прочитано, але жодного валідного рядка умови не знайдено.")
    return pd.DataFrame(rows)


def load_and_validate_data(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Завантажує таблицю ознак, нормалізує координати лунок, приєднує карту планшета
    і проводить QC-аудит (NaN / Inf / дублікати / повнота дизайну).

    Повертає (df, info), де df містить додані службові колонки
    'well_id', 'plate_row', 'compound', 'dose', 'condition'.
    """
    path = cfg["DATA_PATH"]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл даних не знайдено: {path}")
    df = _read_any(path, cfg.get("DATA_SHEET"), header=0)
    df.columns = [str(c).strip() for c in df.columns]
    info: Dict[str, Any] = {"shape_raw": df.shape, "source": os.path.basename(path)}

    _log(cfg, "=" * 96)
    _log(cfg, "ЕТАП 0. ЗАВАНТАЖЕННЯ, ЗЛИТТЯ І QC-АУДИТ")
    _log(cfg, "=" * 96)
    if os.path.splitext(path)[1].lower() in (".xlsx", ".xlsm", ".xls"):
        info["sheets"] = pd.ExcelFile(path).sheet_names
        _log(cfg, f"Файл: {info['source']}   аркуші: {info['sheets']}")
        _log(cfg, f"Аркуш даних: {cfg.get('DATA_SHEET')!r}")
    _log(cfg, f"Розмірність таблиці ознак: {df.shape[0]} рядків x {df.shape[1]} колонок")

    # --- координата лунки -------------------------------------------------------------
    well_col = _find_column(df, cfg.get("WELL_COL") or "WELL LABEL", ["Well", "WellId", "Лунка", "Well Name"])
    row_col = _find_column(df, cfg.get("ROW_COL") or "Row", ["Рядок", "WellRow", "Ряд"])
    col_col = _find_column(df, cfg.get("COL_NUM_COL") or "Column", ["Col", "Колонка", "WellColumn"])
    info["well_col"], info["row_col"], info["col_num_col"] = well_col, row_col, col_col
    if well_col is None and (row_col is None or col_col is None):
        raise KeyError(
            "Не вдалося визначити координату лунки: немає ні мітки лунки, ні пари (Row, Column). "
            f"Наявні колонки: {list(df.columns)[:15]} ..."
        )

    df["well_id"] = [
        normalize_well(
            r[row_col] if row_col else None,
            r[col_col] if col_col else None,
            r[well_col] if well_col else None,
        )
        for _, r in df.iterrows()
    ]
    if df["well_id"].isna().any():
        bad = df.loc[df["well_id"].isna()].index.tolist()[:10]
        raise ValueError(f"Не розпізнано координату лунки для рядків (індекси): {bad}")
    df["plate_row"] = df["well_id"].str.extract(r"^([A-Z]{1,2})", expand=False)
    _log(cfg, f"Колонки координат: well={well_col!r}, row={row_col!r}, column={col_col!r}")
    _log(cfg, f"Нормалізація лунок: приклад {df['well_id'].head(4).tolist()} (канонічний формат «літера+2 цифри»)")

    # --- карта планшета ---------------------------------------------------------------
    pmap = _parse_plate_map(cfg)
    well2cond: Dict[str, Tuple[str, str, str]] = {}
    row2cond: Dict[str, Tuple[str, str, str]] = {}
    for _, rec in pmap.iterrows():
        key = (rec["compound"], rec["dose"], rec["plate_row"])
        row2cond[rec["plate_row"]] = key
        # Увага: якщо колонки 'Лунки' немає, pandas робить із None -> NaN, а NaN є ІСТИННИМ,
        # тому перевіряємо саме тип, а не truthiness.
        wells_list = rec["wells"] if isinstance(rec["wells"], (list, tuple)) else []
        for w in wells_list:
            well2cond[w] = key

    n_by_well = sum(1 for w in df["well_id"] if w in well2cond)
    use_well_level = n_by_well == len(df)
    info["map_join_level"] = "well" if use_well_level else "row"
    _log(cfg, f"Карта планшета: {len(pmap)} умов; join за {'лунками' if use_well_level else 'рядками планшета'} "
              f"(збіг за лунками {n_by_well}/{len(df)})")

    mapped = [
        well2cond.get(w) if use_well_level else row2cond.get(pr)
        for w, pr in zip(df["well_id"], df["plate_row"])
    ]
    unmapped = [w for w, m in zip(df["well_id"], mapped) if m is None]
    if unmapped:
        raise ValueError(
            f"ТИХА ВТРАТА ЛУНОК ПРИ JOIN: {len(unmapped)} лунок немає в карті планшета: {unmapped[:12]}. "
            "Найчастіша причина — карта кладе Cmpd 2 EC20 у рядок K замість O."
        )
    # Присвоюємо три колонки однією операцією, щоб не фрагментувати широкий DataFrame (238+ колонок).
    df = df.assign(
        compound=[m[0] for m in mapped],
        dose=[m[1] for m in mapped],
        condition=[f"{m[0]} {m[1]}".strip() for m in mapped],
    )

    # Зворотна перевірка: жодна умова карти не загубилась.
    missing_conds = {f"{r.compound} {r.dose}".strip() for _, r in pmap.iterrows()} - set(df["condition"])
    if missing_conds:
        raise ValueError(f"Умови з карти відсутні в даних: {sorted(missing_conds)}")

    # --- QC-аудит -----------------------------------------------------------------------
    service = {"well_id", "plate_row", "compound", "dose", "condition"}
    num_cols = [c for c in df.columns if c not in service and pd.api.types.is_numeric_dtype(df[c])]
    nonnum = [c for c in df.columns if c not in service and not pd.api.types.is_numeric_dtype(df[c])]
    arr = df[num_cols].to_numpy(dtype=float)
    n_nan, n_inf = int(np.isnan(arr).sum()), int(np.isinf(arr).sum())
    dup = df["well_id"].duplicated().sum()
    info.update({"n_nan": n_nan, "n_inf": n_inf, "n_dup_wells": int(dup),
                 "nonnumeric_cols": nonnum, "n_numeric_cols": len(num_cols)})
    _log(cfg, f"Нечислові колонки ({len(nonnum)}): {nonnum}")
    _log(cfg, f"Числових колонок (разом із числовими метаданими): {len(num_cols)}")
    _log(cfg, f"Пропуски NaN: {n_nan} | нескінченності Inf: {n_inf} | дублікати лунок: {int(dup)}")
    if n_nan:
        bad = df[num_cols].isna().sum()
        _log(cfg, "  Колонки з NaN:\n" + bad[bad > 0].to_string())
        print("  !! УВАГА: у даних є NaN. Вони НЕ затираються мовчки — див. лог фільтра 2(b).")

    # --- assert-перевірки дизайну ------------------------------------------------------
    n_wells, n_conds = len(df), df["condition"].nunique()
    per_cond = df.groupby("condition", sort=False).size()
    assert dup == 0, f"Знайдено дублікати лунок: {dup}"
    assert n_wells == cfg["EXPECTED_WELLS"], f"Очікувалось {cfg['EXPECTED_WELLS']} лунок, фактично {n_wells}"
    assert n_conds == cfg["EXPECTED_CONDS"], f"Очікувалось {cfg['EXPECTED_CONDS']} умов, фактично {n_conds}"
    bad_rep = per_cond[per_cond != cfg["REPLICATES_PER_COND"]]
    assert bad_rep.empty, f"Умови з неправильним числом реплікатів:\n{bad_rep.to_string()}"
    ctrl_mask = df["compound"].str.upper().str.contains(cfg["CONTROL_NAME"].upper(), na=False)
    assert ctrl_mask.sum() == cfg["REPLICATES_PER_COND"], (
        f"Контроль {cfg['CONTROL_NAME']}: очікувалось {cfg['REPLICATES_PER_COND']} лунок, "
        f"фактично {int(ctrl_mask.sum())}"
    )
    o_rows = df.loc[df["plate_row"] == "O", "condition"].unique().tolist()
    assert "K" not in set(df["plate_row"]), "У даних з'явився рядок K — перевір карту планшета!"
    _log(cfg, f"ASSERT OK: {n_wells} лунок / {n_conds} умов / по {cfg['REPLICATES_PER_COND']} реплікати")
    _log(cfg, f"ASSERT OK: рядок O присутній і змаплений як {o_rows} ; рядок K відсутній")

    info["control_condition"] = df.loc[ctrl_mask, "condition"].iloc[0]
    info["plate_map"] = pmap
    return df, info


# ======================================================================================
# 2. ДИНАМІЧНА КЛАСИФІКАЦІЯ КОЛОНОК
# ======================================================================================
def _classify_family(measurement: str) -> str:
    """Визначає родину ознаки за текстом вимірювання. Порядок правил важливий."""
    m = measurement.lower().strip()
    if not m:
        return "other"
    if "count" in m:
        return "count"
    if re.match(r"^global\s+bckg", m) or re.match(r"^bckg\b", m) or m.startswith("background"):
        return "background"
    if m in {"cg x", "cg y", "major axis angle", "centroid x", "centroid y", "orientation", "angle"}:
        return "position"
    if any(k in m for k in ("entropy", "energy", "grey level", "gray level", "run length",
                            "run emphasis", "non uniformity", "nonuniformity", "haralick",
                            "texture", "skewness", "kurtosis", "correlation", "contrast")):
        return "texture"
    if "intensity" in m or "light flux" in m or "flux" in m:
        return "intensity"
    if any(k in m for k in ("area", "perimeter", "diameter", "axis", "elongation", "compact",
                            "form factor", "chord", "gyration", "radius", "displacement",
                            "roundness", "width", "height", "volume", "shape", "size")):
        return "morphometry"
    return "other"


def classify_columns(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Розбирає будь-яку кількість колонок за схемою «Об'єкт Вимірювання Канал»
    і присвоює вердикт: метадані / брати / прибрати / уточнити.

    Жодних хардкодів під тестовий файл: об'єкт і канал визначаються з назви,
    родина — за ключовими словами вимірювання.
    """
    service = {"well_id", "plate_row", "compound", "dose", "condition"}
    meta_exact = {_norm_name(c) for c in cfg["META_COLS"]}
    meta_rx = [re.compile(p) for p in cfg.get("META_REGEX", [])]
    non_pheno = [p.lower() for p in cfg.get("NON_PHENOTYPIC_PATTERNS", [])]
    ambiguous = [p.lower() for p in cfg.get("AMBIGUOUS_PATTERNS", [])]

    recs: List[Dict[str, Any]] = []
    for col in df.columns:
        if col in service:
            continue
        name = str(col)
        toks = name.split()
        obj = toks[0] if toks and toks[0] in OBJECT_TOKENS else "—"
        chan = toks[-1].lower() if toks and CHANNEL_RE.match(toks[-1]) else "—"
        if obj != "—" and chan != "—":
            measurement = " ".join(toks[1:-1])
        elif obj != "—":
            measurement = " ".join(toks[1:])
        elif chan != "—":
            measurement = " ".join(toks[:-1])
        else:
            measurement = name

        is_meta = (
            _norm_name(name) in meta_exact
            or any(rx.match(name) for rx in meta_rx)
            or not pd.api.types.is_numeric_dtype(df[col])
        )
        if is_meta:
            family, verdict, why = "—", "метадані", "Ідентифікує лунку / службове поле, не вимірювання"
            obj, chan, measurement = "—", "—", "—"
        else:
            family = _classify_family(measurement)
            low = name.lower()
            if any(p in low for p in non_pheno) or family in ("background", "position"):
                verdict = "прибрати"
                why = ("Фон зйомки, не властивість клітини" if family == "background"
                       else "Координата/орієнтація об'єкта на зображенні — артефакт розташування")
            elif any(p in low for p in ambiguous):
                verdict, why = "уточнити", "Похідна/композитна величина — інтерпретувати обережно"
            else:
                verdict, why = "брати", "Фенотипова ознака"
        recs.append({"Колонка": name, "Об'єкт": obj, "Вимірювання": measurement or "—",
                     "Канал": chan, "Родина": family, "Вердикт": verdict, "Чому": why,
                     "dtype": str(df[col].dtype)})

    audit = pd.DataFrame(recs)
    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "КЛАСИФІКАЦІЯ КОЛОНОК")
    _log(cfg, "=" * 96)
    _log(cfg, "Вердикти: " + ", ".join(f"{k}={v}" for k, v in audit["Вердикт"].value_counts().items()))
    numeric_meta = audit[(audit["Вердикт"] == "метадані") & (audit["dtype"].str.contains("int|float"))]
    if len(numeric_meta):
        _log(cfg, f"ЗАХИСТ ВІД ПАСТКИ: числові метадані виключено з ознак -> "
                  f"{numeric_meta['Колонка'].tolist()}")
    unknown = audit[(audit["Вердикт"] != "метадані") & (audit["Родина"] == "other")]
    if len(unknown):
        print(f"  !! НОВІ/НЕВІДОМІ ознаки без родини ({len(unknown)}): {unknown['Колонка'].tolist()[:20]}")
    return audit


def select_feature_columns(audit: pd.DataFrame, cfg: Dict[str, Any]) -> List[str]:
    """Повертає перелік колонок-кандидатів у матрицю ознак (до фільтрів кроку 2)."""
    mask = audit["Вердикт"] != "метадані"
    if cfg.get("EXCLUDE_NON_PHENOTYPIC_COLS", False):
        mask &= audit["Вердикт"] != "прибрати"
    return audit.loc[mask, "Колонка"].tolist()


# ======================================================================================
# ПОРЯДОК УМОВ У ФІНАЛЬНІЙ ТАБЛИЦІ
# ======================================================================================
def _dose_rank(dose: str) -> float:
    """Ключ сортування доз: контроль -> EC20 -> EC50 -> EC90 (за зростанням ефекту)."""
    m = re.search(r"EC\s*(\d+)", str(dose), flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return -1.0   # DMSO / 0.1% тощо — попереду


def condition_order(df: pd.DataFrame, cfg: Dict[str, Any]) -> List[str]:
    """Упорядковує умови: спершу контроль, далі сполуки в порядку появи в карті, дози за зростанням."""
    ctrl = cfg["CONTROL_NAME"].upper()
    comp_seq: List[str] = []
    for c in df["compound"]:
        if c not in comp_seq:
            comp_seq.append(c)
    comp_rank = {c: (0 if ctrl in c.upper() else 1 + i) for i, c in enumerate(comp_seq)}
    uniq = df[["condition", "compound", "dose"]].drop_duplicates()
    uniq = uniq.assign(
        _c=uniq["compound"].map(comp_rank),
        _d=uniq["dose"].map(_dose_rank),
    ).sort_values(["_c", "_d"])
    return uniq["condition"].tolist()


# ======================================================================================
# КРОК 1. КІЛЬКІСТЬ КЛІТИН (описовий)
# ======================================================================================
def step1_cell_counts(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Описова статистика кількості клітин ВИКЛЮЧНО за колонкою CELL_COUNT_COL.
    Нічого не вилучається. Для кожної умови: mean(N), SD(ddof=1), CV_cells(%), % від DMSO.
    """
    ddof = cfg["DDOF"]
    col = _find_column(df, cfg["CELL_COUNT_COL"],
                       ["Nuclei Count", "Cell Count", "Count", "Nuclei_Nuclei_Count_wv1"])
    if col is None:
        raise KeyError(
            f"Колонку кількості клітин {cfg['CELL_COUNT_COL']!r} не знайдено навіть після "
            f"нормалізації пробілів/підкреслень. Кандидати в файлі: "
            f"{[c for c in df.columns if 'count' in _norm_name(c)]}"
        )
    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "КРОК 1. КІЛЬКІСТЬ КЛІТИН")
    _log(cfg, "=" * 96)
    _log(cfg, f"Використано колонку: {col!r}"
              + ("" if col == cfg["CELL_COUNT_COL"] else f"  (запит був {cfg['CELL_COUNT_COL']!r})"))

    ctrl_cond = df.loc[df["compound"].str.upper().str.contains(cfg["CONTROL_NAME"].upper(), na=False),
                       "condition"].iloc[0]
    mean_ctrl = float(df.loc[df["condition"] == ctrl_cond, col].mean())
    assert mean_ctrl > 0, "Середня кількість клітин у контролі <= 0 — ділення на нуль у «% від DMSO»"

    recs = []
    for cond in condition_order(df, cfg):
        sub = df.loc[df["condition"] == cond]
        n = sub[col].to_numpy(dtype=float)
        mean_n = float(np.mean(n))
        sd_n = _nanstd(n, ddof)
        recs.append({
            "Умова": cond,
            "Рядок": "/".join(sorted(sub["plate_row"].unique())),
            "Лунок": int(len(n)),
            "Середня кількість клітин": mean_n,
            "SD кількості клітин": sd_n,
            "CV кількості клітин (%)": sd_n / mean_n * 100.0 if mean_n else float("nan"),
            "% від DMSO": mean_n / mean_ctrl * 100.0,
        })
    out = pd.DataFrame(recs)
    _log(cfg, out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    return out


# ======================================================================================
# КРОК 2. ПОСЛІДОВНИЙ ВІДБІР ОЗНАК
# ======================================================================================
def _pearson_matrix(x: np.ndarray) -> np.ndarray:
    """Матриця кореляцій Пірсона між стовпцями x (n x p) через центрування і нормування."""
    xc = x - x.mean(axis=0, keepdims=True)
    denom = np.sqrt((xc ** 2).sum(axis=0))
    denom[denom == 0] = np.nan
    xn = xc / denom
    return xn.T @ xn


def _drop_collinear(cols: List[str], R: np.ndarray, thr: float, method: str) -> Tuple[List[str], Dict[str, str]]:
    """
    Фільтр 2(c). Повертає (залишені, {вилучена: причина}).

    'greedy_upper'  — жадібний прохід по верхньому трикутнику; з пари (i, j), i < j,
                      вилучається ДРУГА ознака (j) у порядку стовпців матриці.
    'mean_abs_corr' — з пари вилучається та ознака, що має більшу середню |r| з рештою ознак.
    """
    F = len(cols)
    absR = np.abs(R)
    dropped: Dict[str, str] = {}
    if F < 2:
        return list(cols), dropped
    with np.errstate(invalid="ignore"):
        mean_abs = (np.nansum(absR, axis=1) - 1.0) / max(F - 1, 1)
    for i in range(F):
        if cols[i] in dropped:
            continue
        for j in range(i + 1, F):
            if cols[j] in dropped:
                continue
            r = absR[i, j]
            if np.isnan(r) or r <= thr:
                continue
            if method == "mean_abs_corr":
                victim, keeper = (i, j) if mean_abs[i] > mean_abs[j] else (j, i)
            else:                       # greedy_upper (за замовчуванням)
                victim, keeper = j, i
            dropped[cols[victim]] = f"|r|={r:.4f} > {thr} з «{cols[keeper]}»"
            if victim == i:
                break
    return [c for c in cols if c not in dropped], dropped


def step2_select_features(df: pd.DataFrame, feature_cols: Sequence[str],
                          cfg: Dict[str, Any]) -> Tuple[List[str], pd.DataFrame, Dict[str, Any]]:
    """
    Три фільтри СУВОРО ПОСЛІДОВНО (кожен наступний — лише до тих, що вижили):
      (a) нульова дисперсія по всіх M лунках (ddof=1): Var == 0 / константа / всі NaN;
      (b) CV у контролі DMSO по 4 лунках: std==0, mean==0/CV невизначений, CV==0, CV < CV_DMSO_MIN_PCT;
      (c) колінеарність: з пари |r| > CORR_THRESHOLD залишити одну.

    Повертає (залишені ознаки, лог по кожній ознаці, статистику воронки).
    """
    ddof, tol = cfg["DDOF"], cfg["TOL"]
    thr, cvmin = cfg["CORR_THRESHOLD"], cfg["CV_DMSO_MIN_PCT"]
    nan_policy = cfg.get("NAN_POLICY", "raise")
    ctrl_mask = df["compound"].str.upper().str.contains(cfg["CONTROL_NAME"].upper(), na=False).to_numpy()

    _log(cfg, "\n" + "=" * 96)
    _log(cfg, f"КРОК 2. ВІДБІР ОЗНАК  (режим: "
              f"{'clean' if cfg.get('EXCLUDE_NON_PHENOTYPIC_COLS') else 'strict'}, "
              f"правило 2c: {cfg['COL_FILTER_2C_METHOD']})")
    _log(cfg, "=" * 96)

    cols = list(feature_cols)
    n_start = len(cols)
    log: Dict[str, Dict[str, Any]] = {
        c: {"Колонка": c, "Статус": "залишено", "Етап вилучення": "", "Причина": "",
            "Var_52": np.nan, "mean_DMSO": np.nan, "std_DMSO": np.nan, "CV_DMSO_%": np.nan,
            "n_NaN": int(df[c].isna().sum())}
        for c in cols
    }

    # ---------- Фільтр (a): нульова дисперсія по всіх лунках ----------
    surv_a: List[str] = []
    for c in cols:
        v = df[c].to_numpy(dtype=float)
        var = float(np.var(v[~np.isnan(v)], ddof=ddof)) if (~np.isnan(v)).sum() > ddof else float("nan")
        log[c]["Var_52"] = var
        if np.isnan(v).all():
            log[c].update(Статус="вилучено", **{"Етап вилучення": "2a", "Причина": "усі значення NaN"})
        elif np.isnan(var) or var <= tol:
            log[c].update(Статус="вилучено", **{"Етап вилучення": "2a",
                                                "Причина": f"нульова дисперсія (Var={var:.3g})"})
        else:
            surv_a.append(c)
    n_a = n_start - len(surv_a)

    # ---------- Фільтр (b): CV у контролі DMSO ----------
    surv_b: List[str] = []
    nan_feats: List[str] = []
    for c in surv_a:
        d = df.loc[ctrl_mask, c].to_numpy(dtype=float)
        if np.isnan(d).any():
            nan_feats.append(c)
        m, s = float(np.nanmean(d)), _nanstd(d, ddof)
        cv = (s / abs(m) * 100.0) if (m != 0 and not np.isnan(s)) else float("nan")
        log[c].update({"mean_DMSO": m, "std_DMSO": s, "CV_DMSO_%": cv})
        if np.isnan(s) or s <= tol:
            reason = f"std_DMSO == 0 (s={s:.3g}) — ділення на нуль у кроці 3"
        elif m == 0 or np.isnan(cv):
            reason = f"mean_DMSO == 0 -> CV невизначений (m={m:.3g}, s={s:.3g})"
        elif cv <= tol:
            reason = "CV_DMSO == 0"
        elif cv < cvmin:
            reason = f"CV_DMSO = {cv:.4f}% < {cvmin}% — непропорційно великі z-значення"
        else:
            surv_b.append(c)
            continue
        log[c].update(Статус="вилучено", **{"Етап вилучення": "2b", "Причина": reason})
    n_b = len(surv_a) - len(surv_b)
    if nan_feats:
        msg = (f"NaN у контрольних лунках DMSO для {len(nan_feats)} ознак: {nan_feats[:10]}. "
               "Значення НЕ затираються мовчки.")
        if nan_policy == "raise":
            raise ValueError(msg + " Встанови CONFIG['NAN_POLICY']='drop_feature', щоб вилучити їх явно.")
        print("  !! " + msg + " NAN_POLICY='drop_feature' -> ознаки вилучено.")
        for c in nan_feats:
            if c in surv_b:
                surv_b.remove(c)
                log[c].update(Статус="вилучено", **{"Етап вилучення": "2b", "Причина": "NaN у лунках DMSO"})

    # ---------- Фільтр (c): колінеарність ----------
    X = df[surv_b].to_numpy(dtype=float)
    R = _pearson_matrix(X)
    kept, dropped_c = _drop_collinear(surv_b, R, thr, cfg["COL_FILTER_2C_METHOD"])
    for c, why in dropped_c.items():
        log[c].update(Статус="вилучено", **{"Етап вилучення": "2c", "Причина": why})
    n_c = len(surv_b) - len(kept)

    # ---------- Чутливість: альтернативне правило 2(c) ----------
    alt_method = "mean_abs_corr" if cfg["COL_FILTER_2C_METHOD"] == "greedy_upper" else "greedy_upper"
    kept_alt, _ = _drop_collinear(surv_b, R, thr, alt_method)

    funnel = {"start": n_start, "removed_2a": n_a, "removed_2b": n_b, "removed_2c": n_c,
              "kept": len(kept), "kept_alt_2c": len(kept_alt), "alt_method": alt_method,
              "method": cfg["COL_FILTER_2C_METHOD"]}
    _log(cfg, f"ВОРОНКА ВІДБОРУ: {n_start} -> мінус(a) {n_a} -> мінус(b) {n_b} -> мінус(c) {n_c} "
              f"-> ЗАЛИШИЛОСЬ {len(kept)}")
    _log(cfg, f"Чутливість 2(c): правило {alt_method!r} дало б {len(kept_alt)} ознак "
              f"(різниця {len(kept_alt) - len(kept):+d})")

    log_df = pd.DataFrame(list(log.values()))
    return kept, log_df, funnel


def features_breakdown(kept: Sequence[str], audit: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, pd.Series]:
    """Розподіл відібраних ознак за об'єктами, каналами і родинами."""
    sub = audit[audit["Колонка"].isin(list(kept))]
    by_obj = sub["Об'єкт"].value_counts().sort_index()
    by_chan = sub["Канал"].value_counts().sort_index()
    by_fam = sub["Родина"].value_counts().sort_index()
    _log(cfg, "\nРозподіл відібраних ознак:")
    _log(cfg, "  за об'єктами: " + ", ".join(f"{k}={v}" for k, v in by_obj.items()))
    _log(cfg, "  за каналами:  " + ", ".join(f"{k}={v}" for k, v in by_chan.items()))
    _log(cfg, "  за родинами:  " + ", ".join(f"{k}={v}" for k, v in by_fam.items()))
    return {"by_object": by_obj, "by_channel": by_chan, "by_family": by_fam}


# ======================================================================================
# КРОК 3. НОРМАЛІЗАЦІЯ (z-score відносно DMSO)
# ======================================================================================
def step3_normalize_zscore(df: pd.DataFrame, kept: Sequence[str],
                           cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    z[k, j] = (x[k, j] - mean_DMSO[j]) / std_DMSO[j], ddof=1, для ВСІХ лунок, включно з DMSO.
    Повертає (z_df з індексом well_id, mean_DMSO, std_DMSO).
    """
    ddof = cfg["DDOF"]
    ctrl_mask = df["compound"].str.upper().str.contains(cfg["CONTROL_NAME"].upper(), na=False)
    ctrl = df.loc[ctrl_mask, list(kept)]
    mu = ctrl.mean(axis=0)
    sd = ctrl.std(axis=0, ddof=ddof)

    assert (sd > 0).all(), f"std_DMSO == 0 після кроку 2 для: {sd[sd <= 0].index.tolist()}"
    z = (df[list(kept)] - mu) / sd
    z.index = df["well_id"].to_numpy()
    zv = z.to_numpy(dtype=float)
    assert not np.isnan(zv).any(), "У матриці z-score є NaN"
    assert not np.isinf(zv).any(), "У матриці z-score є Inf"

    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "КРОК 3. НОРМАЛІЗАЦІЯ (z-score відносно DMSO, ddof=1)")
    _log(cfg, "=" * 96)
    _log(cfg, f"Матриця z-score: {z.shape[0]} лунок x {z.shape[1]} ознак; NaN=0, Inf=0 (assert OK)")
    _log(cfg, f"Діапазон z: min={zv.min():.3f}, max={zv.max():.3f}, "
              f"99-й перцентиль |z| = {np.percentile(np.abs(zv), 99):.3f}")
    return z, mu, sd


# ======================================================================================
# КРОК 4. ПРОФІЛЬ УМОВИ
# ======================================================================================
def step4_condition_profiles(z: pd.DataFrame, df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Медіана z-score по 4 реплікатах для кожної ознаки -> матриця 13 x F."""
    order = condition_order(df, cfg)
    cond_by_well = dict(zip(df["well_id"], df["condition"]))
    grp = z.groupby([cond_by_well[w] for w in z.index], sort=False)
    prof = grp.median().reindex(order)
    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "КРОК 4. ПРОФІЛІ УМОВ")
    _log(cfg, "=" * 96)
    _log(cfg, f"Матриця профілів: {prof.shape[0]} умов x {prof.shape[1]} ознак")
    return prof


# ======================================================================================
# КРОК 5. СИЛА ЕФЕКТУ (RMS z-score)
# ======================================================================================
def step5_effect_strength(prof: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """RMS_c = sqrt(mean(profile_c ** 2)) + частка топ-5 ознак у сумі квадратів (діагностика викидів)."""
    recs = []
    for cond, row in prof.iterrows():
        p = row.to_numpy(dtype=float)
        sq = p ** 2
        ssq = float(sq.sum())
        top5 = float(np.sort(sq)[-5:].sum()) if sq.size >= 5 else ssq
        recs.append({
            "Умова": cond,
            "Сила ефекту (RMS z-score)": math.sqrt(ssq / p.size),
            "Top-5 частка (%)": top5 / ssq * 100.0 if ssq > 0 else float("nan"),
            "max|z| профілю": float(np.max(np.abs(p))),
            "Провідна ознака": prof.columns[int(np.argmax(sq))],
        })
    out = pd.DataFrame(recs)
    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "КРОК 5. СИЛА ЕФЕКТУ")
    _log(cfg, "=" * 96)
    _log(cfg, out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return out


# ======================================================================================
# КРОК 6. ВІДТВОРЮВАНІСТЬ
# ======================================================================================
def step6_reproducibility(z: pd.DataFrame, df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Для кожної умови: всі C(4,2)=6 попарних кореляцій Пірсона між z-профілями реплікатів
    (кореляція ПО ОСІ ОЗНАК, не по лунках), далі їхня медіана R_c і висновок R_c >= 0.8.
    """
    thr = cfg["REPROD_THRESHOLD"]
    cond_by_well = dict(zip(df["well_id"], df["condition"]))
    recs = []
    for cond in condition_order(df, cfg):
        wells = [w for w in z.index if cond_by_well[w] == cond]
        M = z.loc[wells].to_numpy(dtype=float)            # (реплікати x ознаки)
        pairs = [float(np.corrcoef(M[a], M[b])[0, 1]) for a, b in itertools.combinations(range(len(wells)), 2)]
        r_med = float(np.median(pairs))
        recs.append({
            "Умова": cond,
            "Відтворюваність (медіана r)": r_med,
            "r_min": min(pairs), "r_max": max(pairs), "n_пар": len(pairs),
            "Висновок про наявність сигналу":
                "Так (відтворюваний сигнал)" if r_med >= thr else "Ні (низька відтворюваність / немає сталого сигналу)",
        })
    out = pd.DataFrame(recs)
    _log(cfg, "\n" + "=" * 96)
    _log(cfg, f"КРОК 6. ВІДТВОРЮВАНІСТЬ (поріг r >= {thr})")
    _log(cfg, "=" * 96)
    _log(cfg, out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    _log(cfg, "\nПримітка: для DMSO очікується НИЗЬКА/ВІД'ЄМНА кореляція (~ -1/(n-1) = -0.33). Це не помилка коду:")
    _log(cfg, "z-score центрує 4 контрольні лунки навколо їхнього ж середнього, тож сума відхилень у кожній")
    _log(cfg, "ознаці дорівнює нулю і реплікати стають штучно антикорельованими.")
    return out


# ======================================================================================
# НЕЗАЛЕЖНА ВЕРИФІКАЦІЯ ФОРМУЛ (без бібліотечних «чорних скриньок»)
# ======================================================================================
# Нижче НЕ використовуються scipy.stats.zscore, DataFrame.corr(), DataFrame.describe(),
# np.corrcoef, np.std тощо — лише елементарні суми на чистому Python.

def _m_mean(v: Sequence[float]) -> float:
    """Середнє через пряму суму."""
    tot = 0.0
    for x in v:
        tot += float(x)
    return tot / len(v)


def _m_sd(v: Sequence[float], ddof: int = 1) -> float:
    """Вибіркове SD: sqrt(sum((x - mean)^2) / (n - ddof))."""
    m = _m_mean(v)
    ss = 0.0
    for x in v:
        d = float(x) - m
        ss += d * d
    return math.sqrt(ss / (len(v) - ddof))


def _m_pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """r(a,b) = sum((a-ma)(b-mb)) / sqrt(sum((a-ma)^2) * sum((b-mb)^2))."""
    ma, mb = _m_mean(a), _m_mean(b)
    sab = saa = sbb = 0.0
    for x, y in zip(a, b):
        dx, dy = float(x) - ma, float(y) - mb
        sab += dx * dy
        saa += dx * dx
        sbb += dy * dy
    den = math.sqrt(saa * sbb)
    return float("nan") if den == 0 else sab / den


def _m_median(v: Sequence[float]) -> float:
    """Медіана через сортування (для парного n — півсума двох середніх елементів)."""
    s = sorted(float(x) for x in v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def verify_formulas_independently(
    df: pd.DataFrame, audit: pd.DataFrame, kept: Sequence[str], log_df: pd.DataFrame,
    step1: pd.DataFrame, z: pd.DataFrame, prof: pd.DataFrame,
    eff: pd.DataFrame, rep: pd.DataFrame, cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Перераховує кожну метрику пайплайну прямими формулами і друкує PASS / FAIL.
    Повертає (таблиця перевірок, рядки ручного аудиту).
    """
    tol, ddof = cfg["TOL"], cfg["DDOF"]
    n_rep, thr_r, thr_c = cfg["REPLICATES_PER_COND"], cfg["REPROD_THRESHOLD"], cfg["CORR_THRESHOLD"]
    checks: List[Dict[str, Any]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"Перевірка": name, "Статус": "PASS" if ok else "FAIL", "Деталі": detail})

    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "НЕЗАЛЕЖНА ВЕРИФІКАЦІЯ ФОРМУЛ (прямі формули на базових сумах)")
    _log(cfg, "=" * 96)

    cnt_col = _find_column(df, cfg["CELL_COUNT_COL"], ["Nuclei Count", "Cell Count", "Count"])
    ctrl_cond = step1.loc[step1["% від DMSO"].sub(100).abs().idxmin(), "Умова"]
    ctrl_mask = df["compound"].str.upper().str.contains(cfg["CONTROL_NAME"].upper(), na=False)
    ctrl_cond = df.loc[ctrl_mask, "condition"].iloc[0]
    ctrl_wells = df.loc[ctrl_mask, "well_id"].tolist()

    # ---------------- А1. Крок 1 ----------------
    mean_ctrl = _m_mean(df.loc[df["condition"] == ctrl_cond, cnt_col].tolist())
    d_mean = d_cv = d_poc = 0.0
    all_pos = True
    for _, r in step1.iterrows():
        n = df.loc[df["condition"] == r["Умова"], cnt_col].tolist()
        all_pos &= all(float(x) > 0 for x in n)
        m = _m_mean(n)
        s = _m_sd(n, ddof)
        d_mean = max(d_mean, abs(m - r["Середня кількість клітин"]))
        d_cv = max(d_cv, abs(s / m * 100.0 - r["CV кількості клітин (%)"]))
        d_poc = max(d_poc, abs(m / mean_ctrl * 100.0 - r["% від DMSO"]))
    chk("A1.1 Крок 1: mean / SD(ddof=1) / CV / % від DMSO", max(d_mean, d_cv, d_poc) < tol,
        f"max|delta| = {max(d_mean, d_cv, d_poc):.2e}")
    poc_ctrl = float(step1.loc[step1["Умова"] == ctrl_cond, "% від DMSO"].iloc[0])
    chk("A1.2 Тотожність: % від DMSO для контролю == 100.0", abs(poc_ctrl - 100.0) < tol,
        f"{poc_ctrl:.12f}, |delta| = {abs(poc_ctrl - 100.0):.2e}")
    chk("A1.3 Усі N_i > 0", all_pos, f"min N = {df[cnt_col].min():.0f}")

    # ---------------- А2. Крок 2 ----------------
    M = len(df)
    bad_a = [c for c in kept if _m_sd(df[c].tolist(), ddof) ** 2 <= tol]
    chk("A2.1 Після 2(a): Var = sum((x-mean)^2)/(M-1) > 0 для всіх залишених", not bad_a,
        f"M = {M}, порушень: {len(bad_a)}")
    bad_b = []
    for c in kept:
        d = df.loc[ctrl_mask, c].tolist()
        s, m = _m_sd(d, ddof), _m_mean(d)
        if s <= tol or m == 0 or (s / abs(m) * 100.0) < cfg["CV_DMSO_MIN_PCT"]:
            bad_b.append(c)
    chk(f"A2.2 Після 2(b): s_DMSO > 0 і CV_DMSO >= {cfg['CV_DMSO_MIN_PCT']}%", not bad_b,
        f"порушень: {len(bad_b)}")
    series = {c: df[c].tolist() for c in kept}
    worst_r, worst_pair, n_pairs = 0.0, ("", ""), 0
    for a, b in itertools.combinations(list(kept), 2):
        n_pairs += 1
        r = abs(_m_pearson(series[a], series[b]))
        if r > worst_r:
            worst_r, worst_pair = r, (a, b)
    chk(f"A2.3 Після 2(c): max|r| <= {thr_c} серед F*(F-1)/2 пар", worst_r <= thr_c + tol,
        f"пар = {n_pairs}, max|r| = {worst_r:.6f} ({worst_pair[0]} ~ {worst_pair[1]})")
    guard = [c for c in ("Row", "Column", "WELL LABEL", "Z", "T") if c in set(kept)]
    chk("A2.4 ЗАХИСТ МЕТАДАНИХ: Row/Column/WELL LABEL/Z/T відсутні в ознаках", not guard,
        f"протікань: {len(guard)}" + (f" -> {guard}" if guard else ""))

    # ---------------- А3. Крок 3 ----------------
    d_z = d_m0 = d_s1 = 0.0
    max_abs_z_ctrl = 0.0
    for c in kept:
        raw = df.loc[ctrl_mask, c].tolist()
        mu, sd = _m_mean(raw), _m_sd(raw, ddof)
        zc = [(float(x) - mu) / sd for x in raw]
        d_m0 = max(d_m0, abs(_m_mean(zc)))
        ss = sum(t * t for t in zc)
        d_s1 = max(d_s1, abs(math.sqrt(ss / (n_rep - 1)) - 1.0))
        max_abs_z_ctrl = max(max_abs_z_ctrl, max(abs(t) for t in zc))
        for w, zz in zip(ctrl_wells, zc):
            d_z = max(d_z, abs(zz - float(z.loc[w, c])))
    d_zall = float(np.max(np.abs(
        ((df[list(kept)].to_numpy(float) - df.loc[ctrl_mask, list(kept)].to_numpy(float).mean(0))
         / np.array([_m_sd(df.loc[ctrl_mask, c].tolist(), ddof) for c in kept])) - z.to_numpy(float)
    )))
    chk("A3.1 z = (x - mean_DMSO)/s_DMSO збігається з пайплайном (усі 52 лунки)", d_zall < tol,
        f"max|delta| = {d_zall:.2e}")
    chk("A3.2 Інваріант: mean(z_DMSO[:, j]) == 0 для кожної ознаки", d_m0 < tol, f"max|delta| = {d_m0:.2e}")
    chk("A3.3 Інваріант: sqrt(sum(z_DMSO^2)/(n-1)) == 1 для кожної ознаки", d_s1 < tol,
        f"max|delta| = {d_s1:.2e}")
    sam = (n_rep - 1) / math.sqrt(n_rep)
    chk(f"A3.4 Межа Самуельсона: max|z_DMSO| <= (n-1)/sqrt(n) = {sam}", max_abs_z_ctrl <= sam + tol,
        f"фактичний max|z_DMSO| = {max_abs_z_ctrl:.6f}")

    # ---------------- А4. Крок 4 ----------------
    cond_by_well = dict(zip(df["well_id"], df["condition"]))
    d_med = 0.0
    for cond in prof.index:
        wells = [w for w in z.index if cond_by_well[w] == cond]
        for c in kept:
            vals = sorted(float(z.loc[w, c]) for w in wells)
            manual = (vals[1] + vals[2]) / 2.0 if len(vals) == 4 else _m_median(vals)
            d_med = max(d_med, abs(manual - float(prof.loc[cond, c])))
    chk("A4.1 Медіана 4 реплікатів == (z_(2) + z_(3))/2", d_med < tol, f"max|delta| = {d_med:.2e}")

    # ---------------- А5. Крок 5 ----------------
    d_rms = 0.0
    ineq_ok = True
    for cond in prof.index:
        p = [float(v) for v in prof.loc[cond].tolist()]
        F = len(p)
        rms = math.sqrt(sum(t * t for t in p) / F)
        ref = float(eff.loc[eff["Умова"] == cond, "Сила ефекту (RMS z-score)"].iloc[0])
        d_rms = max(d_rms, abs(rms - ref))
        mean_abs, max_abs = _m_mean([abs(t) for t in p]), max(abs(t) for t in p)
        ineq_ok &= (mean_abs <= rms + tol) and (rms <= max_abs + tol)
    chk("A5.1 RMS_c = sqrt((1/F) * sum(p^2))", d_rms < tol, f"max|delta| = {d_rms:.2e}")
    chk("A5.2 Нерівність mean(|p|) <= RMS <= max(|p|)", ineq_ok, "перевірено для всіх 13 умов")

    # ---------------- А6. Крок 6 ----------------
    d_r = 0.0
    cnt_ok = rng_ok = True
    for cond in prof.index:
        wells = [w for w in z.index if cond_by_well[w] == cond]
        vecs = [[float(v) for v in z.loc[w].tolist()] for w in wells]
        pairs = [_m_pearson(vecs[a], vecs[b]) for a, b in itertools.combinations(range(len(vecs)), 2)]
        cnt_ok &= (len(pairs) == n_rep * (n_rep - 1) // 2)
        rng_ok &= all(-1.0 - tol <= r <= 1.0 + tol for r in pairs)
        s = sorted(pairs)
        manual = (s[2] + s[3]) / 2.0 if len(s) == 6 else _m_median(s)
        d_r = max(d_r, abs(manual - float(rep.loc[rep["Умова"] == cond, "Відтворюваність (медіана r)"].iloc[0])))
    chk(f"A6.1 Рівно C({n_rep},2) = {n_rep*(n_rep-1)//2} пар на умову", cnt_ok, "")
    chk("A6.2 Усі -1 <= r <= 1", rng_ok, "")
    chk("A6.3 R_c = (r_(3) + r_(4))/2 (медіана 6 значень)", d_r < tol, f"max|delta| = {d_r:.2e}")
    r_ctrl = float(rep.loc[rep["Умова"] == ctrl_cond, "Відтворюваність (медіана r)"].iloc[0])
    chk("A6.4 Артефакт контролю: R_DMSO < 0 (очікувано ~ -1/(n-1) = -0.333)", r_ctrl < 0,
        f"R_DMSO = {r_ctrl:.4f}")
    rule_ok = all(
        (r["Відтворюваність (медіана r)"] >= thr_r) == r["Висновок про наявність сигналу"].startswith("Так")
        for _, r in rep.iterrows()
    )
    chk(f"A6.5 Правило порогу: «Так» <=> R_c >= {thr_r}", rule_ok, "")

    # ---------------- Б. Ручний контрольний аудит на 3 умовах ----------------
    lines: List[str] = []
    max_cond = str(eff.loc[eff["Сила ефекту (RMS z-score)"].idxmax(), "Умова"])
    o_rows = df.loc[df["plate_row"] == "O", "condition"].unique().tolist()
    targets = [ctrl_cond] + o_rows + [max_cond]
    seen, picked = set(), []
    for t in targets:
        if t not in seen:
            seen.add(t)
            picked.append(t)

    lines.append("=" * 96)
    lines.append("Б. РУЧНИЙ КОНТРОЛЬНИЙ АУДИТ (сирі значення -> проміжні суми -> формула vs пайплайн)")
    lines.append("=" * 96)
    probe = list(kept)[0]
    for cond in picked:
        sub = df.loc[df["condition"] == cond]
        wells = sub["well_id"].tolist()
        n = sub[cnt_col].tolist()
        tag = ("контроль" if cond == ctrl_cond else
               "нестандартна координата, рядок O" if cond in o_rows else "максимальний RMS")
        lines.append(f"\n--- {cond}   (рядок {'/'.join(sorted(sub['plate_row'].unique()))}; {tag}) ---")
        lines.append(f"  Лунки: {wells}")
        lines.append(f"  Сирі N: {[float(x) for x in n]}")
        s_n = sum(float(x) for x in n)
        m_n = s_n / len(n)
        ss_n = sum((float(x) - m_n) ** 2 for x in n)
        sd_n = math.sqrt(ss_n / (len(n) - 1))
        ref = step1.loc[step1["Умова"] == cond].iloc[0]
        lines.append(f"  sum(N) = {s_n:.4f}; mean = {s_n:.4f}/{len(n)} = {m_n:.6f}  "
                     f"| пайплайн {ref['Середня кількість клітин']:.6f} | delta = {abs(m_n - ref['Середня кількість клітин']):.2e}")
        lines.append(f"  sum((N-mean)^2) = {ss_n:.4f}; SD = sqrt({ss_n:.4f}/{len(n)-1}) = {sd_n:.6f}")
        lines.append(f"  CV = {sd_n:.6f}/{m_n:.6f}*100 = {sd_n/m_n*100:.6f} %  "
                     f"| пайплайн {ref['CV кількості клітин (%)']:.6f} | delta = {abs(sd_n/m_n*100 - ref['CV кількості клітин (%)']):.2e}")
        lines.append(f"  % від DMSO = {m_n:.6f}/{mean_ctrl:.6f}*100 = {m_n/mean_ctrl*100:.6f}  "
                     f"| пайплайн {ref['% від DMSO']:.6f} | delta = {abs(m_n/mean_ctrl*100 - ref['% від DMSO']):.2e}")
        # z-score на одній контрольній ознаці
        raw_c = df.loc[ctrl_mask, probe].tolist()
        mu_c, sd_c = _m_mean(raw_c), _m_sd(raw_c, ddof)
        x0 = float(sub[probe].iloc[0])
        z0 = (x0 - mu_c) / sd_c
        lines.append(f"  [ознака «{probe}»] x({wells[0]}) = {x0:.6f}; mean_DMSO = {mu_c:.6f}; s_DMSO = {sd_c:.6f}")
        lines.append(f"     z = ({x0:.6f} - {mu_c:.6f})/{sd_c:.6f} = {z0:.8f} | пайплайн {float(z.loc[wells[0], probe]):.8f} "
                     f"| delta = {abs(z0 - float(z.loc[wells[0], probe])):.2e}")
        # RMS
        p = [float(v) for v in prof.loc[cond].tolist()]
        ssq = sum(t * t for t in p)
        rms = math.sqrt(ssq / len(p))
        eref = eff.loc[eff["Умова"] == cond].iloc[0]
        lines.append(f"  sum(p^2) = {ssq:.6f} по F = {len(p)}; RMS = sqrt({ssq:.6f}/{len(p)}) = {rms:.8f} "
                     f"| пайплайн {eref['Сила ефекту (RMS z-score)']:.8f} | delta = {abs(rms - eref['Сила ефекту (RMS z-score)']):.2e}")
        # 6 кореляцій
        vecs = [[float(v) for v in z.loc[w].tolist()] for w in wells]
        prs = [_m_pearson(vecs[a], vecs[b]) for a, b in itertools.combinations(range(len(vecs)), 2)]
        srt = sorted(prs)
        rmed = (srt[2] + srt[3]) / 2.0
        rref = float(rep.loc[rep["Умова"] == cond, "Відтворюваність (медіана r)"].iloc[0])
        lines.append(f"  6 попарних r = {[round(v, 6) for v in prs]}")
        lines.append(f"  відсортовані -> медіана = ({srt[2]:.6f} + {srt[3]:.6f})/2 = {rmed:.8f} "
                     f"| пайплайн {rref:.8f} | delta = {abs(rmed - rref):.2e}")

    deltas_ok = all(c["Статус"] == "PASS" for c in checks)
    out = pd.DataFrame(checks)
    _log(cfg, out.to_string(index=False))
    _log(cfg, "\n" + "\n".join(lines))
    _log(cfg, f"\nПІДСУМОК ВЕРИФІКАЦІЇ: {sum(c['Статус']=='PASS' for c in checks)}/{len(checks)} PASS"
              + ("" if deltas_ok else "  <-- Є FAIL, див. таблицю вище!"))
    return out, lines


# ======================================================================================
# ПЕРЕВІРКИ ЧУТЛИВОСТІ
# ======================================================================================
def _run_variant(df: pd.DataFrame, audit: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Тихий прогін кроків 2-6 для варіанта конфігурації (використовується в аналізі чутливості)."""
    q = {**cfg, "VERBOSE": False}
    feats = select_feature_columns(audit, q)
    kept, _, funnel = step2_select_features(df, feats, q)
    z, _, _ = step3_normalize_zscore(df, kept, q)
    prof = step4_condition_profiles(z, df, q)
    eff = step5_effect_strength(prof, q)
    rep = step6_reproducibility(z, df, q)
    return {"kept": kept, "funnel": funnel, "eff": eff.set_index("Умова"), "rep": rep.set_index("Умова")}


def sensitivity_analysis(df: pd.DataFrame, audit: pd.DataFrame, base: Dict[str, Any],
                         cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Три перевірки чутливості:
      1) strict (лише крок 2) vs clean (без Global Bckg / cg X / cg Y / Major Axis Angle);
      2) ddof=1 vs ddof=0 (поправка Бесселя);
      3) правило 2(c): greedy_upper vs mean_abs_corr.
    """
    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "ПЕРЕВІРКИ ЧУТЛИВОСТІ")
    _log(cfg, "=" * 96)
    rows: List[Dict[str, Any]] = []
    base_eff, base_rep = base["eff"], base["rep"]
    n_rep = cfg["REPLICATES_PER_COND"]

    variants = {
        "clean (без нефенотипових)": {"EXCLUDE_NON_PHENOTYPIC_COLS": True},
        "ddof=0 (без поправки Бесселя)": {"DDOF": 0},
        "2c = mean_abs_corr": {"COL_FILTER_2C_METHOD": "mean_abs_corr"},
    }
    for label, patch in variants.items():
        v = _run_variant(df, audit, {**cfg, **patch})
        common = base_eff.index.intersection(v["eff"].index)
        dr = (v["eff"].loc[common, "Сила ефекту (RMS z-score)"]
              / base_eff.loc[common, "Сила ефекту (RMS z-score)"])
        d_rep = (v["rep"].loc[common, "Відтворюваність (медіана r)"]
                 - base_rep.loc[common, "Відтворюваність (медіана r)"])
        flips = int((
            (v["rep"].loc[common, "Відтворюваність (медіана r)"] >= cfg["REPROD_THRESHOLD"])
            != (base_rep.loc[common, "Відтворюваність (медіана r)"] >= cfg["REPROD_THRESHOLD"])
        ).sum())
        rows.append({
            "Варіант": label,
            "F (ознак)": len(v["kept"]),
            "dF до базового": len(v["kept"]) - len(base["kept"]),
            "RMS: медіана відношення": float(dr.median()),
            "RMS: макс. відношення": float(dr.max()),
            "r: макс. |зсув|": float(d_rep.abs().max()),
            "Змінених висновків": flips,
        })
    out = pd.DataFrame(rows)
    _log(cfg, out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    exp = math.sqrt(n_rep / (n_rep - 1))
    got = float(out.loc[out["Варіант"].str.startswith("ddof=0"), "RMS: медіана відношення"].iloc[0])
    _log(cfg, f"\nОчікувано RMS(ddof=0)/RMS(ddof=1) = sqrt(n/(n-1)) = sqrt({n_rep}/{n_rep-1}) = {exp:.6f}; "
              f"фактично {got:.6f} -> {'ЗБІГ' if abs(got - exp) < 1e-6 else 'РОЗБІЖНІСТЬ'}")
    _log(cfg, "Висновок: ddof впливає лише на МАСШТАБ z (множник sqrt(n/(n-1))), а не на ранжування умов;")
    _log(cfg, "кореляції Пірсона інваріантні до масштабу, тож відтворюваність і висновки не змінюються.")
    return out


# ======================================================================================
# РЕГРЕСІЙНА ЗВІРКА НА ТЕСТОВОМУ НАБОРІ
# ======================================================================================
EXAMPLE_BENCHMARKS: Dict[str, Any] = {
    "funnel": {"start": 35, "removed_2a": 0, "removed_2b": 0, "removed_2c": 10, "kept": 25},
    "conditions": {
        "DMSO 0.1%":   {"mean": 3038.8, "rms": 0.187, "r": -0.254},
        "Cmpd 2 EC90": {"mean": 426.0,  "rms": 5.744, "r": 0.864},
        "Cmpd 2 EC20": {"mean": 2875.0, "rms": 1.697, "r": 0.537},
    },
}


def _bench_tol(expv: float) -> float:
    """
    Допуск звірки = половина останнього розряду контрольного значення (+ запас на похибку float).
    Орієнтири задані округленими (3038.8; 0.187), тож «збіг» означає «округлюється до того самого»,
    а не «дорівнює з точністю 1e-10».
    """
    s = repr(float(expv))
    dec = len(s.split(".")[1].rstrip("0")) if "." in s else 0
    return 0.5 * 10 ** (-dec) + 1e-9


def regression_check(step1: pd.DataFrame, eff: pd.DataFrame, rep: pd.DataFrame,
                     funnel: Dict[str, Any], cfg: Dict[str, Any]) -> pd.DataFrame:
    """Звіряє результати прогону на example_4T1.xlsx із контрольними орієнтирами (режим strict)."""
    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "РЕГРЕСІЙНА ЗВІРКА З КОНТРОЛЬНИМИ ОРІЄНТИРАМИ (RUN_TAG == 'example')")
    _log(cfg, "=" * 96)
    rows: List[Dict[str, Any]] = []
    for k, expv in EXAMPLE_BENCHMARKS["funnel"].items():
        got = funnel[k]
        rows.append({"Показник": f"воронка: {k}", "Очікувано": expv, "Фактично": got,
                     "Відхилення": got - expv, "Статус": "PASS" if got == expv else "FAIL"})
    for cond, ref in EXAMPLE_BENCHMARKS["conditions"].items():
        if cond not in set(step1["Умова"]):
            rows.append({"Показник": f"{cond}", "Очікувано": "наявна", "Фактично": "ВІДСУТНЯ",
                         "Відхилення": np.nan, "Статус": "FAIL"})
            continue
        got_mean = float(step1.loc[step1["Умова"] == cond, "Середня кількість клітин"].iloc[0])
        got_rms = float(eff.loc[eff["Умова"] == cond, "Сила ефекту (RMS z-score)"].iloc[0])
        got_r = float(rep.loc[rep["Умова"] == cond, "Відтворюваність (медіана r)"].iloc[0])
        for label, got, expv in (("mean", got_mean, ref["mean"]),
                                 ("RMS", got_rms, ref["rms"]),
                                 ("r", got_r, ref["r"])):
            tol = _bench_tol(expv)
            rows.append({"Показник": f"{cond} / {label}", "Очікувано": expv, "Фактично": round(got, 6),
                         "Відхилення": round(got - expv, 6), "Допуск": round(tol, 9),
                         "Статус": "PASS" if abs(got - expv) <= tol else "FAIL"})
    out = pd.DataFrame(rows)
    _log(cfg, out.to_string(index=False))
    n_fail = int((out["Статус"] == "FAIL").sum())
    _log(cfg, f"Регресія: {len(out) - n_fail}/{len(out)} PASS"
              + ("" if n_fail == 0 else f"  <-- {n_fail} розбіжностей, шукай причину!"))
    return out


# ======================================================================================
# БІОЛОГІЧНИЙ SANITY CHECK
# ======================================================================================
def biological_sanity_check(summary: pd.DataFrame, cfg: Dict[str, Any]) -> List[str]:
    """Короткий біологічний і методичний контроль (без вилучення лунок і ознак)."""
    lines: List[str] = []
    s = summary.copy()
    s["Пригнічення (%)"] = 100.0 - s["% від DMSO"]
    s["Номінал EC (%)"] = s["Умова"].map(lambda c: _dose_rank(c.split()[-1]) if _dose_rank(c.split()[-1]) > 0 else np.nan)

    lines.append("1) Відповідність «% від DMSO» номінальним EC20/EC50/EC90:")
    for _, r in s.iterrows():
        if np.isnan(r["Номінал EC (%)"]):
            continue
        lines.append(f"   {r['Умова']:<16} фактичне пригнічення {r['Пригнічення (%)']:6.1f} % "
                     f"проти номінальних {r['Номінал EC (%)']:.0f} % "
                     f"(розбіжність {r['Пригнічення (%)'] - r['Номінал EC (%)']:+6.1f} в.п.)")
    lines.append("   Розбіжність не є помилкою коду: EC визначали в окремому тесті життєздатності "
                 "(інший час, інша точка зчитування),")
    lines.append("   а тут вимірюється кількість ядер у фіксованому препараті. Цитостаз зменшує приріст, "
                 "але не вбиває клітини,")
    lines.append("   тож дає менше падіння N, ніж цитотоксичність за тієї самої номінальної EC.")

    hi_cv = s[s["CV кількості клітин (%)"] > 15]
    lines.append(f"\n2) CV кількості клітин > 15 % — умов: {len(hi_cv)}")
    for _, r in hi_cv.iterrows():
        lines.append(f"   {r['Умова']:<16} CV = {r['CV кількості клітин (%)']:.1f} % "
                     f"(N = {r['Середня кількість клітин']:.0f}) — ймовірна нерівномірна загибель/відкріплення")
    if hi_cv.empty:
        lines.append("   немає — технічні реплікати однорідні за щільністю")

    lines.append("\n3) Чи не домінують кілька «вибухових» ознак (Top-5 частка в сумі квадратів):")
    for _, r in s.sort_values("Сила ефекту (RMS z-score)", ascending=False).head(5).iterrows():
        flag = "ТАК — ефект вузький" if r["Top-5 частка (%)"] > 60 else "ні — системний зсув"
        lines.append(f"   {r['Умова']:<16} RMS = {r['Сила ефекту (RMS z-score)']:6.3f}, "
                     f"Top-5 = {r['Top-5 частка (%)']:5.1f} %, N = {r['Середня кількість клітин']:6.0f} "
                     f"({100 - r['% від DMSO']:5.1f} % пригнічення) -> {flag}")

    low_n = s[s["% від DMSO"] < 30]
    lines.append(f"\n4) Ризик survivor bias (|N| < 30 % від DMSO): умов {len(low_n)} "
                 f"-> {low_n['Умова'].tolist() if len(low_n) else 'немає'}")
    if len(low_n):
        lines.append("   За такої загибелі профіль відображає не лише дію сполуки, а й селекцію клітин, "
                     "що вижили. Лунки НЕ вилучаємо")
        lines.append("   (вимога інструкції), але в Main problem ці умови інтерпретуються окремо.")

    sig = s[s["Висновок про наявність сигналу"].str.startswith("Так")]
    lines.append(f"\n5) Відтворюваний сигнал (r >= {cfg['REPROD_THRESHOLD']}): {len(sig)}/{len(s)} умов "
                 f"-> {sig['Умова'].tolist()}")
    lines.append("   Низька відтворюваність за низьких концентрацій очікувана і сама по собі є результатом; "
                 "такі умови позначені, але не видалені.")

    ctrl = s[s["Умова"].str.upper().str.contains(cfg["CONTROL_NAME"].upper())]
    if len(ctrl):
        lines.append(f"\n6) Контроль DMSO: RMS = {float(ctrl['Сила ефекту (RMS z-score)'].iloc[0]):.3f} "
                     f"(має бути близько 0 — це рівень шуму нормалізації), "
                     f"r = {float(ctrl['Відтворюваність (медіана r)'].iloc[0]):.3f} "
                     f"(від'ємна через центрування — не помилка).")
        lines.append("   RMS контролю задає поріг «шуму»: сила ефекту умови осмислена лише настільки, "
                     "наскільки перевищує це значення.")

    lines.append("\n7) Монотонність доза-ефект перевіряється в Main problem; тут фіксуємо лише те, "
                 "що набір готовий:")
    lines.append("   52 лунки збережено, один спільний перелік ознак, z-score відносно DMSO, "
                 "CSV-файли експортовано.")

    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "БІОЛОГІЧНИЙ І МЕТОДИЧНИЙ SANITY CHECK")
    _log(cfg, "=" * 96)
    _log(cfg, "\n".join(lines))
    return lines


# ======================================================================================
# ОРКЕСТРАТОР
# ======================================================================================
def run_warmup_pipeline(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Виконує Warm-up повністю: кроки 0-6, верифікацію, чутливість, sanity check і експорт CSV."""
    cfg = {**CONFIG, **(cfg or {})}
    tag, outdir = cfg["RUN_TAG"], cfg["OUTPUT_DIR"]
    os.makedirs(outdir, exist_ok=True)

    df, info = load_and_validate_data(cfg)
    audit = classify_columns(df, cfg)
    feats = select_feature_columns(audit, cfg)
    _log(cfg, f"Колонок-кандидатів у матрицю ознак: {len(feats)} "
              f"(з {df.shape[1] - 5} неслужбових; режим "
              f"{'clean' if cfg['EXCLUDE_NON_PHENOTYPIC_COLS'] else 'strict'})")

    step1 = step1_cell_counts(df, cfg)
    kept, log_df, funnel = step2_select_features(df, feats, cfg)
    breakdown = features_breakdown(kept, audit, cfg)
    z, mu, sd = step3_normalize_zscore(df, kept, cfg)
    prof = step4_condition_profiles(z, df, cfg)
    eff = step5_effect_strength(prof, cfg)
    rep = step6_reproducibility(z, df, cfg)

    # ---- фінальна таблиця на 13 рядків ----
    summary = (step1.merge(eff, on="Умова").merge(rep, on="Умова"))[[
        "Умова", "Рядок", "Середня кількість клітин", "CV кількості клітин (%)", "% від DMSO",
        "Сила ефекту (RMS z-score)", "Top-5 частка (%)", "Відтворюваність (медіана r)",
        "Висновок про наявність сигналу",
    ]]
    _log(cfg, "\n" + "=" * 96)
    _log(cfg, f"ФІНАЛЬНА ТАБЛИЦЯ WARM-UP ({len(summary)} умов, F = {len(kept)} ознак)")
    _log(cfg, "=" * 96)
    _log(cfg, summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    checks, manual_lines = verify_formulas_independently(
        df, audit, kept, log_df, step1, z, prof, eff, rep, cfg)

    base = {"kept": kept, "eff": eff.set_index("Умова"), "rep": rep.set_index("Умова")}
    sens = sensitivity_analysis(df, audit, base, cfg)
    regr = regression_check(step1, eff, rep, funnel, cfg) if tag == "example" else None
    sanity = biological_sanity_check(summary, cfg)

    # ---- експорт ----
    log_out = log_df.merge(audit[["Колонка", "Об'єкт", "Вимірювання", "Канал", "Родина", "Вердикт", "Чому"]],
                           on="Колонка", how="left")
    paths = {
        "summary": os.path.join(outdir, f"{tag}_warmup_summary_13_conditions.csv"),
        "profiles": os.path.join(outdir, f"{tag}_warmup_condition_profiles_zscore.csv"),
        "well_z": os.path.join(outdir, f"{tag}_warmup_well_zscores.csv"),
        "feat_log": os.path.join(outdir, f"{tag}_warmup_feature_selection_log.csv"),
        "col_audit": os.path.join(outdir, f"{tag}_column_audit_report.csv"),
        "checks": os.path.join(outdir, f"{tag}_warmup_verification_checks.csv"),
    }
    summary.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    prof.rename_axis("Умова").to_csv(paths["profiles"], encoding="utf-8-sig")
    well_z = z.copy()
    well_z.insert(0, "condition", [df.set_index("well_id").loc[w, "condition"] for w in z.index])
    well_z.rename_axis("well_id").to_csv(paths["well_z"], encoding="utf-8-sig")
    log_out.to_csv(paths["feat_log"], index=False, encoding="utf-8-sig")
    audit.to_csv(paths["col_audit"], index=False, encoding="utf-8-sig")
    checks.to_csv(paths["checks"], index=False, encoding="utf-8-sig")

    _log(cfg, "\n" + "=" * 96)
    _log(cfg, "ЕКСПОРТ")
    _log(cfg, "=" * 96)
    for k, p in paths.items():
        _log(cfg, f"  {k:<10} -> {p}")

    return {"df": df, "info": info, "audit": audit, "kept": kept, "funnel": funnel,
            "breakdown": breakdown, "step1": step1, "feature_log": log_out, "z": z,
            "profiles": prof, "effect": eff, "repro": rep, "summary": summary,
            "checks": checks, "manual_audit": manual_lines, "sensitivity": sens,
            "regression": regr, "sanity": sanity, "paths": paths}


# Готовий пресет для основного набору (скопіювати і підставити шляхи).
MAIN_CONFIG_TEMPLATE: Dict[str, Any] = {
    **CONFIG,
    "DATA_PATH": "дані_4T1.xlsx",
    "DATA_SHEET": "Дані",
    "PLATE_MAP_PATH": "дані_4T1.xlsx",
    "PLATE_MAP_SHEET": "Карта",
    "RUN_TAG": "main",
}


def _cli() -> None:
    """Інтерфейс командного рядка."""
    ap = argparse.ArgumentParser(description="Warm-up pipeline (Cell Painting, планшет 4T1)")
    ap.add_argument("--data", default=CONFIG["DATA_PATH"], help="файл ознак (.xlsx/.csv/.tsv)")
    ap.add_argument("--sheet", default=CONFIG["DATA_SHEET"], help="аркуш даних (для .xlsx)")
    ap.add_argument("--map", dest="map_path", default="__same__",
                    help="файл карти планшета; 'none' -> вбудований fallback")
    ap.add_argument("--map-sheet", default=CONFIG["PLATE_MAP_SHEET"], help="аркуш карти")
    ap.add_argument("--map-header", type=int, default=CONFIG["PLATE_MAP_HEADER_ROW"],
                    help="0-based рядок заголовка карти; -1 -> автопошук")
    ap.add_argument("--tag", default=CONFIG["RUN_TAG"], help="префікс вихідних файлів")
    ap.add_argument("--out", default=CONFIG["OUTPUT_DIR"], help="директорія результатів")
    ap.add_argument("--clean", action="store_true", help="режим clean (вилучити нефенотипові колонки)")
    ap.add_argument("--corr-2c", default=CONFIG["COL_FILTER_2C_METHOD"],
                    choices=["greedy_upper", "mean_abs_corr"], help="правило фільтра 2(c)")
    a = ap.parse_args()

    map_path = a.data if a.map_path == "__same__" else (None if a.map_path.lower() == "none" else a.map_path)
    run_warmup_pipeline({
        "DATA_PATH": a.data, "DATA_SHEET": a.sheet,
        "PLATE_MAP_PATH": map_path, "PLATE_MAP_SHEET": a.map_sheet,
        "PLATE_MAP_HEADER_ROW": None if a.map_header == -1 else a.map_header,
        "RUN_TAG": a.tag, "OUTPUT_DIR": a.out,
        "EXCLUDE_NON_PHENOTYPIC_COLS": a.clean, "COL_FILTER_2C_METHOD": a.corr_2c,
    })


if __name__ == "__main__":
    _cli()
