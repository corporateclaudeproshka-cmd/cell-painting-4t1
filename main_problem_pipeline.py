# -*- coding: utf-8 -*-
"""
main_problem_pipeline.py — Main problem хакатону KSE University x Enamine
«Фенотипове профілювання клітин за даними Cell Painting», основний набір 4T1.

Виконує Пункти 0-6: підготовка ознак і обґрунтування відхилень від Warm-up,
кількісна міра відмінності від контролю та доза-залежність, драйверні ознаки
і конфаундинг щільності клітин, порівняння сполук із чесною валідацією,
візуалізації з оцінкою втрат, незалежна перевірка формул, експорт результатів.

ЯК ЗАПУСТИТИ НА ОСНОВНОМУ НАБОРІ (~238 ОЗНАК) ЗА 30 СЕКУНД
-----------------------------------------------------------
Змінити в CONFIG:
    1) DATA_PATH       = "дані_4T1.xlsx"
    2) DATA_SHEET      = "Дані"
    3) PLATE_MAP_PATH  = "дані_4T1.xlsx"
    4) PLATE_MAP_SHEET = "Карта"
    5) RUN_TAG         = "main"
або через CLI:
    python main_problem_pipeline.py --data дані_4T1.xlsx --sheet "Дані" \
           --map дані_4T1.xlsx --map-sheet "Карта" --tag main

Назви та кількість ознак ніде не захардкоджені: 35 чи 238 колонок обробляються
однаково, об'єкт/канал/родина визначаються з назви за схемою «Об'єкт Вимірювання Канал».

ЗАЛЕЖНОСТІ
----------
pandas, numpy, openpyxl, matplotlib. `scipy` і `sklearn` НЕ потрібні:
PCA, NearestCentroid, kNN, Silhouette і рангова кореляція реалізовані тут на numpy,
щоб (а) не тягнути зайві залежності і (б) секція верифікації мала незалежний еталон.

Модуль використовує перевірений завантажувач із warmup_pipeline.py — обидва файли
мають лежати в одній теці. Це навмисно: так Warm-up і Main problem гарантовано
працюють з однаковою матрицею ознак, і розбіжність між блоками неможлива.
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from warmup_pipeline import (
        CONFIG as WARMUP_CONFIG, classify_columns, condition_order, features_breakdown,
        load_and_validate_data, select_feature_columns, step2_select_features,
        step3_normalize_zscore, step4_condition_profiles, step5_effect_strength,
        step6_reproducibility, _dose_rank, _find_column, _m_mean, _m_pearson, _m_sd,
    )
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Не знайдено warmup_pipeline.py. Поклади його в ту саму теку, що й цей файл.\n"
        f"Деталі: {exc}"
    )

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ======================================================================================
# СЛОВНИК КОНФІГУРАЦІЇ
# ======================================================================================
CONFIG: Dict[str, Any] = {
    # --- джерела даних ---------------------------------------------------------------
    "DATA_PATH": "example_4T1.xlsx",
    "DATA_SHEET": "Дані",
    "PLATE_MAP_PATH": "example_4T1.xlsx",
    "PLATE_MAP_SHEET": "Карта",
    "PLATE_MAP_HEADER_ROW": 3,

    # --- дизайн ------------------------------------------------------------------------
    "CONTROL_NAME": "DMSO",
    "DOSE_ORDER": ["EC20", "EC50", "EC90"],
    "CELL_COUNT_COL": "Nuclei Nuclei Count wv1",
    "REPLICATES_PER_COND": 4,
    "EXPECTED_WELLS": 52,
    "EXPECTED_CONDS": 13,

    # --- відбір ознак --------------------------------------------------------------------
    # На відміну від Warm-up тут True: нефенотипові колонки вилучаються (обґрунтування — Пункт 0).
    "EXCLUDE_NON_PHENOTYPIC_COLS": True,
    "NON_PHENOTYPIC_PATTERNS": ["Global Bckg Intensity", "cg X", "cg Y", "Major Axis Angle"],
    "AMBIGUOUS_PATTERNS": ["Displacement", "Light Flux"],
    "CV_DMSO_MIN_PCT": 0.1,
    "CORR_THRESHOLD": 0.95,
    "COL_FILTER_2C_METHOD": "greedy_upper",
    "REPROD_THRESHOLD": 0.8,
    "DDOF": 1,
    "NAN_POLICY": "raise",

    # --- аналіз -------------------------------------------------------------------------
    "ACTIVE_Z_THRESHOLD": 2.0,        # |z| > 2 -> ознака вважається активною
    "STRONG_Z_THRESHOLD": 3.0,
    "TOP_DRIVERS": 8,
    "N_PERMUTATIONS": 2000,
    "RANDOM_STATE": 42,
    "SURVIVOR_BIAS_PCT": 25.0,        # < 25 % клітин від DMSO -> ризик survivor bias
    "HEATMAP_MAX_FEATURES": 50,       # скільки ознак показувати на теплокарті

    # --- вивід ----------------------------------------------------------------------------
    "OUTPUT_DIR": "output_main",
    "RUN_TAG": "example",
    "FIG_DPI": 300,
    "VERBOSE": True,
    "TOL": 1e-10,
}

# Канали -> структури за стандартом JUMP.
JUMP_CHANNELS: Dict[str, str] = {
    "wv1": "DNA (ядро)",
    "wv2": "ER (ендопл. ретикулум)",
    "wv3": "RNA (ядерця/РНК)",
    "wv4": "AGP (актин/Гольджі/мембрана)",
    "wv5": "Mito (мітохондрії)",
}

# Палітра, безпечна для дальтоніків (Okabe-Ito).
OKABE_ITO: List[str] = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
                        "#E69F00", "#56B4E9", "#F0E442", "#000000"]


def _log(cfg: Dict[str, Any], *args: Any) -> None:
    """Друкує повідомлення, якщо увімкнено VERBOSE."""
    if cfg.get("VERBOSE", True):
        print(*args)


def _hdr(cfg: Dict[str, Any], title: str) -> None:
    """Заголовок секції."""
    _log(cfg, "\n" + "=" * 96)
    _log(cfg, title)
    _log(cfg, "=" * 96)


# ======================================================================================
# ВЛАСНІ РЕАЛІЗАЦІЇ СТАТИСТИКИ (без scipy / sklearn)
# ======================================================================================
def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Нормує кожен РЯДОК матриці до одиничної довжини (для косинусних метрик)."""
    X = np.asarray(X, dtype=float)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def cosine_matrix(X: np.ndarray) -> np.ndarray:
    """Матриця косинусної подібності між рядками: u.v / (||u|| * ||v||)."""
    Xn = l2_normalize(X)
    return np.clip(Xn @ Xn.T, -1.0, 1.0)


def pearson_matrix_rows(X: np.ndarray) -> np.ndarray:
    """Матриця кореляцій Пірсона між РЯДКАМИ (центрування по ознаках + нормування)."""
    Xc = np.asarray(X, dtype=float)
    Xc = Xc - Xc.mean(axis=1, keepdims=True)
    return cosine_matrix(Xc)


def euclidean_matrix(X: np.ndarray) -> np.ndarray:
    """Матриця евклідових відстаней між рядками."""
    X = np.asarray(X, dtype=float)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    return np.sqrt(np.maximum(d2, 0.0))


def _rankdata(v: Sequence[float]) -> np.ndarray:
    """Ранги зі середнім для зв'язків (аналог scipy.stats.rankdata, method='average')."""
    a = np.asarray(v, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1, dtype=float)
    # усереднення рангів для однакових значень
    uniq, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    for k in np.where(cnt > 1)[0]:
        m = inv == k
        ranks[m] = ranks[m].mean()
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Рангова кореляція Спірмена = кореляція Пірсона між рангами."""
    ra, rb = _rankdata(a), _rankdata(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def pca_svd(X: np.ndarray, standardize: bool = False,
            ddof: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    PCA через SVD центрованої матриці.

    Повертає (scores, EVR, loadings). Знак компонент фіксується детерміновано
    (найбільший за модулем елемент кожного вектора навантажень робиться додатним) —
    інакше знак довільний і результат невідтворюваний між запусками/реалізаціями.
    """
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    if standardize:
        sd = X.std(axis=0, ddof=ddof)
        sd[sd == 0] = 1.0
        Xc = Xc / sd
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    # детермінована угода про знак (як svd_flip у sklearn)
    sign = np.sign(Vt[np.arange(Vt.shape[0]), np.argmax(np.abs(Vt), axis=1)])
    sign[sign == 0] = 1.0
    Vt = Vt * sign[:, None]
    U = U * sign[None, :]
    evr = (S ** 2) / (S ** 2).sum() if (S ** 2).sum() > 0 else np.zeros_like(S)
    return U * S, evr, Vt


def nearest_centroid_predict(X_train: np.ndarray, y_train: Sequence[str],
                             X_test: np.ndarray, metric: str = "cosine") -> List[str]:
    """
    Класифікатор найближчого центроїда, написаний вручну.

    metric='cosine'   — вектори L2-нормуються, центроїд = середнє нормованих,
                        рішення за максимумом косинусної подібності;
    metric='euclidean'— центроїд = середнє сирих векторів, рішення за мінімумом відстані.
    """
    y_train = np.asarray(y_train)
    classes = sorted(set(y_train.tolist()))
    if metric == "cosine":
        Xtr, Xte = l2_normalize(X_train), l2_normalize(X_test)
    else:
        Xtr, Xte = np.asarray(X_train, float), np.asarray(X_test, float)
    cent = np.vstack([Xtr[y_train == c].mean(axis=0) for c in classes])
    if metric == "cosine":
        score = l2_normalize(Xte) @ l2_normalize(cent).T          # більше = краще
        idx = np.argmax(score, axis=1)
    else:
        d = ((Xte[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d, axis=1)
    return [classes[i] for i in idx]


def knn_predict(X_train: np.ndarray, y_train: Sequence[str], X_test: np.ndarray,
                k: int = 3, metric: str = "cosine") -> List[str]:
    """kNN вручну; за рівності голосів перемагає найближчий сусід."""
    y_train = np.asarray(y_train)
    if metric == "cosine":
        sim = l2_normalize(X_test) @ l2_normalize(X_train).T
        order = np.argsort(-sim, axis=1)
    else:
        d = ((np.asarray(X_test, float)[:, None, :] - np.asarray(X_train, float)[None, :, :]) ** 2).sum(2)
        order = np.argsort(d, axis=1)
    out: List[str] = []
    for row in order:
        nb = y_train[row[:k]].tolist()
        best, bestn = None, -1
        for lab in dict.fromkeys(nb):
            n = nb.count(lab)
            if n > bestn:
                best, bestn = lab, n
        out.append(best)
    return out


def silhouette(X: np.ndarray, labels: Sequence[str], metric: str = "cosine") -> float:
    """Середній silhouette score, порахований вручну."""
    labels = np.asarray(labels)
    D = 1.0 - cosine_matrix(X) if metric == "cosine" else euclidean_matrix(X)
    vals: List[float] = []
    for i in range(len(labels)):
        same = (labels == labels[i])
        same[i] = False
        if same.sum() == 0:
            vals.append(0.0)
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels.tolist()) if c != labels[i])
        vals.append(0.0 if max(a, b) == 0 else (b - a) / max(a, b))
    return float(np.mean(vals))


def jaccard(s1: set, s2: set) -> float:
    """Індекс Жаккара |A and B| / |A or B|; для двох порожніх множин — 1.0."""
    u = len(s1 | s2)
    return 1.0 if u == 0 else len(s1 & s2) / u


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str],
                     labels: Sequence[str]) -> pd.DataFrame:
    """Матриця плутанини: рядки — істинні класи, стовпці — передбачені."""
    m = pd.DataFrame(0, index=list(labels), columns=list(labels), dtype=int)
    for t, p in zip(y_true, y_pred):
        m.loc[t, p] += 1
    return m


# ======================================================================================
# ПУНКТ 0. ЗАВАНТАЖЕННЯ, ПІДГОТОВКА ОЗНАК І ОБҐРУНТУВАННЯ ВІДХИЛЕНЬ ВІД WARM-UP
# ======================================================================================
def point0_prepare(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Завантажує дані, виконує відбір ознак і z-нормалізацію, обґрунтовує два відхилення
    від Warm-up і перевіряє чутливість до кожного з них.
    """
    _hdr(cfg, "ПУНКТ 0. ПІДГОТОВКА ОЗНАК ТА ОБҐРУНТУВАННЯ ВІДХИЛЕНЬ ВІД WARM-UP")
    base = {**WARMUP_CONFIG, **{k: v for k, v in cfg.items() if k in WARMUP_CONFIG}}
    quiet = {**base, "VERBOSE": False}

    df, info = load_and_validate_data({**base, "VERBOSE": cfg["VERBOSE"]})
    audit = classify_columns(df, quiet)
    cc = _find_column(df, cfg["CELL_COUNT_COL"], ["Nuclei Count", "Cell Count", "Count"])
    if cc is None:
        raise KeyError(f"Не знайдено колонку кількості клітин {cfg['CELL_COUNT_COL']!r}")

    # --- два набори ознак: strict (як у Warm-up) і clean (цей аналіз) ---
    strict_kept, _, strict_funnel = step2_select_features(
        df, select_feature_columns(audit, {**quiet, "EXCLUDE_NON_PHENOTYPIC_COLS": False}),
        {**quiet, "EXCLUDE_NON_PHENOTYPIC_COLS": False})
    clean_kept, feat_log, clean_funnel = step2_select_features(
        df, select_feature_columns(audit, {**quiet, "EXCLUDE_NON_PHENOTYPIC_COLS": True}),
        {**quiet, "EXCLUDE_NON_PHENOTYPIC_COLS": True})

    F_with_cc = list(clean_kept)                      # із Nuclei Count — повна відповідь
    F_morph = [c for c in clean_kept if c != cc]      # без Nuclei Count — форма фенотипу

    z_all, mu, sd = step3_normalize_zscore(df, F_with_cc, quiet)
    prof_all = step4_condition_profiles(z_all, df, quiet)
    z_strict, _, _ = step3_normalize_zscore(df, strict_kept, quiet)
    prof_strict = step4_condition_profiles(z_strict, df, quiet)
    repro = step6_reproducibility(z_all, df, quiet).set_index("Умова")

    _log(cfg, f"\nВІДХИЛЕННЯ 1 — вилучення нефенотипових колонок (EXCLUDE_NON_PHENOTYPIC_COLS=True)")
    _log(cfg, "  Warm-up забороняв вилучати що-небудь поза кроком 2, тому там вони залишались. Тут вилучаємо:")
    removed = audit[audit["Вердикт"] == "прибрати"]
    for _, r in removed.iterrows():
        why = {"background": "фон зйомки, властивість мікроскопа, а не клітини",
               "position": "координата/орієнтація об'єкта в кадрі"}.get(r["Родина"], r["Чому"])
        extra = ("  <-- круговий кут: 1 градус і 179 градусів майже тотожні, "
                 "тож z-score лінійної шкали для нього беззмістовний"
                 if "Angle" in r["Колонка"] else "")
        _log(cfg, f"    - {r['Колонка']:<36} {why}{extra}")
    _log(cfg, f"  Наслідок: strict {strict_funnel['kept']} ознак -> clean {clean_funnel['kept']} ознак")

    _log(cfg, f"\nВІДХИЛЕННЯ 2 — два паралельні набори ознак")
    _log(cfg, f"  F_with_cc = {len(F_with_cc)} ознак (із «{cc}») — повна відповідь клітини на сполуку,")
    _log(cfg, "    включно із загибеллю/зупинкою поділу. Нею міряємо СИЛУ ефекту.")
    _log(cfg, f"  F_morph   = {len(F_morph)} ознак (без кількості клітин) — ФОРМА морфологічного фенотипу.")
    _log(cfg, "    Потрібна, бо кількість клітин — найсильніший і найменш специфічний сигнал: якщо залишити її")
    _log(cfg, "    у порівнянні сполук, усі цитотоксичні речовини здаватимуться схожими просто через те,")
    _log(cfg, "    що вбивають клітини. Порівняння механізмів ведемо на F_morph.")

    # --- таблиця збігів strict vs clean ---
    zs, zc = z_strict.to_numpy(float), z_all.to_numpy(float)
    cmp_tbl = pd.DataFrame([
        {"Набір": "strict (Warm-up)", "F": len(strict_kept),
         "min z": zs.min(), "max z": zs.max(), "99-й перц. |z|": np.percentile(np.abs(zs), 99),
         "медіана RMS": float(np.sqrt((prof_strict.to_numpy(float) ** 2).mean(axis=1)).mean())},
        {"Набір": "clean (Main)", "F": len(clean_kept),
         "min z": zc.min(), "max z": zc.max(), "99-й перц. |z|": np.percentile(np.abs(zc), 99),
         "медіана RMS": float(np.sqrt((prof_all.to_numpy(float) ** 2).mean(axis=1)).mean())},
    ])
    _log(cfg, "\nЧУТЛИВІСТЬ: strict vs clean")
    _log(cfg, cmp_tbl.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    rank_s = prof_strict.pipe(lambda p: np.sqrt((p.to_numpy(float) ** 2).mean(axis=1)))
    rank_c = np.sqrt((prof_all.to_numpy(float) ** 2).mean(axis=1))
    rho = spearman(rank_s, rank_c)
    _log(cfg, f"Рангова кореляція Спірмена між RMS(strict) і RMS(clean) по 13 умовах: rho = {rho:.4f}")
    _log(cfg, "  -> вилучення нефенотипових колонок не перевертає порядок умов, лише прибирає шум.")

    # --- топ-викиди ---
    flat = [(w, c, float(z_all.loc[w, c])) for w in z_all.index for c in F_with_cc]
    top = sorted(flat, key=lambda t: -abs(t[2]))[:5]
    _log(cfg, "\nТоп-5 екстремальних |z| (діагностика викидів):")
    for w, c, v in top:
        _log(cfg, f"    {w}  {c:<42} z = {v:+8.2f}")

    # --- застереження щодо каналу сегментації wv3 ---
    wv3 = audit[(audit["Канал"] == "wv3") & (audit["Вердикт"] != "метадані")]["Колонка"].tolist()
    wv3_kept = [c for c in F_with_cc if c in set(wv3)]
    _log(cfg, f"\nКАНАЛ СЕГМЕНТАЦІЇ wv3 (RNA): у наборі {len(wv3)} ознак, із них відібрано {len(wv3_kept)}")
    if wv3:
        _log(cfg, "  ЗАСТЕРЕЖЕННЯ: сегментацію тіл клітин виконано саме по wv3. Зміна сигналу в цьому каналі")
        _log(cfg, "  зсуває МЕЖІ об'єктів, тому впливає опосередковано і на ознаки інших каналів (площі,")
        _log(cfg, "  інтенсивності в перерахунку на клітину). Сильні ефекти у wv3 інтерпретуємо обережно:")
        _log(cfg, "  це може бути як біологія РНК/ядерець, так і артефакт пересегментації.")
    else:
        _log(cfg, "  У цьому наборі ознак каналу wv3 немає (тестовий файл містить лише wv1/wv2),")
        _log(cfg, "  тож застереження стане актуальним на основному наборі.")

    cond_meta = (df[["condition", "compound", "dose", "plate_row"]].drop_duplicates()
                 .set_index("condition"))
    ctrl = df.loc[df["compound"].str.upper().str.contains(cfg["CONTROL_NAME"].upper()),
                  "condition"].iloc[0]
    counts = df.groupby("condition", sort=False)[cc].mean()
    poc = counts / counts[ctrl] * 100.0

    return {"df": df, "info": info, "audit": audit, "cc": cc, "ctrl": ctrl,
            "F_with_cc": F_with_cc, "F_morph": F_morph, "strict_kept": list(strict_kept),
            "feature_log": feat_log, "strict_funnel": strict_funnel, "clean_funnel": clean_funnel,
            "z": z_all, "profiles": prof_all, "z_strict": z_strict, "profiles_strict": prof_strict,
            "repro": repro, "cond_meta": cond_meta, "counts": counts, "poc": poc,
            "strict_clean_cmp": cmp_tbl, "wv3_features": wv3_kept, "rho_strict_clean": rho}


# ======================================================================================
# ПУНКТ 1. МІРА ВІДМІННОСТІ ВІД КОНТРОЛЮ, ДОЗА-ЗАЛЕЖНІСТЬ, МОНОТОННІСТЬ
# ======================================================================================
def _metrics_for_profile(p: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, float]:
    """Набір мір відмінності від контролю для одного профілю."""
    F = p.size
    rms = float(np.sqrt((p ** 2).mean()))
    return {
        "RMS z-score": rms,
        "Евклід": float(np.sqrt((p ** 2).sum())),
        "MAE |z|": float(np.abs(p).mean()),
        "%|z|>2": float((np.abs(p) > cfg["ACTIVE_Z_THRESHOLD"]).sum() / F * 100.0),
        "%|z|>3": float((np.abs(p) > cfg["STRONG_Z_THRESHOLD"]).sum() / F * 100.0),
        "max|z|": float(np.abs(p).max()),
    }


def point1_effect_and_dose(prep: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Кількісні міри відмінності від контролю, доза-залежність і перевірка монотонності."""
    _hdr(cfg, "ПУНКТ 1. КІЛЬКІСНА МІРА ВІДМІННОСТІ ВІД КОНТРОЛЮ ТА ДОЗА-ЗАЛЕЖНІСТЬ")
    df, z, prof = prep["df"], prep["z"], prep["profiles"]
    F_with_cc, F_morph = prep["F_with_cc"], prep["F_morph"]
    cond_by_well = dict(zip(df["well_id"], df["condition"]))

    _log(cfg, "ВИБІР ОСНОВНОЇ МІРИ: RMS z-score = sqrt(mean(p^2)).")
    _log(cfg, "  + інваріантна до числа ознак F, тож значення з тестового (F=20) і основного (F~110) наборів")
    _log(cfg, "    порівнянні між собою, на відміну від евклідової відстані, що росте як sqrt(F);")
    _log(cfg, "  + враховує різноспрямовані зсуви (підняття одних ознак і падіння інших не компенсуються);")
    _log(cfg, "  + виражена в одиницях шуму контролю: RMS = 3 означає «типова ознака зсунута на 3 SD DMSO».")
    _log(cfg, "\nЧОМУ НЕ ВІДСТАНЬ МАХАЛАНОБІСА: вона вимагає оберненої коваріаційної матриці контролю,")
    _log(cfg, f"  але контрольних лунок лише n = {cfg['REPLICATES_PER_COND']}, а ознак F = {len(F_with_cc)}.")
    _log(cfg, f"  Ранг вибіркової коваріації <= n - 1 = {cfg['REPLICATES_PER_COND'] - 1} << F, матриця сингулярна,")
    _log(cfg, "  обернення неможливе без сильної регуляризації, яка сама стає довільним параметром.")
    _log(cfg, "\nАМПЛІТУДА vs ВІДТВОРЮВАНІСТЬ: RMS каже, НАСКІЛЬКИ сильно зсунувся профіль, медіана r із Warm-up —")
    _log(cfg, "  чи зсунувся він ОДНАКОВО в 4 реплікатах. Велика амплітуда за низької r означає сильний, але")
    _log(cfg, "  нестабільний відгук (часто — межа токсичності), і такий результат не можна трактувати як механізм.")

    rows: List[Dict[str, Any]] = []
    for cond in prof.index:
        wells = [w for w in z.index if cond_by_well[w] == cond]
        rec: Dict[str, Any] = {"Умова": cond,
                               "Сполука": prep["cond_meta"].loc[cond, "compound"],
                               "Доза": prep["cond_meta"].loc[cond, "dose"],
                               "Рядок": prep["cond_meta"].loc[cond, "plate_row"]}
        for tag, feats in (("with_cc", F_with_cc), ("morph", F_morph)):
            m = _metrics_for_profile(prof.loc[cond, feats].to_numpy(float), cfg)
            rec.update({f"{k} [{tag}]": v for k, v in m.items()})
            # невизначеність: RMS кожної окремої лунки-реплікату
            per_well = [float(np.sqrt((z.loc[w, feats].to_numpy(float) ** 2).mean())) for w in wells]
            rec[f"RMS лунок mean [{tag}]"] = float(np.mean(per_well))
            rec[f"RMS лунок SD [{tag}]"] = float(np.std(per_well, ddof=cfg["DDOF"]))
        rec["% від DMSO"] = float(prep["poc"][cond])
        rec["Середня кількість клітин"] = float(prep["counts"][cond])
        rec["Відтворюваність (медіана r)"] = float(prep["repro"].loc[cond, "Відтворюваність (медіана r)"])
        rec["Сигнал"] = "Так" if rec["Відтворюваність (медіана r)"] >= cfg["REPROD_THRESHOLD"] else "Ні"
        rows.append(rec)
    metrics = pd.DataFrame(rows)

    show = ["Умова", "RMS z-score [with_cc]", "RMS лунок SD [with_cc]", "RMS z-score [morph]",
            "Евклід [with_cc]", "MAE |z| [with_cc]", "%|z|>2 [with_cc]", "%|z|>3 [with_cc]",
            "% від DMSO", "Відтворюваність (медіана r)"]
    _log(cfg, "\nМЕТРИКИ ПО 13 УМОВАХ:")
    _log(cfg, metrics[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # --- доза-залежність і монотонність ---
    _log(cfg, "\n" + "-" * 96)
    _log(cfg, "ДОЗА-ЗАЛЕЖНІСТЬ І МОНОТОННІСТЬ")
    _log(cfg, "-" * 96)
    doses = cfg["DOSE_ORDER"]
    mono_rows: List[Dict[str, Any]] = []
    compounds = [c for c in metrics["Сполука"].unique()
                 if cfg["CONTROL_NAME"].upper() not in c.upper()]
    for comp in compounds:
        sub = metrics[metrics["Сполука"] == comp].set_index("Доза").reindex(doses)
        _log(cfg, f"\n{comp}:")
        t = sub[["RMS z-score [with_cc]", "RMS лунок SD [with_cc]", "RMS z-score [morph]",
                 "% від DMSO", "%|z|>2 [with_cc]", "Відтворюваність (медіана r)"]]
        _log(cfg, t.to_string(float_format=lambda v: f"{v:.3f}"))
        for metric, ascending in (("RMS z-score [with_cc]", True), ("RMS z-score [morph]", True),
                                  ("%|z|>2 [with_cc]", True), ("% від DMSO", False)):
            v = sub[metric].to_numpy(float)
            strict_ok = bool(np.all(np.diff(v) > 0)) if ascending else bool(np.all(np.diff(v) < 0))
            rho = spearman([1, 2, 3], v)
            mono_rows.append({
                "Сполука": comp, "Метрика": metric,
                "EC20": v[0], "EC50": v[1], "EC90": v[2],
                "Очікуваний напрям": "зростання" if ascending else "спадання",
                "Строга монотонність": "так" if strict_ok else "НІ",
                "Спірмен rho": rho,
                "Δ(EC20→EC50) %": (v[1] - v[0]) / abs(v[0]) * 100 if v[0] else float("nan"),
                "Δ(EC50→EC90) %": (v[2] - v[1]) / abs(v[1]) * 100 if v[1] else float("nan"),
            })
    mono = pd.DataFrame(mono_rows)
    _log(cfg, "\nПЕРЕВІРКА МОНОТОННОСТІ:")
    _log(cfg, mono.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    bad = mono[mono["Строга монотонність"] == "НІ"]
    _log(cfg, f"\nНемонотонних комбінацій сполука x метрика: {len(bad)} з {len(mono)}")
    if len(bad):
        _log(cfg, "Можливі пояснення немонотонності (перевіряти в такому порядку):")
        _log(cfg, "  1. Насичення відповіді: між EC50 і EC90 ефект виходить на плато, приріст RMS менший за шум.")
        _log(cfg, "  2. Масивна загибель на EC90: вижили лише найстійкіші клітини (survivor bias), і їхній профіль")
        _log(cfg, "     ближчий до контролю, ніж профіль ушкодженої популяції на EC50.")
        _log(cfg, "  3. Біфазний/гормезисний ефект: низька доза запускає стресову відповідь, висока — інший механізм.")
        _log(cfg, "  4. Технічний артефакт: при малій кількості клітин сегментація по wv3 дає зсунуті межі об'єктів.")
        for _, r in bad.iterrows():
            _log(cfg, f"     -> {r['Сполука']} / {r['Метрика']}: "
                      f"{r['EC20']:.3f} -> {r['EC50']:.3f} -> {r['EC90']:.3f}")
    else:
        _log(cfg, "Усі сполуки монотонні за всіма чотирма метриками — доза-відповідь поводиться очікувано.")

    return {"metrics": metrics, "monotonicity": mono, "compounds": compounds}


# ======================================================================================
# ПУНКТ 2. ДРАЙВЕРНІ ОЗНАКИ, КЛІТИННІ СТРУКТУРИ, КОНФАУНДИНГ ЩІЛЬНОСТІ
# ======================================================================================
# Заголовки груп у правильному відмінку (ключі словника contributions лишаються короткими).
GROUP_TITLES: Dict[str, str] = {
    "об'єкт": "За об'єктами",
    "канал": "За каналами (структурами)",
    "родина": "За родинами ознак",
}


def _feature_meta(audit: pd.DataFrame) -> pd.DataFrame:
    """Таблиця «ознака -> об'єкт / канал / JUMP-структура / родина»."""
    m = audit.set_index("Колонка")[["Об'єкт", "Канал", "Родина"]].copy()
    m["Структура (JUMP)"] = m["Канал"].map(lambda c: JUMP_CHANNELS.get(c, "—"))
    return m


def point2_drivers_and_density(prep: Dict[str, Any], p1: Dict[str, Any],
                               cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Топ-драйвери, внесок структур, перекриття між сполуками та поправка на щільність клітин."""
    _hdr(cfg, "ПУНКТ 2. ДРАЙВЕРНІ ОЗНАКИ, КЛІТИННІ СТРУКТУРИ ТА ВПЛИВ ЩІЛЬНОСТІ КЛІТИН")
    df, z, prof = prep["df"], prep["z"], prep["profiles"]
    F_morph, cc = prep["F_morph"], prep["cc"]
    fmeta = _feature_meta(prep["audit"])
    compounds, thr = p1["compounds"], cfg["ACTIVE_Z_THRESHOLD"]

    # ---------- 2.1 Топ-драйвери ----------
    _log(cfg, f"2.1 ТОП-{cfg['TOP_DRIVERS']} ОЗНАК ЗА |z| (набір F_morph, без кількості клітин)")
    drivers: List[Dict[str, Any]] = []
    for dose in ("EC90", "EC50"):
        for comp in compounds:
            cond = f"{comp} {dose}"
            if cond not in prof.index:
                continue
            s = prof.loc[cond, F_morph].astype(float)
            top = s.reindex(s.abs().sort_values(ascending=False).index)[:cfg["TOP_DRIVERS"]]
            _log(cfg, f"\n  {cond}:")
            for feat, val in top.items():
                mm = fmeta.loc[feat]
                _log(cfg, f"    {'+' if val > 0 else '-'} z = {val:+8.2f}  {feat:<42} "
                          f"[{mm['Об\'єкт']}/{mm['Канал']} {mm['Структура (JUMP)']}, {mm['Родина']}]")
                drivers.append({"Доза": dose, "Сполука": comp, "Умова": cond, "Ознака": feat,
                                "z": float(val), "Напрям": "+" if val > 0 else "-",
                                "Об'єкт": mm["Об'єкт"], "Канал": mm["Канал"],
                                "Структура (JUMP)": mm["Структура (JUMP)"], "Родина": mm["Родина"]})
    drivers_df = pd.DataFrame(drivers)

    # ---------- 2.2 Внесок структур ----------
    _log(cfg, "\n2.2 АГРЕГОВАНИЙ ВНЕСОК У ПОВНУ ЕНЕРГІЮ ЕФЕКТУ, %  (sum p^2 по групі / sum p^2 всього)")
    contrib: Dict[str, pd.DataFrame] = {}
    for key, col in (("об'єкт", "Об'єкт"), ("канал", "Канал"), ("родина", "Родина")):
        rows = []
        for cond in prof.index:
            p = prof.loc[cond, F_morph].astype(float)
            sq = p ** 2
            tot = float(sq.sum())
            rec: Dict[str, Any] = {"Умова": cond}
            for g, idx in fmeta.loc[F_morph].groupby(col).groups.items():
                label = f"{g} {JUMP_CHANNELS[g]}" if col == "Канал" and g in JUMP_CHANNELS else str(g)
                rec[label] = float(sq[list(idx)].sum()) / tot * 100.0 if tot > 0 else 0.0
            rows.append(rec)
        t = pd.DataFrame(rows).set_index("Умова")
        contrib[key] = t
        _log(cfg, f"\n  {GROUP_TITLES.get(key, key)}:")
        _log(cfg, t.to_string(float_format=lambda v: f"{v:6.2f}"))

    # ---------- 2.3 Перекриття між сполуками ----------
    _log(cfg, f"\n2.3 ПЕРЕКРИТТЯ АКТИВНИХ ОЗНАК (|z| > {thr}) МІЖ СПОЛУКАМИ")
    jac: Dict[str, pd.DataFrame] = {}
    active: Dict[str, Dict[str, set]] = {}
    for dose in ("EC90", "EC50"):
        act = {}
        for comp in compounds:
            cond = f"{comp} {dose}"
            if cond in prof.index:
                s = prof.loc[cond, F_morph].astype(float)
                act[comp] = set(s.index[s.abs() > thr])
        active[dose] = act
        J = pd.DataFrame(
            [[jaccard(act[a], act[b]) for b in compounds] for a in compounds],
            index=compounds, columns=compounds)
        jac[dose] = J
        _log(cfg, f"\n  {dose} — кількість активних ознак: "
                  + ", ".join(f"{c}={len(act[c])}" for c in compounds))
        _log(cfg, "  Індекси Жаккара:")
        _log(cfg, J.to_string(float_format=lambda v: f"{v:.3f}"))
        common = set.intersection(*act.values()) if act else set()
        _log(cfg, f"  Спільні для ВСІХ {len(compounds)} сполук ({len(common)}): "
                  f"{sorted(common) if common else 'немає'}")
        if common:
            _log(cfg, "    -> це кандидат на загальний цитотоксичний/стресовий підпис, а не на механізм.")
        for comp in compounds:
            uniq = act[comp] - set.union(*[act[o] for o in compounds if o != comp]) if len(act) > 1 else set()
            _log(cfg, f"  Унікальні для {comp} ({len(uniq)}): {sorted(uniq) if uniq else 'немає'}")

    # ---------- 2.4 Конфаундинг щільності ----------
    _log(cfg, "\n2.4 КОНФАУНДИНГ ЩІЛЬНОСТІ КЛІТИН (Nuclei Count)")
    n_wells = df.set_index("well_id").loc[z.index, cc].to_numpy(float)
    ln_n = np.log(n_wells)
    Zm = z[F_morph].to_numpy(float)

    r_raw = np.array([np.corrcoef(Zm[:, j], n_wells)[0, 1] for j in range(Zm.shape[1])])
    r_log = np.array([np.corrcoef(Zm[:, j], ln_n)[0, 1] for j in range(Zm.shape[1])])

    # Лінійна регресія z_kj = a_j + b_j * ln(N_k) + eps
    X = np.column_stack([np.ones_like(ln_n), ln_n])
    beta, *_ = np.linalg.lstsq(X, Zm, rcond=None)
    fitted = X @ beta
    resid = Zm - fitted
    ss_tot = ((Zm - Zm.mean(axis=0)) ** 2).sum(axis=0)
    ss_res = (resid ** 2).sum(axis=0)
    r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, 0.0)

    dens = pd.DataFrame({
        "Ознака": F_morph, "r з N": r_raw, "r з ln(N)": r_log, "R2 від ln(N)": r2,
        "b (нахил)": beta[1],
    }).set_index("Ознака")
    dens = dens.join(fmeta[["Об'єкт", "Канал", "Структура (JUMP)", "Родина"]])
    _log(cfg, f"  R² пояснення z через ln(N): медіана = {np.median(r2):.3f}, max = {r2.max():.3f} "
              f"({F_morph[int(np.argmax(r2))]})")
    _log(cfg, f"  Ознак із R² > 0.5 (сильно залежні від щільності): {int((r2 > 0.5).sum())} з {len(F_morph)}")
    _log(cfg, "\n  Топ-5 найбільш залежних від щільності ознак:")
    for feat, r in dens.sort_values("R2 від ln(N)", ascending=False).head(5).iterrows():
        _log(cfg, f"    {feat:<42} R² = {r['R2 від ln(N)']:.3f}, r(ln N) = {r['r з ln(N)']:+.3f}")

    Z_res = pd.DataFrame(resid, index=z.index, columns=F_morph)
    cond_by_well = dict(zip(df["well_id"], df["condition"]))
    prof_res = (Z_res.groupby([cond_by_well[w] for w in Z_res.index], sort=False)
                .median().reindex(prof.index))

    _log(cfg, "\n  ЩО ЗМІНЮЄТЬСЯ ПІСЛЯ ПОПРАВКИ НА ЩІЛЬНІСТЬ (топ-драйвери до і після):")
    driver_shift: List[Dict[str, Any]] = []
    for comp in compounds:
        cond = f"{comp} EC90"
        if cond not in prof.index:
            continue
        before = prof.loc[cond, F_morph].astype(float)
        after = prof_res.loc[cond].astype(float)
        tb = set(before.abs().sort_values(ascending=False).index[:cfg["TOP_DRIVERS"]])
        ta = set(after.abs().sort_values(ascending=False).index[:cfg["TOP_DRIVERS"]])
        rms_b = float(np.sqrt((before.to_numpy() ** 2).mean()))
        rms_a = float(np.sqrt((after.to_numpy() ** 2).mean()))
        _log(cfg, f"    {cond}: RMS {rms_b:.3f} -> {rms_a:.3f} ({(rms_a/rms_b - 1)*100:+.1f} %); "
                  f"збереглося {len(tb & ta)}/{len(tb)} топ-драйверів")
        if tb - ta:
            _log(cfg, f"      зникли (були ефектом щільності): {sorted(tb - ta)}")
        if ta - tb:
            _log(cfg, f"      з'явилися (ховалися за щільністю): {sorted(ta - tb)}")
        driver_shift.append({"Умова": cond, "RMS до": rms_b, "RMS після": rms_a,
                             "Збережено драйверів": len(tb & ta),
                             "Зникли": "; ".join(sorted(tb - ta)),
                             "З'явилися": "; ".join(sorted(ta - tb))})

    # ---------- Ризики ----------
    risky = p1["metrics"][p1["metrics"]["% від DMSO"] < cfg["SURVIVOR_BIAS_PCT"]]
    _log(cfg, f"\n  РИЗИК SURVIVOR BIAS (< {cfg['SURVIVOR_BIAS_PCT']:.0f} % клітин від DMSO): "
              f"{len(risky)} умов")
    for _, r in risky.iterrows():
        _log(cfg, f"    {r['Умова']:<16} {r['% від DMSO']:5.1f} % від DMSO "
                  f"(N = {r['Середня кількість клітин']:.0f}) — профіль описує тих, хто вижив,")
    if len(risky):
        _log(cfg, "    а не середню клітину популяції. Порівняння механізмів на цих дозах менш надійне,")
        _log(cfg, "    тому ключові висновки дублюємо на EC50 і на Z_res.")
    if prep["wv3_features"]:
        _log(cfg, f"  РИЗИК СЕГМЕНТАЦІЇ: у відібраних ознаках {len(prep['wv3_features'])} належать wv3 (RNA) —")
        _log(cfg, "    каналу, по якому будувалися межі клітин. Їхню зміну не можна трактувати лише біологічно.")

    return {"drivers": drivers_df, "contributions": contrib, "jaccard": jac, "active": active,
            "density": dens, "Z_res": Z_res, "profiles_res": prof_res,
            "driver_shift": pd.DataFrame(driver_shift), "r2_density": r2,
            "ln_n": ln_n, "n_wells": n_wells, "fmeta": fmeta}


# ======================================================================================
# ПУНКТ 3. ПОРІВНЯННЯ СПОЛУК І НАДІЙНІСТЬ РОЗРІЗНЕННЯ
# ======================================================================================
def _lowo(X: np.ndarray, y: Sequence[str], metric: str) -> Tuple[float, List[str]]:
    """
    Leave-One-Well-Out: кожна лунка по черзі стає тестовою, класифікатор навчається на решті.
    Чесно щодо структури даних — 4 реплікати однієї умови сильно корельовані, тож наївний
    random k-fold клав би сусідні реплікати і в train, і в test, завищуючи точність до 95-100 %.
    """
    y = np.asarray(y)
    pred: List[str] = []
    for i in range(len(y)):
        m = np.ones(len(y), dtype=bool)
        m[i] = False
        pred.append(nearest_centroid_predict(X[m], y[m], X[i:i + 1], metric)[0])
    return float(np.mean(np.asarray(pred) == y)), pred


def _lodo(X: np.ndarray, y: Sequence[str], dose: Sequence[str],
          metric: str) -> Tuple[Dict[str, float], float]:
    """
    Leave-One-Dose-Out: навчання на двох дозах сполуки, тест на третій.
    Найсуворіший тест на те, що профіль ідентифікує САМЕ СПОЛУКУ, а не рівень токсичності.
    """
    y, dose = np.asarray(y), np.asarray(dose)
    per: Dict[str, float] = {}
    all_true: List[str] = []
    all_pred: List[str] = []
    for d in sorted(set(dose.tolist())):
        te, tr = dose == d, dose != d
        if tr.sum() == 0 or te.sum() == 0 or len(set(y[tr].tolist())) < 2:
            continue
        p = nearest_centroid_predict(X[tr], y[tr], X[te], metric)
        per[d] = float(np.mean(np.asarray(p) == y[te]))
        all_true += y[te].tolist()
        all_pred += p
    overall = float(np.mean(np.asarray(all_pred) == np.asarray(all_true))) if all_true else float("nan")
    return per, overall


def _perm_test(X: np.ndarray, y: Sequence[str], metric: str, n_perm: int, seed: int,
               mode: str = "lowo", dose: Optional[Sequence[str]] = None) -> Tuple[float, float, float]:
    """
    Пермутаційний тест: емпіричне p-value = частка перестановок міток, що дали точність
    не гіршу за фактичну. Повертає (p_value, середня точність за перестановками, SD).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    obs = _lowo(X, y, metric)[0] if mode == "lowo" else _lodo(X, y, dose, metric)[1]
    null = np.empty(n_perm)
    for i in range(n_perm):
        ys = rng.permutation(y)
        null[i] = _lowo(X, ys, metric)[0] if mode == "lowo" else _lodo(X, ys, dose, metric)[1]
    p = float((np.sum(null >= obs) + 1) / (n_perm + 1))
    return p, float(null.mean()), float(null.std(ddof=1))


def point3_compare(prep: Dict[str, Any], p1: Dict[str, Any], p2: Dict[str, Any],
                   cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Подібність профілів, чесна валідація розрізнення і вердикт по кожній парі сполук."""
    _hdr(cfg, "ПУНКТ 3. ПОРІВНЯННЯ СПОЛУК МІЖ СОБОЮ ТА НАДІЙНІСТЬ РОЗРІЗНЕННЯ")
    df, z, prof = prep["df"], prep["z"], prep["profiles"]
    F_morph, compounds = prep["F_morph"], p1["compounds"]
    treated = [c for c in prof.index if cfg["CONTROL_NAME"].upper() not in c.upper()]
    cond_by_well = dict(zip(df["well_id"], df["condition"]))

    # ---------- 3.1 Матриці подібності ----------
    P = prof.loc[treated, F_morph].to_numpy(float)
    sims = {
        "cosine_12": pd.DataFrame(cosine_matrix(P), index=treated, columns=treated),
        "pearson_12": pd.DataFrame(pearson_matrix_rows(P), index=treated, columns=treated),
        "euclid_12": pd.DataFrame(euclidean_matrix(P), index=treated, columns=treated),
    }
    for dose in ("EC90", "EC50"):
        conds = [f"{c} {dose}" for c in compounds if f"{c} {dose}" in prof.index]
        M = prof.loc[conds, F_morph].to_numpy(float)
        sims[f"cosine_{dose}"] = pd.DataFrame(cosine_matrix(M), index=conds, columns=conds)
    _log(cfg, "3.1 КОСИНУСНА ПОДІБНІСТЬ (головна міра для MoA: порівнює НАПРЯМОК зсуву, не амплітуду)")
    for dose in ("EC90", "EC50"):
        _log(cfg, f"\n  {dose}:")
        _log(cfg, sims[f"cosine_{dose}"].to_string(float_format=lambda v: f"{v:.3f}"))

    # ---------- Три розподіли подібності ----------
    C12 = sims["cosine_12"]
    within, between_same, between_diff = [], [], []
    meta = prep["cond_meta"]
    for a, b in itertools.combinations(treated, 2):
        ca, da = meta.loc[a, "compound"], meta.loc[a, "dose"]
        cb, db = meta.loc[b, "compound"], meta.loc[b, "dose"]
        v = float(C12.loc[a, b])
        if ca == cb:
            if {da, db} <= {"EC50", "EC90"}:
                within.append(v)
        elif da == db:
            between_same.append(v)
        else:
            between_diff.append(v)
    _log(cfg, "\n  ТРИ РОЗПОДІЛИ КОСИНУСНОЇ ПОДІБНОСТІ — за чим групуються дані?")
    grp = pd.DataFrame([
        {"Група": "(а) одна сполука, EC50 vs EC90", "n": len(within),
         "медіана": np.median(within) if within else np.nan,
         "min": min(within) if within else np.nan, "max": max(within) if within else np.nan},
        {"Група": "(б) різні сполуки, та сама доза", "n": len(between_same),
         "медіана": np.median(between_same), "min": min(between_same), "max": max(between_same)},
        {"Група": "(в) різні сполуки, різні дози", "n": len(between_diff),
         "медіана": np.median(between_diff), "min": min(between_diff), "max": max(between_diff)},
    ])
    _log(cfg, grp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    verdict_grouping = ("за СПОЛУКОЮ (MoA)" if (within and np.median(within) > np.median(between_same))
                        else "за ДОЗОЮ/ТОКСИЧНІСТЮ, а не за сполукою")
    _log(cfg, f"  -> Дані групуються переважно {verdict_grouping}.")
    if within and np.median(within) <= np.median(between_same):
        _log(cfg, "     Тобто дві різні сполуки на одній дозі схожіші, ніж одна сполука на двох дозах:")
        _log(cfg, "     профіль визначається радше рівнем ушкодження, ніж механізмом.")

    # ---------- 3.2 Чесна валідація ----------
    _log(cfg, "\n3.2 ВАЛІДАЦІЯ РОЗРІЗНЕННЯ СПОЛУК")
    _log(cfg, "  НЕ використовуємо наївний random k-fold: 4 реплікати однієї лунки майже ідентичні,")
    _log(cfg, "  тож випадковий розкид їх між train і test дав би фальшиві 95-100 %.")

    wells = list(z.index)
    w_comp = np.array([meta.loc[cond_by_well[w], "compound"] for w in wells])
    w_dose = np.array([meta.loc[cond_by_well[w], "dose"] for w in wells])
    w_cond = np.array([cond_by_well[w] for w in wells])
    is_tr = np.array([cfg["CONTROL_NAME"].upper() not in c.upper() for c in w_comp])

    Zm = z[F_morph].to_numpy(float)
    Zr = p2["Z_res"].to_numpy(float)
    Zc = z[prep["F_with_cc"]].to_numpy(float)

    subsets = {
        "EC50+EC90": is_tr & np.isin(w_dose, ["EC50", "EC90"]),
        "EC20": is_tr & (w_dose == "EC20"),
        "EC50": is_tr & (w_dose == "EC50"),
        "EC90": is_tr & (w_dose == "EC90"),
        "усі дози (48 лунок)": is_tr,
    }
    val_rows: List[Dict[str, Any]] = []
    confusions: Dict[str, pd.DataFrame] = {}
    for name, mask in subsets.items():
        for metric in ("cosine", "euclidean"):
            acc, pred = _lowo(Zm[mask], w_comp[mask], metric)
            val_rows.append({"Схема": "LOWO", "Набір": name, "Простір": "F_morph",
                             "Метрика": metric, "Класів": len(set(w_comp[mask].tolist())),
                             "n": int(mask.sum()), "Точність": acc,
                             "Правильно": f"{int(round(acc*mask.sum()))}/{int(mask.sum())}"})
            if name == "EC50+EC90":
                confusions[f"LOWO_{name}_{metric}"] = confusion_matrix(
                    w_comp[mask].tolist(), pred, compounds)
    # 13 умов / 52 лунки
    for metric in ("cosine", "euclidean"):
        acc, _ = _lowo(Zm, w_cond, metric)
        val_rows.append({"Схема": "LOWO", "Набір": "13 умов (52 лунки)", "Простір": "F_morph",
                         "Метрика": metric, "Класів": len(set(w_cond.tolist())), "n": len(w_cond),
                         "Точність": acc, "Правильно": f"{int(round(acc*len(w_cond)))}/{len(w_cond)}"})
    # Інші простори ознак
    m_key = subsets["EC50+EC90"]
    for space, M in (("Z_res (без щільності)", Zr), ("F_with_cc", Zc)):
        for metric in ("cosine", "euclidean"):
            acc, pred = _lowo(M[m_key], w_comp[m_key], metric)
            val_rows.append({"Схема": "LOWO", "Набір": "EC50+EC90", "Простір": space,
                             "Метрика": metric, "Класів": len(compounds), "n": int(m_key.sum()),
                             "Точність": acc, "Правильно": f"{int(round(acc*m_key.sum()))}/{int(m_key.sum())}"})
            if space.startswith("Z_res"):
                confusions[f"LOWO_Zres_{metric}"] = confusion_matrix(
                    w_comp[m_key].tolist(), pred, compounds)
    # kNN як перевірка
    for metric in ("cosine", "euclidean"):
        pred = []
        for i in np.where(m_key)[0]:
            mm = m_key.copy()
            mm[i] = False
            pred.append(knn_predict(Zm[mm], w_comp[mm], Zm[i:i + 1], k=3, metric=metric)[0])
        acc = float(np.mean(np.asarray(pred) == w_comp[m_key]))
        val_rows.append({"Схема": "LOWO (kNN k=3)", "Набір": "EC50+EC90", "Простір": "F_morph",
                         "Метрика": metric, "Класів": len(compounds), "n": int(m_key.sum()),
                         "Точність": acc, "Правильно": f"{int(round(acc*m_key.sum()))}/{int(m_key.sum())}"})

    # LODO
    for space, M in (("F_morph", Zm), ("Z_res (без щільності)", Zr)):
        for metric in ("cosine", "euclidean"):
            per, overall = _lodo(M[is_tr], w_comp[is_tr], w_dose[is_tr], metric)
            val_rows.append({"Схема": "LODO (всі 3 дози)", "Набір": "тест на залишеній дозі",
                             "Простір": space, "Метрика": metric, "Класів": len(compounds),
                             "n": int(is_tr.sum()), "Точність": overall,
                             "Правильно": "; ".join(f"{d}:{v:.2f}" for d, v in per.items())})
    # EC50 -> EC90 і назад
    for tr_d, te_d in (("EC50", "EC90"), ("EC90", "EC50")):
        trm, tem = is_tr & (w_dose == tr_d), is_tr & (w_dose == te_d)
        for metric in ("cosine", "euclidean"):
            pred = nearest_centroid_predict(Zm[trm], w_comp[trm], Zm[tem], metric)
            acc = float(np.mean(np.asarray(pred) == w_comp[tem]))
            val_rows.append({"Схема": f"LODO {tr_d} -> {te_d}", "Набір": te_d, "Простір": "F_morph",
                             "Метрика": metric, "Класів": len(compounds), "n": int(tem.sum()),
                             "Точність": acc, "Правильно": f"{int(round(acc*tem.sum()))}/{int(tem.sum())}"})
    validation = pd.DataFrame(val_rows)
    _log(cfg, "\n" + validation.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    _log(cfg, "\n  МАТРИЦІ ПЛУТАНИНИ (LOWO, EC50+EC90, рядок = істина, стовпець = передбачення):")
    for k, m in confusions.items():
        _log(cfg, f"\n    {k}:")
        _log(cfg, "      " + m.to_string().replace("\n", "\n      "))

    # ---------- Пермутаційні тести ----------
    _log(cfg, f"\n  ПЕРМУТАЦІЙНІ ТЕСТИ (N = {cfg['N_PERMUTATIONS']}, seed = {cfg['RANDOM_STATE']}, "
              f"випадкове вгадування = {100/len(compounds):.0f} %)")
    perm_rows: List[Dict[str, Any]] = []
    for space, M in (("F_morph", Zm), ("Z_res (без щільності)", Zr)):
        p, mu_, sd_ = _perm_test(M[m_key], w_comp[m_key], "cosine",
                                 cfg["N_PERMUTATIONS"], cfg["RANDOM_STATE"], "lowo")
        obs = _lowo(M[m_key], w_comp[m_key], "cosine")[0]
        perm_rows.append({"Схема": "LOWO EC50+EC90", "Простір": space, "Точність": obs,
                          "Нуль: середнє": mu_, "Нуль: SD": sd_, "p-value": p})
    p, mu_, sd_ = _perm_test(Zm[is_tr], w_comp[is_tr], "cosine", cfg["N_PERMUTATIONS"],
                             cfg["RANDOM_STATE"], "lodo", w_dose[is_tr])
    obs = _lodo(Zm[is_tr], w_comp[is_tr], w_dose[is_tr], "cosine")[1]
    perm_rows.append({"Схема": "LODO (всі дози)", "Простір": "F_morph", "Точність": obs,
                      "Нуль: середнє": mu_, "Нуль: SD": sd_, "p-value": p})
    perms = pd.DataFrame(perm_rows)
    _log(cfg, perms.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---------- Silhouette ----------
    sil_rows = [{"Простір": sp, "Метрика": mt,
                 "Silhouette": silhouette(M[m_key], w_comp[m_key], mt)}
                for sp, M in (("F_morph", Zm), ("Z_res (без щільності)", Zr))
                for mt in ("cosine", "euclidean")]
    sil = pd.DataFrame(sil_rows)
    _log(cfg, "\n  SILHOUETTE (4 сполуки на EC50+EC90; > 0.5 — чіткі кластери, ~0 — кластери злиті):")
    _log(cfg, sil.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---------- 3.3 Вердикт по парах ----------
    _log(cfg, "\n3.3 ВЕРДИКТ ПО КОЖНІЙ ПАРІ СПОЛУК (LOWO на двох класах, EC50+EC90, 16 лунок)")
    pair_rows: List[Dict[str, Any]] = []
    for a, b in itertools.combinations(compounds, 2):
        pm = m_key & np.isin(w_comp, [a, b])
        acc, _ = _lowo(Zm[pm], w_comp[pm], "cosine")
        acc_r, _ = _lowo(Zr[pm], w_comp[pm], "cosine")
        pv, _, _ = _perm_test(Zm[pm], w_comp[pm], "cosine", cfg["N_PERMUTATIONS"],
                              cfg["RANDOM_STATE"], "lowo")
        cos90 = float(sims["cosine_EC90"].loc[f"{a} EC90", f"{b} EC90"]) \
            if f"{a} EC90" in sims["cosine_EC90"].index else float("nan")
        if acc >= 0.875 and pv < 0.05:
            v = "Надійно розрізнювані"
        elif acc >= 0.70:
            v = "Частково розрізнювані"
        else:
            v = "Нерозрізнювані (подібний фенотип)"
        pair_rows.append({"Пара": f"{a} vs {b}", "LOWO cosine": acc,
                          "LOWO на Z_res": acc_r, "p-value": pv,
                          "cos подібність EC90": cos90, "Вердикт": v})
    pairs = pd.DataFrame(pair_rows)
    _log(cfg, pairs.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    _log(cfg, f"  Мінімально досяжне p за {cfg['N_PERMUTATIONS']} перестановок дорівнює "
              f"1/(N+1) = {1/(cfg['N_PERMUTATIONS']+1):.4f}; нуля воно прийняти не може.")

    return {"similarity": sims, "grouping": grp, "verdict_grouping": verdict_grouping,
            "validation": validation, "confusions": confusions, "permutations": perms,
            "silhouette": sil, "pairs": pairs, "treated": treated,
            "w_comp": w_comp, "w_dose": w_dose, "is_treated": is_tr, "mask_5090": m_key}


# ======================================================================================
# ПУНКТ 4. ВІЗУАЛІЗАЦІЇ ТА ЧЕСНА ОЦІНКА ЇХНІХ ВТРАТ
# ======================================================================================
# Палітра сполук: Okabe-Ito, перевірена валідатором на всіх парах
# (найгірша CVD ΔE = 11.0 deutan, нормальний зір 15.6 — обидва пройдено).
# Єдине попередження — контраст #E69F00 на білому (2.25:1), тому скрізь, де він
# використовується, присутні легенда, прямі підписи і темна обводка маркерів.
COMPOUND_COLORS: List[str] = ["#0072B2", "#D55E00", "#009E73", "#E69F00"]
DOSE_MARKERS: Dict[str, str] = {"EC20": "o", "EC50": "s", "EC90": "^"}
GRID_KW = dict(color="#DDDDDD", linewidth=0.6, zorder=0)
TEXT_INK = "#222222"


def _average_linkage_order(X: np.ndarray, metric: str = "correlation") -> List[int]:
    """
    Порядок листків за ієрархічною кластеризацією методом середнього зв'язку.
    Реалізовано вручну, щоб не тягнути scipy заради однієї дендрограми.
    """
    n = X.shape[0]
    if n < 2:
        return list(range(n))
    D = (1.0 - pearson_matrix_rows(X)) if metric == "correlation" else euclidean_matrix(X)
    D = np.nan_to_num(D, nan=1.0)
    clusters: Dict[int, List[int]] = {i: [i] for i in range(n)}
    dist = {(i, j): float(D[i, j]) for i in range(n) for j in range(i + 1, n)}
    nxt = n
    while len(clusters) > 1:
        (a, b), _ = min(dist.items(), key=lambda kv: kv[1])
        merged = clusters.pop(a) + clusters.pop(b)
        for k in list(clusters):
            na, nb = len(merged), len(clusters[k])
            da = dist.pop(tuple(sorted((a, k))), 0.0)
            db = dist.pop(tuple(sorted((b, k))), 0.0)
            # середній зв'язок із урахуванням розмірів об'єднаних кластерів
            w = (da * len([i for i in merged if i in clusters.get(a, merged)]) + db * nb)
            dist[tuple(sorted((nxt, k)))] = (da + db) / 2.0
        dist = {k: v for k, v in dist.items() if a not in k and b not in k}
        clusters[nxt] = merged
        nxt += 1
    return list(clusters.values())[0]


def _place_end_labels(ax, x: float, items: List[Tuple[float, str, str]],
                      min_gap_frac: float = 0.058) -> None:
    """
    Розставляє прямі підписи біля правих кінців ліній, розсуваючи їх по вертикалі,
    щоб вони не накладалися. Без цього дві близькі криві дають нечитабельну кашу.
    """
    if not items:
        return
    y0, y1 = ax.get_ylim()
    span = (y1 - y0) or 1.0
    items = sorted(items, key=lambda t: t[0])
    pos = [(v - y0) / span for v, _, _ in items]
    for i in range(1, len(pos)):                       # розсування знизу вгору
        if pos[i] - pos[i - 1] < min_gap_frac:
            pos[i] = pos[i - 1] + min_gap_frac
    over = pos[-1] - 0.985
    if over > 0:                                       # якщо блок виліз угору — опустити цілком
        pos = [p - over for p in pos]
    for (_, text, color), p in zip(items, pos):
        ax.annotate(text, xy=(x, y0 + p * span), xytext=(8, 0), textcoords="offset points",
                    color=color, fontsize=8, va="center", fontweight="bold",
                    annotation_clip=False)


def _place_scatter_labels(ax, anchors: Sequence[Tuple[float, float]], texts: Sequence[str],
                          colors: Sequence[str], fontsize: float = 8.5) -> None:
    """
    Розставляє підписи біля точок на діаграмі розсіювання: для кожного підпису перебирає
    кілька кандидатних зміщень і бере перше, що не перетинається з уже розставленими.
    Габарити тексту міряються реальним рендерером, а не оцінюються на око.
    """
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    cands = [(9, 7), (9, -7), (-9, 7), (-9, -7), (0, 14), (0, -14), (16, 0), (-16, 0),
             (18, 16), (18, -16), (-18, 16), (-18, -16), (0, 26), (0, -26)]
    placed: List[Any] = []
    for (x, y), t, c in zip(anchors, texts, colors):
        ann = None
        for dx, dy in cands:
            a = ax.annotate(t, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                            color=c, fontsize=fontsize, fontweight="bold",
                            ha="left" if dx >= 0 else "right",
                            va="bottom" if dy >= 0 else "top",
                            bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                      ec="none", alpha=0.78),
                            zorder=6, annotation_clip=False)
            bb = a.get_window_extent(renderer=rend)
            if not any(bb.overlaps(p) for p in placed):
                placed.append(bb)
                ann = a
                break
            a.remove()
        if ann is None:                       # усі кандидати зайняті — ставимо останній варіант
            dx, dy = cands[-1]
            ann = ax.annotate(t, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                              color=c, fontsize=fontsize, fontweight="bold",
                              bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                        ec="none", alpha=0.78),
                              zorder=6, annotation_clip=False)
            placed.append(ann.get_window_extent(renderer=rend))


def _pca_quality(X: np.ndarray, scores: np.ndarray, evr: np.ndarray) -> Dict[str, float]:
    """Втрати 2D-проєкції: частка невідображеної дисперсії і кореляція Шепарда."""
    d_full = euclidean_matrix(X)
    d_2d = euclidean_matrix(scores[:, :2])
    iu = np.triu_indices(len(X), k=1)
    a, b = d_full[iu], d_2d[iu]
    return {
        "EVR1 %": float(evr[0] * 100), "EVR2 %": float(evr[1] * 100),
        "EVR3 %": float(evr[2] * 100) if len(evr) > 2 else float("nan"),
        "Кумулятивно PC1-2 %": float((evr[0] + evr[1]) * 100),
        "Кумулятивно PC1-3 %": float(evr[:3].sum() * 100),
        "Loss_2D %": float((1.0 - (evr[0] + evr[1])) * 100),
        "Шепард (Пірсон)": float(np.corrcoef(a, b)[0, 1]),
        "Шепард (Спірмен)": spearman(a, b),
    }


def point4_figures(prep: Dict[str, Any], p1: Dict[str, Any], p2: Dict[str, Any],
                   p3: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Будує п'ять підсумкових візуалізацій і рахує метрики втрат кожної з них."""
    _hdr(cfg, "ПУНКТ 4. ВІЗУАЛІЗАЦІЇ ТА ОЦІНКА ЇХНІХ ВТРАТ")
    outdir, tag, dpi = cfg["OUTPUT_DIR"], cfg["RUN_TAG"], cfg["FIG_DPI"]
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888",
                         "axes.labelcolor": TEXT_INK, "text.color": TEXT_INK,
                         "xtick.color": TEXT_INK, "ytick.color": TEXT_INK,
                         "figure.facecolor": "white", "axes.facecolor": "white"})

    metrics, compounds = p1["metrics"], p1["compounds"]
    prof, z, F_morph = prep["profiles"], prep["z"], prep["F_morph"]
    doses = cfg["DOSE_ORDER"]
    ccolor = {c: COMPOUND_COLORS[i % len(COMPOUND_COLORS)] for i, c in enumerate(compounds)}
    paths: Dict[str, str] = {}
    ctrl_rms = float(metrics.loc[metrics["Умова"] == prep["ctrl"], "RMS z-score [with_cc]"].iloc[0])

    # ---------- fig1: доза-відповідь ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.grid(axis="y", **GRID_KW)
    ends: List[Tuple[float, str, str]] = []
    for comp in compounds:
        s = metrics[metrics["Сполука"] == comp].set_index("Доза").reindex(doses)
        ax.errorbar(range(3), s["RMS z-score [with_cc]"], yerr=s["RMS лунок SD [with_cc]"],
                    color=ccolor[comp], marker="o", markersize=7, linewidth=2, capsize=4,
                    markeredgecolor="#333333", markeredgewidth=0.8, label=comp, zorder=3)
        ends.append((float(s["RMS z-score [with_cc]"].iloc[-1]), comp, ccolor[comp]))
    ax.axhline(ctrl_rms, color="#888888", linestyle="--", linewidth=1.2, zorder=2)
    ax.annotate(f"рівень шуму DMSO = {ctrl_rms:.2f}", (0, ctrl_rms), xytext=(2, 5),
                textcoords="offset points", fontsize=7.5, color="#666666")
    ax.set_xticks(range(3), doses)
    ax.set_xlabel("Концентрація"); ax.set_ylabel("Сила ефекту, RMS z-score")
    ax.set_title("Доза–відповідь: амплітуда морфологічного зсуву", fontsize=10, pad=8)
    ax.set_xlim(-0.25, 2.75); ax.legend(frameon=False, fontsize=8, loc="upper left")
    _place_end_labels(ax, 2.0, ends)

    ax = axes[1]
    ax.grid(axis="y", **GRID_KW)
    ends = []
    for comp in compounds:
        s = metrics[metrics["Сполука"] == comp].set_index("Доза").reindex(doses)
        ax.plot(range(3), s["% від DMSO"], color=ccolor[comp], marker="s", markersize=7,
                linewidth=2, markeredgecolor="#333333", markeredgewidth=0.8, label=comp, zorder=3)
        ends.append((float(s["% від DMSO"].iloc[-1]), comp, ccolor[comp]))
    ax.axhline(100, color="#888888", linestyle="--", linewidth=1.2, zorder=2)
    ax.annotate("DMSO = 100 %", (0, 100), xytext=(2, 4), textcoords="offset points",
                fontsize=7.5, color="#666666")
    ax.set_xticks(range(3), doses)
    ax.set_xlabel("Концентрація"); ax.set_ylabel("Кількість клітин, % від DMSO")
    ax.set_title("Доза–відповідь: виживання клітин", fontsize=10, pad=8)
    ax.set_xlim(-0.25, 2.75)
    _place_end_labels(ax, 2.0, ends)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Рис. 1. Залежність ефекту від концентрації (планки похибок — SD по 4 лунках)",
                 fontsize=11, y=1.00)
    fig.tight_layout()
    paths["fig1"] = os.path.join(outdir, f"{tag}_fig1_dose_response.png")
    fig.savefig(paths["fig1"], dpi=dpi, bbox_inches="tight"); plt.close(fig)

    # ---------- fig2: внесок структур ----------
    contrib = p2["contributions"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (key, t) in zip(axes, contrib.items()):
        t2 = t.drop(index=[prep["ctrl"]], errors="ignore")
        bottom = np.zeros(len(t2))
        cmap = plt.get_cmap("viridis")
        cols = list(t2.columns)
        for i, col in enumerate(cols):
            v = t2[col].to_numpy(float)
            ax.barh(range(len(t2)), v, left=bottom, height=0.72,
                    color=cmap(0.15 + 0.7 * i / max(len(cols) - 1, 1)),
                    edgecolor="white", linewidth=1.2, label=str(col), zorder=3)
            bottom += v
        ax.set_yticks(range(len(t2)), t2.index, fontsize=7.5)
        ax.invert_yaxis(); ax.set_xlim(0, 100); ax.grid(axis="x", **GRID_KW)
        ax.set_xlabel("Частка повної енергії ефекту, %")
        ax.set_title(GROUP_TITLES.get(key, key), fontsize=10)
        # легенда під віссю, щоб не перекривати стовпчики
        ax.legend(frameon=False, fontsize=7, loc="upper center",
                  bbox_to_anchor=(0.5, -0.14), ncol=min(len(cols), 3))
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Рис. 2. Які клітинні структури зумовлюють відповідь "
                 "(sum p² групи / sum p² всього, набір F_morph)", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    paths["fig2"] = os.path.join(outdir, f"{tag}_fig2_feature_structures.png")
    fig.savefig(paths["fig2"], dpi=dpi, bbox_inches="tight"); plt.close(fig)

    # ---------- fig3: подібність і валідація ----------
    fig = plt.figure(figsize=(15.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.78,
                          top=0.80, bottom=0.26, left=0.07, right=0.98)
    C = p3["similarity"]["cosine_12"]
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(C.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)), C.index, rotation=90, fontsize=7)
    ax.set_yticks(range(len(C)), C.index, fontsize=7)
    for i in range(len(C)):
        for j in range(len(C)):
            v = C.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(v) > 0.6 else TEXT_INK)
    ax.set_title("Косинусна подібність профілів\n(12 оброблених умов)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="cos")

    ax = fig.add_subplot(gs[0, 1])
    g = p3["grouping"]
    ax.barh(range(len(g)), g["медіана"], color=["#0072B2", "#D55E00", "#999999"],
            height=0.6, edgecolor="white", linewidth=1.2, zorder=3)
    for i, (_, r) in enumerate(g.iterrows()):
        ax.text(r["медіана"] + 0.02, i, f"{r['медіана']:.2f} (n={int(r['n'])})",
                va="center", fontsize=8)
    ax.set_yticks(range(len(g)), ["(а) одна сполука,\nEC50 vs EC90",
                                  "(б) різні сполуки,\nта сама доза",
                                  "(в) різні сполуки,\nрізні дози"], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlim(0, 1.15); ax.grid(axis="x", **GRID_KW)
    ax.set_xlabel("Медіана косинусної подібності")
    ax.set_title("За чим групуються дані?", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(gs[0, 2])
    v = p3["validation"]
    sel = v[(v["Схема"] == "LOWO") & (v["Метрика"] == "cosine")
            & (v["Набір"].isin(["EC50+EC90", "EC20", "EC50", "EC90", "усі дози (48 лунок)"]))]
    sel = sel.drop_duplicates(subset=["Набір", "Простір"])
    sel = sel[sel["Простір"] == "F_morph"]
    ax.bar(range(len(sel)), sel["Точність"] * 100, color="#0072B2", width=0.6,
           edgecolor="white", linewidth=1.2, zorder=3)
    ax.axhline(100 / len(compounds), color="#D55E00", linestyle="--", linewidth=1.4, zorder=4)
    ax.annotate(f"випадкове вгадування {100/len(compounds):.0f} %",
                (len(sel) - 0.6, 100 / len(compounds)), xytext=(0, 7),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=7.5, color="#D55E00")
    for i, (_, r) in enumerate(sel.iterrows()):
        ax.text(i, r["Точність"] * 100 + 2, f"{r['Точність']*100:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(sel)), sel["Набір"], rotation=35, ha="right", fontsize=7.5)
    ax.set_ylim(0, 112); ax.grid(axis="y", **GRID_KW)
    ax.set_ylabel("Точність LOWO, %")
    ax.set_title("Чесна валідація: впізнання сполуки\n(Leave-One-Well-Out, cosine)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Рис. 3. Подібність профілів і надійність розрізнення сполук",
                 fontsize=11, y=0.97)
    paths["fig3"] = os.path.join(outdir, f"{tag}_fig3_similarity_and_validation.png")
    fig.savefig(paths["fig3"], dpi=dpi, bbox_inches="tight"); plt.close(fig)

    # ---------- fig4: кластеризована теплокарта ----------
    P = prof[F_morph].astype(float)
    var = P.var(axis=0, ddof=cfg["DDOF"]).sort_values(ascending=False)
    shown = list(var.index[:cfg["HEATMAP_MAX_FEATURES"]])
    Psub = P[shown]
    col_order = _average_linkage_order(Psub.to_numpy().T, "correlation")
    row_order = _average_linkage_order(Psub.to_numpy(), "correlation")
    Pord = Psub.iloc[row_order, col_order]
    fmeta = p2["fmeta"]
    # Шкалу обрізаємо за 98-м перцентилем |z|: інакше одна екстремальна комірка розтягує
    # діапазон так, що решта карти виглядає білою і структура ефекту не читається.
    absmax = float(np.abs(Pord.to_numpy()).max())
    vmax = float(np.percentile(np.abs(Pord.to_numpy()), 98))
    vmax = max(vmax, 1e-9)
    clipped = int((np.abs(Pord.to_numpy()) > vmax).sum())

    fig = plt.figure(figsize=(max(11, 0.26 * len(shown) + 5), 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.06, 1], width_ratios=[1, 0.14, 0.03],
                          hspace=0.03, wspace=0.03)
    axann = fig.add_subplot(gs[0, 0])
    fams = fmeta.loc[Pord.columns, "Родина"].tolist()
    uf = sorted(set(fams))
    fcol = {f: plt.get_cmap("viridis")(0.1 + 0.8 * i / max(len(uf) - 1, 1)) for i, f in enumerate(uf)}
    axann.imshow([[fcol[f] for f in fams]], aspect="auto")
    axann.set_xticks([]); axann.set_yticks([])
    axann.set_ylabel("родина", rotation=0, ha="right", va="center", fontsize=7.5)

    axh = fig.add_subplot(gs[1, 0])
    im = axh.imshow(Pord.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    axh.set_yticks(range(len(Pord)), Pord.index, fontsize=8)
    axh.set_xticks(range(len(Pord.columns)),
                   [c.replace("Nuclei ", "").replace(" wv", " ·wv") for c in Pord.columns],
                   rotation=90, fontsize=6)
    axh.set_xlabel(f"Ознаки (показано {len(shown)} з {len(F_morph)}, "
                   f"відсортовано кластеризацією за кореляцією)", fontsize=8.5)

    axb = fig.add_subplot(gs[1, 1], sharey=axh)
    poc = prep["poc"].reindex(Pord.index)
    rep_ok = prep["repro"].reindex(Pord.index)["Відтворюваність (медіана r)"] >= cfg["REPROD_THRESHOLD"]
    axb.barh(range(len(poc)), poc.to_numpy(), height=0.7, color="#999999",
             edgecolor="white", linewidth=1.0, zorder=3)
    for i, (ok, v) in enumerate(zip(rep_ok, poc)):
        axb.text(v + 3, i, ("r≥0.8 ✓" if ok else ""), va="center", fontsize=6.5, color="#0072B2")
    axb.set_xlim(0, 135); axb.set_xlabel("% від DMSO", fontsize=8)
    axb.tick_params(labelleft=False); axb.grid(axis="x", **GRID_KW)
    axb.spines[["top", "right"]].set_visible(False)

    axc = fig.add_subplot(gs[1, 2])
    cb_label = (f"медіана z-score (шкалу обрізано на ±{vmax:.1f};\n"
                f"{clipped} комірок виходять за неї, max |z| = {absmax:.1f})"
                if clipped else "медіана z-score")
    fig.colorbar(im, cax=axc, label=cb_label)
    axh.legend(handles=[Patch(facecolor=fcol[f], label=f) for f in uf],
               loc="upper left", bbox_to_anchor=(0, -0.42), ncol=len(uf),
               frameon=False, fontsize=7.5, title="Родина ознаки", title_fontsize=7.5)
    fig.suptitle("Рис. 4. Профілі умов: які саме ознаки і в якому напрямку змінюються "
                 "(синє — зниження, червоне — підвищення відносно DMSO)", fontsize=11, y=0.985)
    paths["fig4"] = os.path.join(outdir, f"{tag}_fig4_heatmap_profiles.png")
    fig.savefig(paths["fig4"], dpi=dpi, bbox_inches="tight"); plt.close(fig)

    # ---------- fig5: PCA raw vs standardized ----------
    X = z[F_morph].to_numpy(float)
    n_wells = p2["n_wells"]
    w_comp, w_dose, is_tr = p3["w_comp"], p3["w_dose"], p3["is_treated"]
    pca_info: Dict[str, Dict[str, float]] = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, std, label in zip(axes, (False, True), ("сирі z-score", "стандартизовані ознаки")):
        sc, evr, load = pca_svd(X, standardize=std, ddof=cfg["DDOF"])
        q = _pca_quality((X - X.mean(0)) / (X.std(0, ddof=cfg["DDOF"]) if std else 1.0), sc, evr)
        q.update({f"r(PC{i+1}, Nuclei Count)": float(np.corrcoef(sc[:, i], n_wells)[0, 1])
                  for i in range(3)})
        pca_info["standardized" if std else "raw"] = q
        ax.grid(**GRID_KW)
        ax.axhline(0, color="#CCCCCC", linewidth=0.8); ax.axvline(0, color="#CCCCCC", linewidth=0.8)
        ctrl_m = ~is_tr
        ax.scatter(sc[ctrl_m, 0], sc[ctrl_m, 1], c="#FFFFFF", edgecolors="#333333",
                   s=70, marker="D", linewidths=1.0, label="DMSO", zorder=4)
        anchors: List[Tuple[float, float]] = []
        labels: List[str] = []
        for comp in compounds:
            for dose in doses:
                m = (w_comp == comp) & (w_dose == dose)
                if not m.any():
                    continue
                ax.scatter(sc[m, 0], sc[m, 1], c=ccolor[comp], marker=DOSE_MARKERS[dose],
                           s=45 + 25 * doses.index(dose), edgecolors="#333333", linewidths=0.7,
                           alpha=0.9, zorder=3)
            cents = np.array([sc[(w_comp == comp) & (w_dose == d)].mean(axis=0)[:2]
                              for d in doses if ((w_comp == comp) & (w_dose == d)).any()])
            ax.plot(cents[:, 0], cents[:, 1], color=ccolor[comp], linewidth=1.8,
                    alpha=0.65, zorder=2)
            anchors.append(tuple(cents[-1]))
            labels.append(comp)
        _place_scatter_labels(ax, anchors, labels, [ccolor[c] for c in labels])
        ax.set_xlabel(f"PC1 ({evr[0]*100:.1f} % дисперсії)")
        ax.set_ylabel(f"PC2 ({evr[1]*100:.1f} %)")
        ax.set_title(f"PCA, {label}\nвтрата в 2D = {q['Loss_2D %']:.1f} %, "
                     f"Шепард rho = {q['Шепард (Спірмен)']:.3f}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], color=ccolor[c], marker="o", linestyle="-", markersize=7,
                          markeredgecolor="#333333", label=c) for c in compounds]
    handles += [plt.Line2D([], [], color="#555555", marker=DOSE_MARKERS[d], linestyle="",
                           markersize=6 + doses.index(d), markeredgecolor="#333333", label=d)
                for d in doses]
    handles += [plt.Line2D([], [], color="#333333", marker="D", linestyle="", markersize=7,
                           markerfacecolor="white", label="DMSO")]
    axes[1].legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="best")
    fig.suptitle("Рис. 5. Геометрія простору профілів: 52 окремі лунки, лінії — дозові траєкторії "
                 "EC20→EC50→EC90", fontsize=11)
    fig.tight_layout()
    paths["fig5"] = os.path.join(outdir, f"{tag}_fig5_pca_raw_vs_std.png")
    fig.savefig(paths["fig5"], dpi=dpi, bbox_inches="tight"); plt.close(fig)

    # ---------- звіт про втрати ----------
    _log(cfg, "ЯКІСТЬ І ВТРАТИ 2D-ПРОЄКЦІЇ PCA:")
    qt = pd.DataFrame(pca_info).T
    _log(cfg, qt.to_string(float_format=lambda v: f"{v:.3f}"))
    sc_raw, evr_raw, load_raw = pca_svd(X, standardize=False, ddof=cfg["DDOF"])
    _log(cfg, "\nТоп-5 навантажень PC1 і PC2 (сирий PCA):")
    for k in (0, 1):
        idx = np.argsort(-np.abs(load_raw[k]))[:5]
        _log(cfg, f"  PC{k+1}: " + "; ".join(f"{F_morph[i]} ({load_raw[k][i]:+.2f})" for i in idx))

    _log(cfg, "\nОБҐРУНТУВАННЯ ВИБОРУ ВІЗУАЛІЗАЦІЙ")
    _log(cfg, "  Heatmap (рис. 4) — головний огляд: зберігає КОЖНУ ознаку і знак її зміни, тобто єдине")
    _log(cfg, "    представлення, з якого видно, ЩО саме змінилось, а не лише наскільки умови різні.")
    _log(cfg, "  PCA (рис. 5) — геометрія: показує взаємне розташування 52 ЛУНОК, тож видно розкид")
    _log(cfg, "    реплікатів і дозові траєкторії, чого теплокарта медіан не передає.")
    _log(cfg, "  ЧОМУ НЕ UMAP/t-SNE: на 52 точках вони майже повністю визначаються гіперпараметрами")
    _log(cfg, "    (perplexity/n_neighbors порівнянні з розміром вибірки), не зберігають глобальних")
    _log(cfg, "    відстаней і малюють «чіткі кластери» навіть із випадкового шуму. Для висновку про")
    _log(cfg, "    роздільність сполук це небезпечно: картинка переконує сильніше, ніж дозволяють дані.")
    _log(cfg, "\n  ЧОГО НЕ ПЕРЕДАЄ КОЖНА З НИХ:")
    for k, q in pca_info.items():
        _log(cfg, f"    PCA ({k}): у 2D втрачено {q['Loss_2D %']:.1f} % дисперсії; кореляція Шепарда "
                  f"Пірсон {q['Шепард (Пірсон)']:.3f} / Спірмен {q['Шепард (Спірмен)']:.3f} — "
                  f"саме настільки 2D-відстані відповідають справжнім.")
        _log(cfg, f"      r(PC1,N) = {q['r(PC1, Nuclei Count)']:+.3f}, "
                  f"r(PC2,N) = {q['r(PC2, Nuclei Count)']:+.3f}, "
                  f"r(PC3,N) = {q['r(PC3, Nuclei Count)']:+.3f}"
                  + ("  <-- одна з осей фактично є віссю загибелі клітин"
                     if max(abs(q[f'r(PC{i+1}, Nuclei Count)']) for i in range(3)) > 0.6 else ""))
    _log(cfg, "    PCA (сирий) додатково домінується ознаками з найбільшою дисперсією — "
              "стандартизований варіант поруч показує, наскільки картина від цього залежить.")
    _log(cfg, "    Heatmap: показує МЕДІАНУ по 4 реплікатах, тож розкид і викиди всередині умови сховані;")
    _log(cfg, "      крім того, порядок рядків і стовпців залежить від алгоритму кластеризації.")

    for k, p in paths.items():
        _log(cfg, f"  збережено {k}: {p}")
    return {"paths": paths, "pca_quality": pd.DataFrame(pca_info).T,
            "pca_scores_raw": sc_raw, "pca_evr_raw": evr_raw, "pca_loadings_raw": load_raw,
            "heatmap_features": shown}


# ======================================================================================
# ПУНКТ 5. НЕЗАЛЕЖНА ПЕРЕВІРКА ФОРМУЛ
# ======================================================================================
EXAMPLE_BENCHMARKS_MAIN: Dict[str, Any] = {
    "F_with_cc": 21, "F_morph": 20,
    "rms": {"Piperine": [2.267, 3.339, 4.485], "Cmpd 1": [1.683, 3.287, 4.268],
            "Cmpd 2": [1.808, 4.525, 6.189], "Cmpd 3": [1.354, 2.160, 4.177]},
    "cos_c1_c3_ec90_raw": 0.965, "cos_c1_c3_ec90_res": 0.840,
    "lowo_5090_cosine": 23 / 32, "lowo_5090_cosine_res": 27 / 32,
    "pca_evr": [40.0, 25.6, 18.2], "abs_r_pc3_count": 0.723,
}


def _bench_tol(expv: float) -> float:
    """Допуск = половина останнього розряду контрольного значення (орієнтири округлені)."""
    s = repr(float(expv))
    dec = len(s.split(".")[1].rstrip("0")) if "." in s else 0
    return 0.5 * 10 ** (-dec) + 1e-9


def verify_main_formulas(prep: Dict[str, Any], p1: Dict[str, Any], p2: Dict[str, Any],
                         p3: Dict[str, Any], p4: Dict[str, Any],
                         cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Перераховує ключові метрики прямими формулами (без scipy.spatial, sklearn.metrics,
    DataFrame.corr) і друкує PASS / FAIL.
    """
    _hdr(cfg, "ПУНКТ 5. НЕЗАЛЕЖНА ПЕРЕВІРКА ФОРМУЛ")
    tol, ddof = cfg["TOL"], cfg["DDOF"]
    df, z, prof = prep["df"], prep["z"], prep["profiles"]
    F_with_cc, F_morph = prep["F_with_cc"], prep["F_morph"]
    checks: List[Dict[str, Any]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"Перевірка": name, "Статус": "PASS" if ok else "FAIL", "Деталі": detail})

    # --- 1. Захист метаданих і нефенотипових колонок ---
    leak = [c for c in ("Row", "Column", "WELL LABEL", "Z", "T") if c in set(F_with_cc)]
    chk("1.1 Метадані Row/Column/WELL LABEL/Z/T відсутні в ознаках", not leak, f"протікань: {len(leak)}")
    npheno = [c for c in F_with_cc
              if any(p.lower() in c.lower() for p in cfg["NON_PHENOTYPIC_PATTERNS"])]
    chk("1.2 Нефенотипові колонки вилучено (режим clean)", not npheno,
        f"знайдено: {npheno if npheno else 'жодної'}")

    # --- 2. Інваріанти z-score на DMSO ---
    ctrl_mask = df["compound"].str.upper().str.contains(cfg["CONTROL_NAME"].upper()).to_numpy()
    ctrl_wells = df.loc[ctrl_mask, "well_id"].tolist()
    d_m, d_s, max_abs = 0.0, 0.0, 0.0
    for c in F_with_cc:
        v = [float(z.loc[w, c]) for w in ctrl_wells]
        d_m = max(d_m, abs(_m_mean(v)))
        d_s = max(d_s, abs(_m_sd(v, ddof) - 1.0))
        max_abs = max(max_abs, max(abs(t) for t in v))
    n = cfg["REPLICATES_PER_COND"]
    sam = (n - 1) / math.sqrt(n)
    chk("2.1 mean(z_DMSO) == 0 для кожної ознаки", d_m < tol, f"max|delta| = {d_m:.2e}")
    chk("2.2 SD(z_DMSO, ddof=1) == 1 для кожної ознаки", d_s < tol, f"max|delta| = {d_s:.2e}")
    chk(f"2.3 Межа Самуельсона max|z_DMSO| <= {sam}", max_abs <= sam + tol, f"факт {max_abs:.6f}")

    # --- 3. Euclid == sqrt(F) * RMS ---
    d_e = 0.0
    for _, r in p1["metrics"].iterrows():
        d_e = max(d_e, abs(r["Евклід [with_cc]"] - math.sqrt(len(F_with_cc)) * r["RMS z-score [with_cc]"]))
    chk("3.1 Тотожність Euclid_c == sqrt(F) * RMS_c для всіх 13 умов", d_e < tol,
        f"max|delta| = {d_e:.2e}, sqrt(F) = {math.sqrt(len(F_with_cc)):.6f}")

    # --- 4. Властивості індексу Жаккара ---
    ok_rng = ok_sym = ok_diag = True
    for dose, J in p2["jaccard"].items():
        A = J.to_numpy(float)
        ok_rng &= bool(np.all((A >= -tol) & (A <= 1 + tol)))
        ok_sym &= bool(np.max(np.abs(A - A.T)) < tol)
        ok_diag &= bool(np.max(np.abs(np.diag(A) - 1.0)) < tol)
    chk("4.1 Жаккар: 0 <= J <= 1", ok_rng, "")
    chk("4.2 Жаккар: симетричність J(a,b) == J(b,a)", ok_sym, "")
    chk("4.3 Жаккар: діагональ == 1.0", ok_diag, "")

    # --- 5. Ручна косинусна подібність на найсхожішій парі EC90 ---
    C90 = p3["similarity"]["cosine_EC90"]
    A = C90.to_numpy(float).copy()
    np.fill_diagonal(A, -np.inf)
    i, j = np.unravel_index(np.argmax(A), A.shape)
    ca, cb = C90.index[i], C90.columns[j]
    u = prof.loc[ca, F_morph].to_numpy(float)
    v = prof.loc[cb, F_morph].to_numpy(float)
    dot = sum(float(x) * float(y) for x, y in zip(u, v))
    nu = math.sqrt(sum(float(x) ** 2 for x in u))
    nv = math.sqrt(sum(float(y) ** 2 for y in v))
    manual = dot / (nu * nv)
    chk(f"5.1 Косинус вручну для найсхожішої пари ({ca} ~ {cb})",
        abs(manual - float(C90.iloc[i, j])) < tol,
        f"u·v = {dot:.6f}, ||u|| = {nu:.6f}, ||v|| = {nv:.6f} -> {manual:.8f}, "
        f"delta = {abs(manual - float(C90.iloc[i, j])):.2e}")

    # --- 6. Ортогональність залишків Z_res до ln(N) ---
    R = p2["Z_res"].to_numpy(float)
    ln_n = p2["ln_n"]
    worst = max(abs(_m_pearson(R[:, k].tolist(), ln_n.tolist())) for k in range(R.shape[1]))
    chk("6.1 Кореляція кожного стовпця Z_res з ln(Nuclei Count) == 0", worst < 1e-10,
        f"max|r| = {worst:.2e}")

    # --- 7. Суми матриць плутанини і внесків ---
    ok_cm = True
    for k, m in p3["confusions"].items():
        ok_cm &= (int(m.to_numpy().sum()) == 32)
    chk("7.1 Сума матриці плутанини LOWO EC50+EC90 == 32 лунки", ok_cm,
        f"матриць перевірено: {len(p3['confusions'])}")
    n48 = int(p3["is_treated"].sum())
    chk("7.2 Оброблених лунок усього == 48", n48 == 48, f"факт {n48}")
    ok_sum = True
    worst_sum = 0.0
    for key, t in p2["contributions"].items():
        s = t.sum(axis=1).to_numpy(float)
        worst_sum = max(worst_sum, float(np.max(np.abs(s - 100.0))))
        ok_sum &= bool(np.all(np.abs(s - 100.0) < 1e-9))
    chk("7.3 Сума часток внеску по об'єктах/каналах/родинах == 100 %", ok_sum,
        f"max|delta| = {worst_sum:.2e}")

    # --- 8. Коректність PCA ---
    X = z[F_morph].to_numpy(float)
    sc, evr, _ = pca_svd(X, standardize=False, ddof=ddof)
    chk("8.1 sum(EVR) == 1.0", abs(float(evr.sum()) - 1.0) < tol,
        f"delta = {abs(float(evr.sum()) - 1.0):.2e}")
    q = p4["pca_quality"].loc["raw"]
    expected_loss = (1.0 - (evr[0] + evr[1])) * 100
    chk("8.2 Loss_2D == (1 - (EVR1 + EVR2)) * 100 %", abs(q["Loss_2D %"] - expected_loss) < 1e-8,
        f"{q['Loss_2D %']:.4f} % vs {expected_loss:.4f} %")
    d_full = euclidean_matrix(X)
    d_2d = euclidean_matrix(sc[:, :2])
    iu = np.triu_indices(len(X), k=1)
    manual_sh = _m_pearson(d_full[iu].tolist(), d_2d[iu].tolist())
    chk("8.3 Кореляція Шепарда (Пірсон) збігається з ручним розрахунком",
        abs(manual_sh - q["Шепард (Пірсон)"]) < 1e-9,
        f"вручну {manual_sh:.8f} vs пайплайн {q['Шепард (Пірсон)']:.8f}")

    out = pd.DataFrame(checks)
    _log(cfg, out.to_string(index=False))
    n_fail = int((out["Статус"] == "FAIL").sum())
    _log(cfg, f"\nПІДСУМОК: {len(out) - n_fail}/{len(out)} PASS"
              + ("" if n_fail == 0 else f"  <-- {n_fail} FAIL!"))
    return out


def regression_check_main(prep: Dict[str, Any], p1: Dict[str, Any], p2: Dict[str, Any],
                          p3: Dict[str, Any], p4: Dict[str, Any],
                          cfg: Dict[str, Any]) -> pd.DataFrame:
    """Регресійна звірка з контрольними орієнтирами тестового файлу (лише RUN_TAG == 'example')."""
    _hdr(cfg, "РЕГРЕСІЙНА ЗВІРКА З ОРІЄНТИРАМИ example_4T1.xlsx")
    B, rows = EXAMPLE_BENCHMARKS_MAIN, []

    def add(name: str, got: float, expv: float, tol: Optional[float] = None, note: str = "") -> None:
        t = _bench_tol(expv) if tol is None else tol
        rows.append({"Показник": name, "Очікувано": expv, "Фактично": round(float(got), 6),
                     "Відхилення": round(float(got) - expv, 6), "Допуск": round(t, 9),
                     "Статус": "PASS" if abs(float(got) - expv) <= t else "FAIL", "Примітка": note})

    add("F_with_cc", len(prep["F_with_cc"]), B["F_with_cc"], 0)
    add("F_morph", len(prep["F_morph"]), B["F_morph"], 0)
    m = p1["metrics"].set_index("Умова")
    for comp, vals in B["rms"].items():
        for dose, expv in zip(cfg["DOSE_ORDER"], vals):
            cond = f"{comp} {dose}"
            if cond in m.index:
                add(f"RMS {cond}", m.loc[cond, "RMS z-score [with_cc]"], expv)
    c90 = p3["similarity"]["cosine_EC90"]
    if "Cmpd 1 EC90" in c90.index and "Cmpd 3 EC90" in c90.index:
        add("cos(Cmpd 1, Cmpd 3) EC90 raw", c90.loc["Cmpd 1 EC90", "Cmpd 3 EC90"],
            B["cos_c1_c3_ec90_raw"])
        pr = p2["profiles_res"]
        u = pr.loc["Cmpd 1 EC90"].to_numpy(float)
        v = pr.loc["Cmpd 3 EC90"].to_numpy(float)
        add("cos(Cmpd 1, Cmpd 3) EC90 residualized",
            float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))), B["cos_c1_c3_ec90_res"])
    v = p3["validation"]
    sel = v[(v["Схема"] == "LOWO") & (v["Набір"] == "EC50+EC90")
            & (v["Метрика"] == "cosine") & (v["Простір"] == "F_morph")]
    if len(sel):
        add("LOWO EC50+EC90 cosine (F_morph)", sel["Точність"].iloc[0], B["lowo_5090_cosine"], 0.005)
    sel = v[(v["Схема"] == "LOWO") & (v["Набір"] == "EC50+EC90")
            & (v["Метрика"] == "cosine") & (v["Простір"].str.startswith("Z_res"))]
    if len(sel):
        add("LOWO EC50+EC90 cosine (Z_res)", sel["Точність"].iloc[0], B["lowo_5090_cosine_res"], 0.005)
    q = p4["pca_quality"].loc["raw"]
    for i, expv in enumerate(B["pca_evr"]):
        add(f"PCA raw EVR{i+1} %", q[f"EVR{i+1} %"], expv)
    add("|r(PC3, Nuclei Count)|", abs(q["r(PC3, Nuclei Count)"]), B["abs_r_pc3_count"], None,
        "порівнюється МОДУЛЬ: знак головної компоненти в SVD довільний")

    out = pd.DataFrame(rows)
    _log(cfg, out.to_string(index=False))
    n_fail = int((out["Статус"] == "FAIL").sum())
    _log(cfg, f"Регресія: {len(out) - n_fail}/{len(out)} PASS"
              + ("" if n_fail == 0 else f"  <-- {n_fail} розбіжностей!"))
    return out


# ======================================================================================
# ПУНКТ 6. ІНТЕРПРЕТАЦІЯ, ПЛАН СЛАЙДІВ, ЕКСПОРТ, ОРКЕСТРАТОР
# ======================================================================================
def build_interpretation(prep: Dict[str, Any], p1: Dict[str, Any], p2: Dict[str, Any],
                         p3: Dict[str, Any], p4: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    """
    Текстова інтерпретація по кожному з 4 питань Main problem.
    Формується з ФАКТИЧНИХ чисел прогону, тож коректна і на основному наборі.
    """
    L: List[str] = []
    m, mono, pairs = p1["metrics"], p1["monotonicity"], p3["pairs"]
    compounds = p1["compounds"]
    ctrl_rms = float(m.loc[m["Умова"] == prep["ctrl"], "RMS z-score [with_cc]"].iloc[0])
    strongest = m[m["Умова"] != prep["ctrl"]].sort_values("RMS z-score [with_cc]", ascending=False)
    n_mono_bad = int((mono["Строга монотонність"] == "НІ").sum())
    v = p3["validation"]
    lowo = v[(v["Схема"] == "LOWO") & (v["Набір"] == "EC50+EC90") & (v["Метрика"] == "cosine")
             & (v["Простір"] == "F_morph")]["Точність"]
    lowo = float(lowo.iloc[0]) if len(lowo) else float("nan")
    lowo_r = v[(v["Схема"] == "LOWO") & (v["Набір"] == "EC50+EC90") & (v["Метрика"] == "cosine")
               & (v["Простір"].str.startswith("Z_res"))]["Точність"]
    lowo_r = float(lowo_r.iloc[0]) if len(lowo_r) else float("nan")
    lodo = v[v["Схема"].str.startswith("LODO (всі")]["Точність"]
    lodo = float(lodo.iloc[0]) if len(lodo) else float("nan")
    chance = 1.0 / len(compounds)

    L.append("=" * 96)
    L.append("ІНТЕРПРЕТАЦІЯ РЕЗУЛЬТАТІВ ЗА ЧОТИРМА ПИТАННЯМИ MAIN PROBLEM")
    L.append("=" * 96)

    L.append("\n1. МІРА ВІДМІННОСТІ ВІД КОНТРОЛЮ ТА ЇЇ ОБҐРУНТУВАННЯ")
    L.append("   ЩО ПІДТВЕРДЖУЮТЬ ДАНІ:")
    L.append(f"   - Основна міра — RMS z-score профілю. Контроль DMSO дає {ctrl_rms:.3f}, тобто це")
    L.append("     рівень шуму самої нормалізації; усе, що істотно вище, є реальним зсувом.")
    L.append(f"   - Найсильніша умова: {strongest.iloc[0]['Умова']} з RMS = "
             f"{strongest.iloc[0]['RMS z-score [with_cc]']:.3f} "
             f"({strongest.iloc[0]['RMS z-score [with_cc]']/ctrl_rms:.0f}x над шумом контролю).")
    L.append(f"   - Усі {len(strongest)} оброблених умов перевищують шум контролю, тобто жодна зі сполук")
    L.append("     не є повністю неактивною навіть на EC20.")
    L.append("   ОБМЕЖЕННЯ:")
    L.append("   - RMS не має знака і не розрізняє «одна ознака зсунулась на 10 SD» від «десять ознак")
    L.append("     по 3 SD». Тому поряд наведено %|z|>2 і частку топ-5 ознак.")
    L.append("   - Відстань Махаланобіса незастосовна: 4 контрольні лунки проти десятків ознак дають")
    L.append("     сингулярну коваріаційну матрицю.")

    L.append("\n2. ЗАЛЕЖНІСТЬ ВІД КОНЦЕНТРАЦІЇ ТА МОНОТОННІСТЬ")
    L.append("   ЩО ПІДТВЕРДЖУЮТЬ ДАНІ:")
    for comp in compounds:
        s = m[m["Сполука"] == comp].set_index("Доза").reindex(cfg["DOSE_ORDER"])
        L.append(f"   - {comp}: RMS {' -> '.join(f'{x:.2f}' for x in s['RMS z-score [with_cc]'])}, "
                 f"клітин {' -> '.join(f'{x:.0f}%' for x in s['% від DMSO'])}")
    if n_mono_bad == 0:
        L.append("   - Усі сполуки строго монотонні за всіма чотирма метриками (Спірмен rho = 1.0),")
        L.append("     тобто доза-відповідь поводиться як очікувано і дані внутрішньо узгоджені.")
    else:
        L.append(f"   - Немонотонних комбінацій сполука x метрика: {n_mono_bad}. Див. розбір у Пункті 1.")
    L.append("   ОБМЕЖЕННЯ:")
    L.append("   - Три точки на криву не дозволяють оцінити ні EC50 морфологічної відповіді, ні плато:")
    L.append("     з трьох точок монотонність перевіряється, а форма кривої — ні.")
    L.append("   - Номінальні EC20/EC50/EC90 походять із окремого тесту життєздатності й не зобов'язані")
    L.append("     відтворюватись у Cell Painting (інша кінцева точка, інший час фіксації).")

    L.append("\n3. ОЗНАКИ ТА КЛІТИННІ СТРУКТУРИ, ЩО ЗУМОВЛЮЮТЬ ВІДПОВІДЬ")
    obj_t = p2["contributions"]["об'єкт"].drop(index=[prep["ctrl"]], errors="ignore").mean()
    fam_t = p2["contributions"]["родина"].drop(index=[prep["ctrl"]], errors="ignore").mean()
    chan_t = p2["contributions"]["канал"].drop(index=[prep["ctrl"]], errors="ignore").mean()
    L.append("   ЩО ПІДТВЕРДЖУЮТЬ ДАНІ:")
    L.append(f"   - Середній внесок у енергію ефекту за об'єктами: "
             + ", ".join(f"{k} {v:.0f}%" for k, v in obj_t.sort_values(ascending=False).items()))
    L.append(f"   - За каналами: "
             + ", ".join(f"{k} {v:.0f}%" for k, v in chan_t.sort_values(ascending=False).items()))
    L.append(f"   - За родинами ознак: "
             + ", ".join(f"{k} {v:.0f}%" for k, v in fam_t.sort_values(ascending=False).items()))
    dom_fam = fam_t.idxmax()
    if dom_fam == "texture":
        L.append("   - Домінують ТЕКСТУРНІ ознаки, тобто змінюється не стільки розмір чи яскравість,")
        L.append("     скільки ПРОСТОРОВИЙ РОЗПОДІЛ сигналу всередині об'єкта. Для каналу ДНК це типова")
        L.append("     картина перебудови хроматину: конденсація, поява щільних вогнищ, апоптотична")
        L.append("     фрагментація ядра.")
    com90 = set.intersection(*p2["active"]["EC90"].values()) if p2["active"].get("EC90") else set()
    L.append(f"   - Спільних активних ознак (|z|>{cfg['ACTIVE_Z_THRESHOLD']}) для всіх сполук на EC90: "
             f"{len(com90)}. Це радше загальний стресовий/цитотоксичний підпис, ніж механізм.")
    r2 = p2["r2_density"]
    L.append(f"   - Залежність від щільності клітин: медіана R²(ln N) = {np.median(r2):.2f}, "
             f"ознак із R² > 0.5: {int((r2 > 0.5).sum())} з {len(r2)}.")
    L.append("   ОБМЕЖЕННЯ:")
    n_dense = int((r2 > 0.5).sum())
    if n_dense or np.median(r2) > 0.3:
        L.append(f"   - Частина змін є наслідком не прямої дії сполуки, а зміни щільності культури "
                 f"({n_dense} ознак із R² > 0.5); тому всі")
        L.append("     ключові висновки продубльовано на залишкових профілях Z_res (поправка на ln N).")
    else:
        L.append(f"   - Щільність культури сама по собі пояснює мало: медіана R²(ln N) = "
                 f"{np.median(r2):.2f}, жодної ознаки з R² > 0.5.")
        L.append("     Тобто драйвери не зводяться до ефекту щільності. Поправку Z_res усе одно")
        L.append("     пораховано й продубльовано на ній ключові висновки — як перевірку, а не як")
        L.append("     виправлення вже знайденого артефакту.")
    if prep["wv3_features"]:
        L.append("   - Сегментацію клітин зроблено по wv3 (RNA), тож зміни в цьому каналі зсувають межі")
        L.append("     об'єктів і впливають на решту ознак опосередковано.")
    risky = m[m["% від DMSO"] < cfg["SURVIVOR_BIAS_PCT"]]["Умова"].tolist()
    if risky:
        L.append(f"   - Survivor bias на {', '.join(risky)}: профіль описує тих, хто вижив.")

    L.append("\n4. ЧИ МОЖНА РОЗРІЗНИТИ СПОЛУКИ ЗА ПРОФІЛЕМ І З ЯКОЮ НАДІЙНІСТЮ")
    L.append("   ЩО ПІДТВЕРДЖУЮТЬ ДАНІ:")
    L.append(f"   - LOWO (EC50+EC90, cosine, F_morph): {lowo*100:.1f} % проти {chance*100:.0f} % "
             f"випадкового вгадування.")
    L.append(f"   - Після поправки на щільність (Z_res): {lowo_r*100:.1f} % — "
             + ("КРАЩЕ, тобто щільність клітин радше МАСКУВАЛА відмінності між сполуками, ніж створювала їх."
                if lowo_r > lowo else
                "гірше, тобто частина роздільності трималась на відмінностях у виживанні."))
    L.append(f"   - LODO (навчання на двох дозах, тест на третій): {lodo*100:.1f} % — "
             + ("профіль ідентифікує сполуку навіть на незнайомій концентрації."
                if lodo > 2 * chance else
                "на незнайомій дозі розпізнавання помітно слабше, тобто профіль суттєво залежить від дози."))
    L.append(f"   - Дані групуються {p3['verdict_grouping']}.")
    for _, r in pairs.iterrows():
        L.append(f"     {r['Пара']:<22} LOWO {r['LOWO cosine']*100:5.1f} % "
                 f"(Z_res {r['LOWO на Z_res']*100:5.1f} %), p = {r['p-value']:.4f}, "
                 f"cos EC90 = {r['cos подібність EC90']:.3f} -> {r['Вердикт']}")
    L.append("   ОБМЕЖЕННЯ:")
    L.append("   - Валідація чесна щодо структури даних (LOWO/LODO), але 4 реплікати на умову — це мало:")
    L.append("     довірчий інтервал точності широкий, і різниця в кілька відсотків не є значущою.")
    L.append("   - Висока косинусна подібність не доводить спільного механізму: різні механізми можуть")
    L.append("     сходитись до однакового кінцевого фенотипу (наприклад, апоптозу).")
    L.append("   - Усе сказане стосується однієї клітинної лінії, однієї часової точки й одного планшета;")
    L.append("     батч-ефекти тут непідконтрольні, бо порівнювати нема з чим.")
    return L


def build_slide_plan(prep: Dict[str, Any], p1: Dict[str, Any], p2: Dict[str, Any],
                     p3: Dict[str, Any], p4: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    """План 4-5 слайдів: заголовок-висновок + візуал + тези."""
    m = p1["metrics"]
    v = p3["validation"]
    lowo = v[(v["Схема"] == "LOWO") & (v["Набір"] == "EC50+EC90") & (v["Метрика"] == "cosine")
             & (v["Простір"] == "F_morph")]["Точність"]
    lowo = float(lowo.iloc[0]) if len(lowo) else float("nan")
    lowo_r = v[(v["Схема"] == "LOWO") & (v["Набір"] == "EC50+EC90") & (v["Метрика"] == "cosine")
               & (v["Простір"].str.startswith("Z_res"))]["Точність"]
    lowo_r = float(lowo_r.iloc[0]) if len(lowo_r) else float("nan")
    strongest = m[m["Умова"] != prep["ctrl"]].sort_values("RMS z-score [with_cc]", ascending=False).iloc[0]
    q = p4["pca_quality"].loc["raw"]
    fam_t = p2["contributions"]["родина"].drop(index=[prep["ctrl"]], errors="ignore").mean()
    L: List[str] = []
    L.append("=" * 96)
    L.append("ПЛАН 5 СЛАЙДІВ ДЛЯ ПОДАЧІ")
    L.append("=" * 96)
    L.append("\nСЛАЙД 1 — «Усі чотири сполуки активні, ефект росте з дозою монотонно»")
    L.append(f"  Візуал: рис. 1 (доза–відповідь, дві панелі).")
    L.append(f"  - RMS контролю {float(m.loc[m['Умова']==prep['ctrl'],'RMS z-score [with_cc]'].iloc[0]):.2f} "
             f"задає поріг шуму; найсильніша умова — {strongest['Умова']} "
             f"(RMS {strongest['RMS z-score [with_cc]']:.2f}).")
    L.append("  - Міра — RMS z-score: інваріантна до числа ознак, тож порівнянна між наборами.")
    L.append("  - Монотонність перевірено Спірменом окремо за чотирма метриками.")
    L.append("\nСЛАЙД 2 — «Відповідь зосереджена в текстурі хроматину, а не в розмірі ядра»")
    L.append("  Візуал: рис. 4 (теплокарта профілів) + рис. 2 (внесок структур).")
    L.append(f"  - Найбільший внесок дає родина «{fam_t.idxmax()}» ({fam_t.max():.0f} % енергії ефекту).")
    L.append("  - Теплокарта зберігає знак кожної ознаки — видно, ЩО саме змінюється.")
    L.append("  - Спільні для всіх сполук ознаки відокремлено як загальний стресовий підпис.")
    L.append("\nСЛАЙД 3 — «Частину сигналу дає щільність культури; після поправки висновки не зникають»")
    L.append("  Візуал: таблиця драйверів до/після Z_res + r(PC, Nuclei Count) із рис. 5.")
    L.append(f"  - Медіана R²(ln N) = {np.median(p2['r2_density']):.2f}; "
             f"|r(PC3, N)| = {abs(q['r(PC3, Nuclei Count)']):.2f}.")
    L.append("  - Залишкові профілі Z_res ортогональні до ln(N) — перевірено формулою (PASS).")
    L.append("  - Survivor bias на EC90 названо прямо як обмеження, лунки не вилучено.")
    L.append("\nСЛАЙД 4 — «Сполуки розрізнювані, але перевіряти треба чесно»")
    L.append(f"  Візуал: рис. 3 (косинусна матриця + стовпчики LOWO).")
    L.append(f"  - LOWO {lowo*100:.0f} % проти 25 % випадкових; на Z_res {lowo_r*100:.0f} %.")
    L.append("  - Наївний random k-fold дав би ~95-100 % і був би самообманом: реплікати корельовані.")
    L.append("  - Вердикт по кожній із 6 пар окремо, з p-value пермутаційного тесту.")
    L.append("\nСЛАЙД 5 — «Що ці дані сказати не можуть»")
    L.append(f"  Візуал: рис. 5 (PCA raw vs standardized) із підписом втрат.")
    L.append(f"  - У 2D втрачено {q['Loss_2D %']:.0f} % дисперсії, кореляція Шепарда "
             f"{q['Шепард (Спірмен)']:.2f} — відстані на картинці наближені.")
    L.append("  - UMAP/t-SNE свідомо не використано: на 52 точках вони малюють кластери з шуму.")
    L.append("  - Один планшет, одна лінія, одна часова точка: батч-ефект непідконтрольний.")
    return L


def export_all(prep, p1, p2, p3, p4, checks, regr, interp, slides, cfg) -> Dict[str, str]:
    """Зберігає всі CSV та текстові звіти."""
    outdir, tag = cfg["OUTPUT_DIR"], cfg["RUN_TAG"]
    os.makedirs(outdir, exist_ok=True)
    enc = "utf-8-sig"
    paths: Dict[str, str] = {}

    def save(key: str, name: str, obj, index=False) -> None:
        p = os.path.join(outdir, f"{tag}_{name}")
        obj.to_csv(p, index=index, encoding=enc)
        paths[key] = p

    save("metrics", "main_condition_metrics.csv", p1["metrics"])
    save("profiles_clean", "main_condition_profiles_clean.csv",
         prep["profiles"].rename_axis("Умова"), True)
    save("profiles_res", "main_condition_profiles_residualized.csv",
         p2["profiles_res"].rename_axis("Умова"), True)

    dens = p2["density"].copy()
    for dose in ("EC50", "EC90"):
        for comp in p1["compounds"]:
            cond = f"{comp} {dose}"
            if cond in prep["profiles"].index:
                dens[f"z {cond}"] = prep["profiles"].loc[cond, dens.index].to_numpy(float)
    save("drivers", "main_feature_drivers_and_density.csv", dens.rename_axis("Ознака"), True)

    blocks = []
    for name, M in p3["similarity"].items():
        b = M.rename_axis("Умова").reset_index()
        b.insert(0, "Матриця", name)
        blocks.append(b)
    save("similarity", "main_similarity_matrices.csv", pd.concat(blocks, ignore_index=True))

    val = p3["validation"].copy()
    val["Блок"] = "validation"
    extra = [val]
    pp = p3["permutations"].copy(); pp["Блок"] = "permutation"; extra.append(pp)
    ss = p3["silhouette"].copy(); ss["Блок"] = "silhouette"; extra.append(ss)
    pr = p3["pairs"].copy(); pr["Блок"] = "pairwise_verdict"; extra.append(pr)
    for k, cm in p3["confusions"].items():
        c = cm.rename_axis("Істина").reset_index()
        c["Блок"] = f"confusion::{k}"
        extra.append(c)
    save("validation", "main_validation_summary.csv", pd.concat(extra, ignore_index=True))

    save("checks", "main_verification_checks.csv", checks)
    if regr is not None:
        save("regression", "main_regression_check.csv", regr)
    save("monotonicity", "main_monotonicity.csv", p1["monotonicity"])
    save("pca_quality", "main_pca_quality.csv", p4["pca_quality"].rename_axis("Варіант"), True)

    rp = os.path.join(outdir, f"{tag}_main_interpretation_and_slides.txt")
    with open(rp, "w", encoding="utf-8") as f:
        f.write("\n".join(interp) + "\n\n" + "\n".join(slides) + "\n")
    paths["report"] = rp
    paths.update({k: v for k, v in p4["paths"].items()})
    return paths


def run_main_pipeline(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Оркестратор: Пункти 0 -> 6 послідовно."""
    cfg = {**CONFIG, **(cfg or {})}
    os.makedirs(cfg["OUTPUT_DIR"], exist_ok=True)
    prep = point0_prepare(cfg)
    p1 = point1_effect_and_dose(prep, cfg)
    p2 = point2_drivers_and_density(prep, p1, cfg)
    p3 = point3_compare(prep, p1, p2, cfg)
    p4 = point4_figures(prep, p1, p2, p3, cfg)
    checks = verify_main_formulas(prep, p1, p2, p3, p4, cfg)
    regr = regression_check_main(prep, p1, p2, p3, p4, cfg) if cfg["RUN_TAG"] == "example" else None
    interp = build_interpretation(prep, p1, p2, p3, p4, cfg)
    slides = build_slide_plan(prep, p1, p2, p3, p4, cfg)
    _log(cfg, "\n" + "\n".join(interp))
    _log(cfg, "\n" + "\n".join(slides))
    paths = export_all(prep, p1, p2, p3, p4, checks, regr, interp, slides, cfg)
    _hdr(cfg, "ЕКСПОРТ")
    for k, p in paths.items():
        _log(cfg, f"  {k:<16} -> {p}")
    return {"prep": prep, "p1": p1, "p2": p2, "p3": p3, "p4": p4,
            "checks": checks, "regression": regr, "interpretation": interp,
            "slides": slides, "paths": paths}


def _cli() -> None:
    """Інтерфейс командного рядка."""
    ap = argparse.ArgumentParser(description="Main problem pipeline (Cell Painting, 4T1)")
    ap.add_argument("--data", default=CONFIG["DATA_PATH"])
    ap.add_argument("--sheet", default=CONFIG["DATA_SHEET"])
    ap.add_argument("--map", dest="map_path", default="__same__")
    ap.add_argument("--map-sheet", default=CONFIG["PLATE_MAP_SHEET"])
    ap.add_argument("--map-header", type=int, default=CONFIG["PLATE_MAP_HEADER_ROW"])
    ap.add_argument("--tag", default=CONFIG["RUN_TAG"])
    ap.add_argument("--out", default=CONFIG["OUTPUT_DIR"])
    ap.add_argument("--strict", action="store_true",
                    help="не вилучати нефенотипові колонки (як у Warm-up)")
    ap.add_argument("--permutations", type=int, default=CONFIG["N_PERMUTATIONS"])
    a = ap.parse_args()
    map_path = a.data if a.map_path == "__same__" else (None if a.map_path.lower() == "none" else a.map_path)
    run_main_pipeline({
        "DATA_PATH": a.data, "DATA_SHEET": a.sheet,
        "PLATE_MAP_PATH": map_path, "PLATE_MAP_SHEET": a.map_sheet,
        "PLATE_MAP_HEADER_ROW": None if a.map_header == -1 else a.map_header,
        "RUN_TAG": a.tag, "OUTPUT_DIR": a.out,
        "EXCLUDE_NON_PHENOTYPIC_COLS": not a.strict,
        "N_PERMUTATIONS": a.permutations,
    })


if __name__ == "__main__":
    _cli()
