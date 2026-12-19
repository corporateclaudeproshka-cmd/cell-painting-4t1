# -*- coding: utf-8 -*-
"""Стрес-тести plug-and-play: чи переживе пайплайн основний файл з іншим форматом."""
import os, shutil, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from warmup_pipeline import CONFIG, run_warmup_pipeline, classify_columns, load_and_validate_data

SRC = "example_4T1.xlsx"
os.makedirs("tmp", exist_ok=True)
results = []

def case(name, fn):
    try:
        detail = fn()
        results.append((name, "PASS", detail))
    except Exception as e:
        results.append((name, "FAIL", f"{type(e).__name__}: {e}"))
        traceback.print_exc()

# ---------- 1. Класифікатор vs еталонний аркуш «Колонки» ----------
def t1():
    ref = pd.read_excel(SRC, sheet_name="Колонки", header=3).dropna(how="all")
    df, _ = load_and_validate_data({**CONFIG, "DATA_PATH": SRC, "PLATE_MAP_PATH": SRC, "VERBOSE": False})
    mine = classify_columns(df, {**CONFIG, "VERBOSE": False})
    m = ref.merge(mine, on="Колонка", suffixes=("_ref", "_my"))
    assert len(m) == len(ref), f"зіставлено {len(m)} з {len(ref)} колонок"
    diffs = {}
    for f in ["Вердикт", "Об'єкт", "Канал", "Родина"]:
        bad = m[m[f"{f}_ref"].astype(str).str.strip() != m[f"{f}_my"].astype(str).str.strip()]
        if len(bad):
            diffs[f] = bad[["Колонка", f"{f}_ref", f"{f}_my"]].to_dict("records")
    assert not diffs, f"розбіжності: {diffs}"
    return f"{len(m)}/{len(ref)} колонок — Вердикт, Об'єкт, Канал, Родина збігаються з еталоном"

# ---------- 2. CSV + короткий формат лунки 'B2' + окрема карта CSV ----------
def t2():
    d = pd.read_excel(SRC, sheet_name="Дані")
    d["WELL LABEL"] = d["Row"] + d["Column"].astype(str)          # 'B2' замість 'B02'
    d.to_csv("tmp/data_short.csv", index=False, encoding="utf-8")
    mp = pd.read_excel(SRC, sheet_name="Карта", header=3).dropna(how="all")
    mp = mp[mp["Рядок"].astype(str).str.fullmatch(r"[A-Z]")]
    mp["Лунки"] = mp["Рядок"].map(lambda r: ", ".join(f"{r}{c}" for c in range(2, 6)))  # теж короткі
    mp.to_csv("tmp/map_short.csv", index=False, encoding="utf-8")
    r = run_warmup_pipeline({**CONFIG, "DATA_PATH": "tmp/data_short.csv", "DATA_SHEET": None,
                             "PLATE_MAP_PATH": "tmp/map_short.csv", "PLATE_MAP_SHEET": None,
                             "PLATE_MAP_HEADER_ROW": 0, "RUN_TAG": "t2", "OUTPUT_DIR": "tmp/out",
                             "VERBOSE": False})
    assert len(r["kept"]) == 25 and len(r["summary"]) == 13
    assert "O" in set(r["df"]["plate_row"])
    return f"CSV + 'B2'/'O2' -> 52 лунки, 13 умов, F={len(r['kept'])} (ідентично еталону)"

# ---------- 3. Карти немає зовсім -> вбудований fallback ----------
def t3():
    r = run_warmup_pipeline({**CONFIG, "DATA_PATH": SRC, "PLATE_MAP_PATH": None,
                             "RUN_TAG": "t3", "OUTPUT_DIR": "tmp/out", "VERBOSE": False})
    o = r["df"].loc[r["df"]["plate_row"] == "O", "condition"].unique().tolist()
    assert o == ["Cmpd 2 EC20"], o
    return f"fallback-мапінг спрацював, рядок O -> {o[0]}, F={len(r['kept'])}"

# ---------- 4. Колонка кількості з підкресленнями/іншим регістром ----------
def t4():
    d = pd.read_excel(SRC, sheet_name="Дані").rename(
        columns={"Nuclei Nuclei Count wv1": "nuclei_nuclei_count_WV1"})
    d.to_csv("tmp/data_underscore.csv", index=False, encoding="utf-8")
    r = run_warmup_pipeline({**CONFIG, "DATA_PATH": "tmp/data_underscore.csv", "DATA_SHEET": None,
                             "PLATE_MAP_PATH": SRC, "RUN_TAG": "t4", "OUTPUT_DIR": "tmp/out",
                             "VERBOSE": False})
    assert abs(float(r["step1"]["Середня кількість клітин"].iloc[0]) - 3038.75) < 1e-9
    return "назву 'nuclei_nuclei_count_WV1' знайдено автонормалізацією, mean DMSO = 3038.75"

# ---------- 5. Хибна карта (K замість O) має ГУЧНО впасти, а не тихо втратити 4 лунки ----------
def t5():
    mp = pd.read_excel(SRC, sheet_name="Карта", header=3).dropna(how="all")
    mp = mp[mp["Рядок"].astype(str).str.fullmatch(r"[A-Z]")].copy()
    mp.loc[mp["Рядок"] == "O", "Лунки"] = "K02, K03, K04, K05"
    mp.loc[mp["Рядок"] == "O", "Рядок"] = "K"
    mp.to_csv("tmp/map_bad_K.csv", index=False, encoding="utf-8")
    try:
        run_warmup_pipeline({**CONFIG, "DATA_PATH": SRC, "PLATE_MAP_PATH": "tmp/map_bad_K.csv",
                            "PLATE_MAP_SHEET": None, "PLATE_MAP_HEADER_ROW": 0,
                            "RUN_TAG": "t5", "OUTPUT_DIR": "tmp/out", "VERBOSE": False})
    except ValueError as e:
        assert "ТИХА ВТРАТА ЛУНОК" in str(e), str(e)
        return "хибну карту (K замість O) перехоплено з явною помилкою, тихої втрати лунок немає"
    raise AssertionError("помилку НЕ підняло — тиха втрата лунок можлива!")

# ---------- 6. Масштабування на ~238 колонок (Nuclei/Cells/Organelles x wv1-wv5) ----------
def t6():
    rng = np.random.default_rng(42)
    d = pd.read_excel(SRC, sheet_name="Дані")
    meta = ["Row", "Column", "WELL LABEL", "Z", "T"]
    feats = [c for c in d.columns if c not in meta]
    wide = d[meta].copy()
    plan = [("Nuclei", ["wv1", "wv2", "wv3", "wv5"]), ("Cells", ["wv2", "wv3", "wv4", "wv5"]),
            ("Organelles", ["wv4"])]
    for obj, chans in plan:
        for ch in chans:
            for f in feats:
                meas = " ".join(f.split()[1:-1])
                new = f"{obj} {meas} {ch}"
                if new in wide.columns:
                    continue
                wide[new] = d[f].to_numpy(float) * rng.uniform(0.7, 1.3) + rng.normal(0, d[f].std() * 0.35, len(d))
                if len(wide.columns) - 5 >= 238:
                    break
            if len(wide.columns) - 5 >= 238:
                break
        if len(wide.columns) - 5 >= 238:
            break
    wide.to_csv("tmp/data_wide.csv", index=False, encoding="utf-8")
    r = run_warmup_pipeline({**CONFIG, "DATA_PATH": "tmp/data_wide.csv", "DATA_SHEET": None,
                             "PLATE_MAP_PATH": SRC, "RUN_TAG": "t6", "OUTPUT_DIR": "tmp/out",
                             "VERBOSE": False})
    nf = len(wide.columns) - 5
    bd = r["breakdown"]
    assert all(c["Статус"] == "PASS" for _, c in r["checks"].iterrows()), "верифікація впала на широкому наборі"
    return (f"{nf} синтетичних ознак -> F={len(r['kept'])}; "
            f"об'єкти {dict(bd['by_object'])}; канали {dict(bd['by_channel'])}; "
            f"верифікація {len(r['checks'])}/{len(r['checks'])} PASS")

for n, f in [("1. Класифікатор vs еталонний аркуш «Колонки»", t1),
             ("2. CSV + короткий формат лунки 'B2' + окрема карта", t2),
             ("3. Карти немає -> вбудований fallback 4T1", t3),
             ("4. Колонка кількості з підкресленнями/регістром", t4),
             ("5. Хибна карта (K замість O) -> гучна помилка", t5),
             ("6. Масштабування на ~238 колонок (3 об'єкти x wv1-wv5)", t6)]:
    case(n, f)

print("\n" + "=" * 100)
print("СТРЕС-ТЕСТИ PLUG-AND-PLAY")
print("=" * 100)
for n, s, d in results:
    print(f"[{s}] {n}\n        {d}")
print("=" * 100)
print(f"ПІДСУМОК: {sum(s=='PASS' for _,s,_ in results)}/{len(results)} PASS")
shutil.rmtree("tmp", ignore_errors=True)
