import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
IN_PATH = Path("data_v2_raw/pool_raw_en_tr_ar.jsonl")
OUT_DIR = Path("data_v2_clean")
TOTAL_FINAL = 600
UNSEEN_FINAL = 30
LARGE_SUBSET_SIZE = 150

DROPPED_IDS = {
    # Batch 01 (10)
    "anatomy/test/23", "anatomy/test/54", "anatomy/test/87",
    "high_school_biology/test/265", "high_school_chemistry/test/135",
    "college_mathematics/test/5", "econometrics/test/55",
    "formal_logic/test/121", "high_school_computer_science/test/2",
    "logical_fallacies/test/71",
    # Batch 02 (9)
    "prehistory/test/255", "world_religions/test/130", "econometrics/test/30",
    "elementary_mathematics/test/113", "elementary_mathematics/test/303",
    "formal_logic/test/73", "logical_fallacies/test/104",
    "logical_fallacies/test/44", "high_school_physics/test/106",
    # Batch 03 (4)
    "college_mathematics/test/8", "econometrics/test/31",
    "formal_logic/test/123", "high_school_macroeconomics/test/14",
    # Batch 04 (10)
    "anatomy/test/109", "anatomy/test/6", "astronomy/test/71",
    "high_school_biology/test/276", "high_school_geography/test/29",
    "world_religions/test/26", "econometrics/test/34",
    "high_school_computer_science/test/82", "high_school_mathematics/test/136",
    "logical_fallacies/test/109",
    # Batch 05 (13)
    "anatomy/test/32", "high_school_biology/test/278",
    "high_school_chemistry/test/140", "world_religions/test/142",
    "college_mathematics/test/86", "econometrics/test/6",
    "econometrics/test/80", "elementary_mathematics/test/6",
    "high_school_computer_science/test/41", "high_school_computer_science/test/66",
    "high_school_mathematics/test/14", "logical_fallacies/test/11",
    "high_school_physics/test/34",
    # Batch 06 (8)
    "anatomy/test/114", "anatomy/test/33", "astronomy/test/77",
    "world_religions/test/38", "college_mathematics/test/61",
    "elementary_mathematics/test/163", "formal_logic/test/84",
    "high_school_macroeconomics/test/329",
    # Batch 07 (7)
    "anatomy/test/34", "high_school_biology/test/15",
    "high_school_chemistry/test/1", "college_mathematics/test/22",
    "college_mathematics/test/91", "elementary_mathematics/test/342",
    "high_school_computer_science/test/9",
    # Batch 08 (6)
    "high_school_biology/test/228", "high_school_chemistry/test/74",
    "world_religions/test/84", "college_mathematics/test/26",
    "elementary_mathematics/test/343", "high_school_computer_science/test/46",
    # Batch 09 (7)
    "anatomy/test/44", "anatomy/test/69", "astronomy/test/140",
    "astronomy/test/8", "high_school_geography/test/61",
    "formal_logic/test/89", "high_school_macroeconomics/test/22",
    # Batch 10 (4)
    "high_school_geography/test/175", "high_school_geography/test/66",
    "college_mathematics/test/46", "formal_logic/test/28",
    # Batch 11 (7)
    "astronomy/test/56", "high_school_chemistry/test/86",
    "college_mathematics/test/74", "elementary_mathematics/test/365",
    "high_school_computer_science/test/75", "high_school_computer_science/test/95",
    "high_school_mathematics/test/181",
    # Batch 12 (5)
    "high_school_geography/test/127", "logical_fallacies/test/38",
    "logical_fallacies/test/7", "high_school_physics/test/145",
    "high_school_physics/test/99",
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_sid = defaultdict(dict)

    with open(IN_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["sample_id"] in DROPPED_IDS:
                continue
            by_sid[row["sample_id"]][row["lang"]] = row

    clean_ids = sorted(sid for sid, d in by_sid.items() if set(d.keys()) == {"en", "tr", "ar"})
    print(f"[INFO] Elenen bozuk soru: {len(DROPPED_IDS)} | Kalan temiz havuz: {len(clean_ids)} soru")

    rng = np.random.default_rng(SEED)
    unseen_by_subj = defaultdict(list)
    seen_by_type_subj = {"knowledge": defaultdict(list), "reasoning": defaultdict(list)}

    for sid in clean_ids:
        meta = by_sid[sid]["en"]
        if meta["is_unseen_subject"]:
            unseen_by_subj[meta["subject"]].append(sid)
        else:
            seen_by_type_subj[meta["cognitive_type"]][meta["subject"]].append(sid)

    # 1) Unseen test sorularını (15 + 15 = 30) seç
    unseen_selected = []
    per_unseen = UNSEEN_FINAL // len(unseen_by_subj)
    for subj in sorted(unseen_by_subj):
        cands = sorted(unseen_by_subj[subj])
        rng.shuffle(cands)
        unseen_selected.extend(cands[:per_unseen])

    # 2) Seen sorularını (285 knowledge + 285 reasoning = 570) dengeli seç
    target_per_type = (TOTAL_FINAL - len(unseen_selected)) // 2
    seen_selected = []
    for cog_type in ("knowledge", "reasoning"):
        subj_map = seen_by_type_subj[cog_type]
        subjects = sorted(subj_map.keys())
        base_quota = target_per_type // len(subjects)
        picked, leftovers = [], []
        for s in subjects:
            cands = sorted(subj_map[s])
            rng.shuffle(cands)
            picked.extend(cands[:base_quota])
            leftovers.extend(cands[base_quota:])
        need = target_per_type - len(picked)
        if need > 0:
            rng.shuffle(leftovers)
            picked.extend(leftovers[:need])
        seen_selected.extend(picked)

    # 3) Sıfır sızıntılı sample_id bazlı split (train / val / test)
    strat_labels = [by_sid[sid]["en"]["cognitive_type"] for sid in seen_selected]
    train_ids, temp_ids = train_test_split(
        seen_selected, test_size=0.30, random_state=SEED, stratify=strat_labels
    )
    temp_labels = [by_sid[sid]["en"]["cognitive_type"] for sid in temp_ids]
    val_ids, seen_test_ids = train_test_split(
        temp_ids, test_size=0.50, random_state=SEED, stratify=temp_labels
    )

    split_map = {}
    for sid in train_ids:
        split_map[sid] = "train"
    for sid in val_ids:
        split_map[sid] = "val"
    for sid in seen_test_ids + unseen_selected:
        split_map[sid] = "test"

    # 4) 150 soruluk tabakalı alt küme (in_large_subset)
    all_final_ids = sorted(split_map.keys())
    ratio = LARGE_SUBSET_SIZE / len(all_final_ids)
    large_set = set()
    for sp in ("train", "val", "test"):
        sp_ids = [sid for sid in all_final_ids if split_map[sid] == sp]
        sp_labels = [by_sid[sid]["en"]["cognitive_type"] for sid in sp_ids]
        k = int(round(len(sp_ids) * ratio))
        chosen, _ = train_test_split(sp_ids, train_size=k, random_state=SEED, stratify=sp_labels)
        large_set.update(chosen)

    # 5) Final 1.800 satırlık JSONL yaz
    out_jsonl = OUT_DIR / "dataset_step1_600_clean.jsonl"
    out_rows = 0
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for sid in all_final_ids:
            for lang in ("en", "tr", "ar"):
                r = dict(by_sid[sid][lang])
                r["split"] = split_map[sid]
                r["in_large_subset"] = sid in large_set
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                out_rows += 1

    summary = {
        "pool_initial_unique": 720,
        "manual_audit_dropped": len(DROPPED_IDS),
        "clean_pool_remaining": len(clean_ids),
        "final_unique_questions": len(all_final_ids),
        "final_total_records": out_rows,
        "split_counts_unique": dict(Counter(split_map.values())),
        "unseen_subject_test_count": len(unseen_selected),
        "large_subset_total": len(large_set),
        "cognitive_type_counts": dict(Counter(by_sid[sid]["en"]["cognitive_type"] for sid in all_final_ids)),
        "subject_counts": dict(sorted(Counter(by_sid[sid]["en"]["subject"] for sid in all_final_ids).items())),
        "dropped_ids": sorted(DROPPED_IDS),
    }

    summary_path = OUT_DIR / "dataset_summary_clean.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== FİNAL TEMİZ VERİ SETİ KİLİTLENDİ ===")
    print(f"Final JSONL : {out_jsonl} ({out_rows} satır)")
    print(f"Özet rapor  : {summary_path}")
    print("Split       :", summary["split_counts_unique"])
    print("Bilişsel    :", summary["cognitive_type_counts"])
    print("Büyük küme  :", summary["large_subset_total"])


if __name__ == "__main__":
    main()
