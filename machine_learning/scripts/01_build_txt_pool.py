import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset

SEED = 42
TARGET_LANGS = ["en", "tr", "ar"]

KNOWLEDGE_SUBJECTS = [
    "high_school_geography",
    "high_school_biology",
    "high_school_chemistry",
    "anatomy",
    "astronomy",
    "high_school_world_history",
    "world_religions",
    "prehistory",
    "high_school_macroeconomics",  # Unseen test dersi
]

REASONING_SUBJECTS = [
    "elementary_mathematics",
    "high_school_mathematics",
    "college_mathematics",
    "high_school_computer_science",
    "logical_fallacies",
    "formal_logic",
    "econometrics",
    "high_school_physics",         # Unseen test dersi
]

UNSEEN_TEST_SUBJECTS = {
    "high_school_macroeconomics",
    "high_school_physics",
}


def clean_line(text: str) -> str:
    return " ".join(str(text).strip().split())


def format_jsonl_text(row: dict) -> str:
    return (
        f"{row['question'].strip()}\n\n"
        f"A) {row['option_a'].strip()}\n"
        f"B) {row['option_b'].strip()}\n"
        f"C) {row['option_c'].strip()}\n"
        f"D) {row['option_d'].strip()}"
    )


def format_compact_line(row: dict) -> str:
    return (
        f"{clean_line(row['question'])} || "
        f"A) {clean_line(row['option_a'])} | "
        f"B) {clean_line(row['option_b'])} | "
        f"C) {clean_line(row['option_c'])} | "
        f"D) {clean_line(row['option_d'])}"
    )


def is_valid_row(row: dict) -> bool:
    for k in ("question", "option_a", "option_b", "option_c", "option_d", "answer"):
        if not row.get(k) or not str(row[k]).strip():
            return False
    return str(row["answer"]).strip().upper() in {"A", "B", "C", "D"}


def load_raw_pool() -> dict:
    """Ön filtre veya kara liste olmadan yalnızca teknik olarak eksiksiz 3 dilli havuzu yükler."""
    all_subjects = set(KNOWLEDGE_SUBJECTS + REASONING_SUBJECTS)
    by_lang = {}

    for lang in TARGET_LANGS:
        print(f"[INFO] Global-MMLU ({lang}) yükleniyor...")
        ds = load_dataset("CohereLabs/Global-MMLU", lang, split="test")
        mapping = {}
        for row in ds:
            if row["subject"] not in all_subjects or not is_valid_row(row):
                continue
            mapping[row["sample_id"]] = row
        by_lang[lang] = mapping

    common_ids = sorted(set(by_lang["en"]) & set(by_lang["tr"]) & set(by_lang["ar"]))
    pool = {}

    for sid in common_ids:
        en_row = by_lang["en"][sid]
        tr_row = by_lang["tr"][sid]
        ar_row = by_lang["ar"][sid]

        en_len = len(en_row["question"].strip())
        if not (15 <= en_len <= 1500):
            continue
        ans_set = {
            en_row["answer"].strip().upper(),
            tr_row["answer"].strip().upper(),
            ar_row["answer"].strip().upper(),
        }
        if len(ans_set) != 1:
            continue

        subj = en_row["subject"]
        pool[sid] = {
            "sample_id": sid,
            "subject": subj,
            "cognitive_type": "knowledge" if subj in KNOWLEDGE_SUBJECTS else "reasoning",
            "is_unseen_subject": subj in UNSEEN_TEST_SUBJECTS,
            "cultural_label": en_row.get("cultural_sensitivity_label", "-") or "-",
            "en_char_len": en_len,
            "gold_answer": en_row["answer"].strip().upper(),
            "rows": {"en": en_row, "tr": tr_row, "ar": ar_row},
        }

    print(f"[INFO] 3 dilde eksiksiz toplam havuz: {len(pool)} benzersiz soru")
    return pool


def stratified_random_sample(pool: dict, total: int, unseen_count: int) -> list:
    rng = np.random.default_rng(SEED)
    unseen_by_subj = defaultdict(list)
    seen_by_type_subj = {"knowledge": defaultdict(list), "reasoning": defaultdict(list)}

    for sid, item in pool.items():
        if item["is_unseen_subject"]:
            unseen_by_subj[item["subject"]].append(sid)
        else:
            seen_by_type_subj[item["cognitive_type"]][item["subject"]].append(sid)

    selected = []
    per_unseen = unseen_count // len(UNSEEN_TEST_SUBJECTS)
    for subj in sorted(UNSEEN_TEST_SUBJECTS):
        cands = sorted(unseen_by_subj[subj])
        rng.shuffle(cands)
        selected.extend(cands[:per_unseen])

    remaining = total - len(selected)
    target_per_type = remaining // 2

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
        selected.extend(picked)

    selected.sort(
        key=lambda sid: (
            pool[sid]["is_unseen_subject"],
            pool[sid]["cognitive_type"],
            pool[sid]["subject"],
            sid,
        )
    )
    return selected


def main():
    parser = argparse.ArgumentParser(description="Eşit dağılımlı 12 TXT paketi ve ham JSONL havuzu")
    parser.add_argument("--total", type=int, default=720, help="Aday havuz soru sayısı (varsayılan: 720)")
    parser.add_argument("--unseen", type=int, default=48, help="Unseen derslerden aday sayısı (varsayılan: 48)")
    parser.add_argument("--chunk-size", type=int, default=60, help="Her TXT dosyasındaki soru sayısı (varsayılan: 60)")
    parser.add_argument("--out-dir", type=str, default="data_v2_raw", help="Çıktı klasörü")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    txt_dir = out_dir / "txt_batches"
    txt_dir.mkdir(parents=True, exist_ok=True)

    for old_file in txt_dir.glob("batch_*.txt"):
        old_file.unlink()

    pool = load_raw_pool()
    selected_ids = stratified_random_sample(pool, args.total, args.unseen)

    jsonl_path = out_dir / "pool_raw_en_tr_ar.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for sid in sorted(selected_ids):
            item = pool[sid]
            for lang in TARGET_LANGS:
                f.write(json.dumps({
                    "sample_id": sid,
                    "lang": lang,
                    "subject": item["subject"],
                    "cognitive_type": item["cognitive_type"],
                    "is_unseen_subject": item["is_unseen_subject"],
                    "cultural_label": item["cultural_label"],
                    "en_char_len": item["en_char_len"],
                    "gold_answer": item["gold_answer"],
                    "question_text": format_jsonl_text(item["rows"][lang]),
                }, ensure_ascii=False) + "\n")

    num_batches = (len(selected_ids) + args.chunk_size - 1) // args.chunk_size
    print(f"\n=== PAKET DAĞILIM KONTROLÜ ({num_batches} dosya) ===")
    for b in range(num_batches):
        batch = selected_ids[b::num_batches]
        bpath = txt_dir / f"batch_{b + 1:02d}.txt"
        with open(bpath, "w", encoding="utf-8") as f:
            for idx, sid in enumerate(batch, start=1):
                item = pool[sid]
                f.write(f"[{idx}] {sid} | ANS:{item['gold_answer']}\n")
                f.write(f"EN: {format_compact_line(item['rows']['en'])}\n")
                f.write(f"TR: {format_compact_line(item['rows']['tr'])}\n")
                f.write(f"AR: {format_compact_line(item['rows']['ar'])}\n\n")

        cog_c = Counter(pool[sid]["cognitive_type"] for sid in batch)
        unseen_c = sum(1 for sid in batch if pool[sid]["is_unseen_subject"])
        subj_n = len({pool[sid]["subject"] for sid in batch})
        print(
            f"  batch_{b + 1:02d}.txt -> {len(batch)} soru | "
            f"knowledge={cog_c['knowledge']}, reasoning={cog_c['reasoning']}, "
            f"unseen={unseen_c}, ders_sayısı={subj_n}"
        )

    print("\n=== HAVUZ VE TXT PAKETLERİ HAZIR ===")
    print(f"Ham JSONL    : {jsonl_path} ({len(selected_ids) * 3} satır)")
    print(f"TXT paketleri: {txt_dir}/batch_01.txt .. batch_{num_batches:02d}.txt")


if __name__ == "__main__":
    main()
