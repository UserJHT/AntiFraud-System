import sys
import argparse
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.sms.pipeline import (
    parse_uci_sms,
    parse_chifraud_csv,
    deduplicate_items,
    deduplicate_items_simhash,
    save_jsonl,
    split_data,
)
from src.sms.train import train_model

def main():
    parser = argparse.ArgumentParser(description="Build SMS dataset and train model.")
    parser.add_argument(
        "--dedup",
        choices=["exact", "simhash"],
        default="exact",
        help="Deduplication strategy for SMS corpus.",
    )
    parser.add_argument(
        "--simhash-hamming",
        type=int,
        default=3,
        help="Hamming threshold for simhash dedup (smaller = stricter).",
    )
    parser.add_argument(
        "--simhash-ngram",
        type=int,
        default=2,
        help="Character n-gram size for simhash tokenization.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    raw_dir = root / 'data' / 'raw' / 'sms'
    raw_path = raw_dir / 'SMSSpamCollection'
    clean_dir = root / 'data' / 'clean' / 'sms'
    models_dir = root / 'models' / 'sms'
    if args.dedup == "simhash":
        clean_dir = root / 'data' / 'clean' / 'sms_simhash'
        models_dir = root / 'models' / 'sms_simhash'

    print("Parsing raw data...")
    items = []

    uci_items = parse_uci_sms(raw_path)
    items.extend(uci_items)
    print(f"Loaded UCI SMS items: {len(uci_items)}")

    chifraud_files = ['ChiFraud_train.csv', 'ChiFraud_t2022.csv', 'ChiFraud_t2023.csv']
    for name in chifraud_files:
        chi_items = parse_chifraud_csv(raw_dir / name, max_chars=200, convert_to_traditional=True)
        items.extend(chi_items)
        print(f"Loaded {name}: {len(chi_items)}")

    if args.dedup == "simhash":
        exact_items = deduplicate_items(items)
        print(f"After exact dedup: {len(exact_items)}")
        items = deduplicate_items_simhash(
            exact_items,
            max_hamming=args.simhash_hamming,
            ngram=args.simhash_ngram,
        )
        print(
            f"After simhash dedup (hamming<={args.simhash_hamming}, ngram={args.simhash_ngram}): {len(items)}"
        )
    else:
        items = deduplicate_items(items)
        print(f"After exact dedup: {len(items)}")
    
    train, val, test = split_data(items)
    save_jsonl(clean_dir / 'train.jsonl', train)
    save_jsonl(clean_dir / 'val.jsonl', val)
    save_jsonl(clean_dir / 'test.jsonl', test)

    train_model(clean_dir / 'train.jsonl', clean_dir / 'val.jsonl', models_dir / 'tfidf_model.pkl')
    print(f"Finished pipeline with dedup={args.dedup}.")

if __name__ == '__main__':
    main()
