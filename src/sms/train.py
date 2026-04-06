import json
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

def load_jsonl(path: Path):
    items = []
    if not path.exists():
        return items
    with path.open('r', encoding='utf-8', errors='ignore') as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                # Skip malformed records to keep training robust on noisy corpora.
                if line_no <= 3:
                    print(f"Warning: skip malformed jsonl line {line_no} in {path}")
                continue
    return items

def train_model(train_path: Path, val_path: Path, model_out: Path):
    train_data = load_jsonl(train_path)
    val_data = load_jsonl(val_path)
    
    if not train_data:
        print("No training data found.")
        return

    X_train = [x['text'] for x in train_data]
    y_train = [x['label'] for x in train_data]
    X_val = [x['text'] for x in val_data]
    y_val = [x['label'] for x in val_data]

    pipeline = Pipeline([
        (
            'tfidf',
            TfidfVectorizer(
                analyzer='char',
                ngram_range=(1, 3),
                max_features=30000,
                lowercase=True,
            ),
        ),
        ('clf', LogisticRegression(class_weight='balanced', solver='liblinear', max_iter=1000))
    ])

    print("Training SMS model...")
    pipeline.fit(X_train, y_train)
    
    print("Validation Results:")
    preds = pipeline.predict(X_val)
    print(classification_report(y_val, preds, labels=[0, 1], target_names=['Ham', 'Spam'], zero_division=0))

    model_out.parent.mkdir(parents=True, exist_ok=True)
    with model_out.open('wb') as f:
        pickle.dump(pipeline, f)
    print(f"Model saved to {model_out}")
