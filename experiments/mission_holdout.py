"""Measure action imitation on unseen simulated missions, grouped by seed."""
import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import headless_validation as hv

TRAIN = (101, 102, 103, 104, 105, 106)
TEST = (301, 302, 303, 304)
OUT = Path(hv.ROOT) / "results" / "mission_holdout.json"


def collect(seeds):
    features, labels, runs = [], [], []
    for seed in seeds:
        trial = hv.run_trial(seed, use_ml=True, random_mission=True)
        # Each trial starts with a fresh online controller. Use the same
        # retained training buffers as experiments/model_comparison.py.
        buffer = trial["brain"].ml
        features.extend(buffer._X)
        labels.extend(str(action) for action in buffer._y)
        runs.append({"seed": seed, "samples": len(buffer._y),
                     "stop": sum(str(a) == "STOP" for a in buffer._y)})
    return np.array(features), np.array(labels), runs


def score(actual, predicted):
    labels = sorted(set(actual) | set(predicted))
    stop = actual == "STOP"
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "stop_recall": float(np.mean(predicted[stop] == "STOP")) if stop.any() else None,
        "labels": labels,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
    }


def main():
    if set(TRAIN) & set(TEST):
        raise ValueError("Training and test missions must be disjoint")
    x_train, y_train, train_runs = collect(TRAIN)
    x_test, y_test, test_runs = collect(TEST)
    models = {
        "Most frequent": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
        "SVM": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced")),
    }
    result = {"train": train_runs, "test": test_runs, "models": {}}
    for name, model in models.items():
        model.fit(x_train, y_train)
        result["models"][name] = score(y_test, model.predict(x_test))
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
