"""Train the Random Forest and build index.html.  Run: python train.py"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

FEATURES = ["qt_interval", "lf_hf_ratio", "t_wave_inversion", "p_wave_amplitude"]
# column order used in the reported experiment
MODEL_ORDER = ["qt_interval", "t_wave_inversion", "lf_hf_ratio", "p_wave_amplitude"]

data = pd.read_csv("data/arrhythmia.csv")
X, y = data[MODEL_ORDER], data["arrhythmia"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42)
cv = cross_validate(model, X_train, y_train, scoring=["roc_auc", "accuracy"],
                    cv=StratifiedKFold(5, shuffle=True, random_state=42))
model.fit(X_train, y_train)
prob = model.predict_proba(X_test)[:, 1]
pred = (prob > 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
metrics = dict(cv_auc=cv["test_roc_auc"].mean(), accuracy=accuracy_score(y_test, pred),
               auc=roc_auc_score(y_test, prob), sensitivity=tp / (tp + fn),
               specificity=tn / (tn + fp), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
print(metrics)

def export(tree, node=0):
    """Leaf -> probability; split -> [feature, threshold, left, right]."""
    if tree.children_left[node] == -1:
        v = tree.value[node][0]
        return round(float(v[1] / v.sum()), 8)
    return [int(tree.feature[node]), float(tree.threshold[node]),
            export(tree, tree.children_left[node]), export(tree, tree.children_right[node])]

payload = dict(
    features=MODEL_ORDER,
    trees=[export(e.tree_) for e in model.estimators_],
    ranges={f: [float(data[f].min()), float(data[f].max()), float(data[f].median())] for f in FEATURES},
    test=[[*map(float, row), int(t), float(p)] for row, t, p in zip(X_test.values, y_test, prob)],
    metrics=metrics)
html = open("template.html", encoding="utf-8").read()
open("index.html", "w", encoding="utf-8").write(
    html.replace("__MODEL__", json.dumps(payload, separators=(",", ":"))))
