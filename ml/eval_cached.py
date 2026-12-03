import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

d = np.load("ml/features_cache.npz")

X = d["X"]
y = d["y"]
groups = d["groups"]

print("Windows:", len(y))
print("Features:", X.shape[1])
print("Patients:", len(np.unique(groups)))
print("Seizure windows:", int(y.sum()))

# Patient-wise cross-validation
cv = GroupKFold(n_splits=5)
oof = np.zeros(len(y))

for fold, (tr, te) in enumerate(cv.split(X, y, groups), 1):

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X[tr], y[tr])
    oof[te] = model.predict_proba(X[te])[:, 1]

    print(f"Fold {fold} completed")

print("\nROC-AUC:", round(roc_auc_score(y, oof), 4))
print("PR-AUC:", round(average_precision_score(y, oof), 4))

# Evaluate different thresholds
for threshold in [0.1, 0.2, 0.3, 0.4, 0.5]:

    pred = (oof >= threshold).astype(int)

    print(f"\n===== Threshold: {threshold} =====")
    print(confusion_matrix(y, pred))
    print(classification_report(y, pred, zero_division=0))
