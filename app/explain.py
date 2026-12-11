"""Per-prediction explanations for the Random Forest.

For each tree we follow the patient's path from the root to a leaf. Every split moves the
tree's disease probability up or down; that change is credited to the feature used at the
split. Averaging over all trees gives one contribution per feature, and

    base_value + sum(contributions) == predicted disease probability

holds exactly. This is the "path" (Saabas) method used by the treeinterpreter package.
It is fast and needs no extra dependency, but it is not SHAP: contributions can depend on
the order of splits, and they explain the model, not the patient's biology.
"""
import numpy as np


def _disease_values(tree, disease_col: int) -> np.ndarray:
    """Disease probability stored at every node of one fitted decision tree."""
    value = tree.tree_.value[:, 0, :]
    return value[:, disease_col] / value.sum(axis=1)


def explain(forest, row, features: list[str], disease_col: int) -> dict:
    """Return the base value and per-feature contributions for a single-row DataFrame."""
    x = row.to_numpy(dtype=np.float32)
    contributions = np.zeros(len(features))
    base = 0.0
    for est in forest.estimators_:
        values = _disease_values(est, disease_col)
        node_ids = est.decision_path(x).indices  # nodes on the path, root first
        base += values[node_ids[0]]
        split_features = est.tree_.feature[node_ids[:-1]]
        np.add.at(contributions, split_features, np.diff(values[node_ids]))
    n = len(forest.estimators_)
    return {"base_value": base / n, "contributions": dict(zip(features, contributions / n))}
