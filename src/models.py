"""Stage 4: the four classifiers, configured as described in the report (Section 6)."""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from config import RANDOM_STATE


def get_models():
    """Return {name: (model, needs_scaling)}."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=5, criterion="gini", random_state=RANDOM_STATE),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE),
            False,
        ),
        "Neural Network": (
            MLPClassifier(
                hidden_layer_sizes=(64, 32, 16),
                activation="relu",
                solver="adam",
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
            True,
        ),
    }


# Grid used for the Random Forest hyperparameter-tuning demonstration
RF_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}
