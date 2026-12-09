"""Stage 1 & 3: data loading, cleaning checks and preprocessing."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import DATA_PATH, FEATURES, TARGET, TEST_SIZE, RANDOM_STATE


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Load the UCI Heart Disease CSV (303 rows, 13 features + target)."""
    return pd.read_csv(path)


def describe_data(df: pd.DataFrame) -> dict:
    """Basic data-understanding summary used in the report (Section 3)."""
    counts = df[TARGET].value_counts()
    return {
        "samples": len(df),
        "features": len(FEATURES),
        "missing_values": int(df.isna().sum().sum()),
        "disease": int(counts.get(1, 0)),
        "no_disease": int(counts.get(0, 0)),
        "disease_pct": float(round(100 * counts.get(1, 0) / len(df), 1)),
    }


def split_data(df: pd.DataFrame):
    """Stratified 80/20 train/test split so both sets keep the same class balance."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def scale_features(X_train, X_test):
    """Fit StandardScaler on training data only (used for LR and the neural net).

    Tree-based models (Decision Tree, Random Forest) keep the original scale.
    """
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    return X_train_s, X_test_s, scaler
