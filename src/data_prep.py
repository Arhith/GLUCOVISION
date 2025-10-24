from typing import List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path: str, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found in columns: {list(df.columns)}")
    X = df.drop(columns=[target])
    y = df[target]
    return X, y

def train_val_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)

def numeric_features(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
