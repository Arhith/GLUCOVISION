from dataclasses import dataclass
from typing import Dict, Any, Tuple, List
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

@dataclass
class ModelSpec:
    name: str
    params: Dict[str, Any]

def build_preprocessor(num_cols: List[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]), num_cols)
        ]
    )

def build_model(spec: ModelSpec, num_cols: List[str]) -> Pipeline:
    pre = build_preprocessor(num_cols)
    if spec.name == "logreg":
        model = LogisticRegression(
            C=spec.params.get("C", 1.0),
            max_iter=spec.params.get("max_iter", 1000),
            class_weight=spec.params.get("class_weight", None),
        )
    elif spec.name == "rf":
        model = RandomForestClassifier(
            n_estimators=spec.params.get("n_estimators", 200),
            max_depth=spec.params.get("max_depth", None),
            min_samples_leaf=spec.params.get("min_samples_leaf", 1),
            n_jobs=1,
            class_weight=None
        )
    else:
        raise ValueError(f"Unknown model: {spec.name}")
    return Pipeline([("pre", pre), ("clf", model)])
