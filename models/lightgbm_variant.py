"""
LightGBM drop-in for the gradient-boosting model + SHAP explainer.

The core pipeline uses scikit-learn's HistGradientBoostingClassifier, which is the same
histogram-based gradient-boosting algorithm as LightGBM and runs everywhere. Swap in real
LightGBM (and SHAP for explanations) where you can install them:

    pip install lightgbm shap
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def train_gbm_lightgbm(X_tr: pd.DataFrame, y_tr: np.ndarray, feature_cols, categorical):
    import lightgbm as lgb
    scale = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        scale_pos_weight=scale, random_state=0,
    )
    model.fit(X_tr[feature_cols], y_tr,
              categorical_feature=[c for c in feature_cols if c in categorical])
    return model


def shap_explain(model, X_sample: pd.DataFrame):
    """Global + local SHAP values for a tree model (production explainer)."""
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    return explainer, shap_values
