"""TreeSHAP explanations for detector output."""

from ..schemas import ShapFeature


def top_shap(model, X_row, k: int = 5):
    """Return top-k signed feature contributions for one encoded row."""
    import shap
    values = shap.TreeExplainer(model).shap_values(X_row)
    if isinstance(values, list):
        values = values[-1]
    row = values[0]
    names = list(X_row.columns)
    ranked = sorted(zip(names, X_row.iloc[0].tolist(), row.tolist()), key=lambda x: abs(float(x[2])), reverse=True)
    return [ShapFeature(feature=name, value=float(value), shap=float(score)) for name, value, score in ranked[:k]]
