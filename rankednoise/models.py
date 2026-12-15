import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression as SkLR
from .features import DATA_NORM


def make_model(cfg, epsilon=None, seed=None):
    m = cfg["model"]
    if epsilon is None:
        return SkLR(C=m["C"], max_iter=m["max_iter"])
    from diffprivlib.models import LogisticRegression as DpLR
    # data_norm comes from the fixed encoding bounds, never from the records.
    return DpLR(epsilon=epsilon, data_norm=DATA_NORM, C=m["C"],
                max_iter=m["max_iter"], random_state=seed)


def fit(X, y, cfg, epsilon=None, seed=None):
    """Returns (model or None, converged, error message). Failures are reported, never dropped."""
    model = make_model(cfg, epsilon, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model.fit(X, y)
        except Exception as e:  # logged as a failed fit
            return None, False, f"{type(e).__name__}: {e}"
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, converged, ""
