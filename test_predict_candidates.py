import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.featurization import featurize_and_scale
from src.pipeline_stubs import predict_candidates


def _setup():
    train = pd.DataFrame({
        "smiles": ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "c1ccncc1", "CCCC"],
        "HIV_active": [0, 1, 0, 0, 1, 0],
        "activity": [1.0] * 6,
    })
    test = pd.DataFrame({"smiles": ["CCN", "c1ccncc1", "CCO", "CCO", "c1ccccc1"],
                         "HIV_active": [0, 1, 0, 0, 1]})
    X_tr, y_tr, X_te, y_te, bundle = featurize_and_scale(train, test, n_bits=64)
    model = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
    return model, test, bundle, X_te


def test_ranked_sorted_unique_and_top_n():
    model, test, bundle, _ = _setup()
    out = predict_candidates(model, test, top_n=3, bundle=bundle)
    assert list(out.columns) == ["rank", "smiles", "predicted_probability"]
    assert len(out) == 3
    assert out["smiles"].is_unique
    p = out["predicted_probability"].to_numpy()
    assert (np.diff(p) <= 0).all() and ((p >= 0) & (p <= 1)).all()
    assert list(out["rank"]) == [1, 2, 3]


def test_bundle_and_precomputed_X_agree():
    model, test, bundle, X_te = _setup()
    a = predict_candidates(model, test, top_n=10, bundle=bundle)
    b = predict_candidates(model, test, top_n=10, X=X_te)
    pd.testing.assert_frame_equal(a, b)
