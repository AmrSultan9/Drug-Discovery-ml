import numpy as np
import pandas as pd

from src.featurization import featurize_and_scale


def test_featurize_and_scale_no_leakage_and_finite():
    train_df = pd.DataFrame(
        {
            "smiles": ["CCO", "c1ccccc1", "CC(=O)O", "INVALID_SMILES"],
            "HIV_active": [0, 1, 0, 0],
            "activity": [999.0, 888.0, 777.0, 666.0],
        }
    )
    test_df = pd.DataFrame(
        {
            "smiles": ["CCN", "c1ccncc1"],
            "HIV_active": [1, 0],
            "activity": [111.0, 222.0],
        }
    )

    X_train, y_train, X_test, y_test, bundle = featurize_and_scale(
        train_df, test_df, n_bits=128
    )

    assert X_train.shape[0] == len(train_df)
    assert X_test.shape[0] == len(test_df)
    assert X_train.shape[1] == X_test.shape[1]
    assert np.isfinite(X_train).all()
    assert np.isfinite(X_test).all()
    assert len(bundle["feature_names"]) == X_train.shape[1]
    assert list(y_train) == [0, 1, 0, 0]
    assert list(y_test) == [1, 0]
