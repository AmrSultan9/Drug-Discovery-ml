def clean_data(df):
    """Ali: drop leakage columns, handle missing/invalid/duplicate SMILES & outliers."""
    raise NotImplementedError("clean_data is not implemented yet")


def balance_train_data(X_train, y_train):
    """Ali: handle class imbalance on training data only."""
    raise NotImplementedError("balance_train_data is not implemented yet")


def featurize_and_scale(train_df, test_df):
    """Amr: generate molecular features (descriptors/fingerprints) and fit/transform scaling."""
    raise NotImplementedError("featurize_and_scale is not implemented yet")


def predict_candidates(model, compounds_df, top_n=10):
    """Abdulrahman / Mahmoud: predict activity/probability and rank top candidate compounds."""
    raise NotImplementedError("predict_candidates is not implemented yet")
