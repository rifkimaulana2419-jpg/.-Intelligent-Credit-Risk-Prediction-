from src.data_loader import generate_synthetic_credit_data
from src.preprocessing import clean_raw_dataframe, split_train_test


def test_synthetic_data_and_split():
    df = generate_synthetic_credit_data(n_samples=300, random_state=42)
    cleaned, stats = clean_raw_dataframe(df)
    assert stats["final_rows"] > 0
    X_train, X_test, y_train, y_test = split_train_test(cleaned)
    assert len(X_train) > len(X_test)
    assert set(y_train.unique()).issubset({0, 1})