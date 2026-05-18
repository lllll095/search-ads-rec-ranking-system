from typing import List, Tuple

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def get_cross_feature_names(cross_pairs: List[Tuple[str, str]]) -> List[str]:
    """
    Generate names for crossed categorical features.

    Example
    -------
    cross_pairs = [("C1", "C2"), ("C3", "C4")]

    Output:
        ["C1__X__C2", "C3__X__C4"]
    """
    return [f"{left}__X__{right}" for left, right in cross_pairs]


class CTRFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Feature engineering transformer for CTR prediction.

    This transformer supports:

    1. Rare category filtering:
        Low-frequency categorical values are mapped to "__RARE__".

    2. Simple categorical feature crossing:
        For example, C1 and C2 are combined into C1__X__C2.

    The transformer is designed to be used inside a sklearn Pipeline.
    Therefore, rare category statistics are learned only from the training data.
    """

    def __init__(
        self,
        numeric_cols: List[str],
        categorical_cols: List[str],
        min_category_freq: int = 1,
        cross_pairs: List[Tuple[str, str]] | None = None,
        missing_token: str = "__MISSING__",
        rare_token: str = "__RARE__",
    ):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.min_category_freq = min_category_freq
        self.cross_pairs = cross_pairs or []
        self.missing_token = missing_token
        self.rare_token = rare_token

    def fit(self, X, y=None):
        """
        Learn frequent categories from training data.

        For each categorical column, we count how many times each value appears.
        Values with frequency >= min_category_freq are kept.
        Other values will be mapped to "__RARE__" during transform.
        """
        self._validate_input_columns(X)

        self.frequent_categories_ = {}

        for col in self.categorical_cols:
            series = self._clean_categorical_series(X[col])
            value_counts = series.value_counts()

            frequent_values = set(
                value_counts[value_counts >= self.min_category_freq].index
            )

            # Always keep the missing token as a separate category.
            frequent_values.add(self.missing_token)

            self.frequent_categories_[col] = frequent_values

        return self

    def transform(self, X):
        """
        Apply rare category filtering and create crossed features.
        """
        self._validate_input_columns(X)

        df = pd.DataFrame(index=X.index)

        # Keep numerical features.
        for col in self.numeric_cols:
            df[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

        # Process categorical features.
        for col in self.categorical_cols:
            series = self._clean_categorical_series(X[col])

            if self.min_category_freq > 1:
                frequent_values = self.frequent_categories_[col]
                series = series.where(
                    series.isin(frequent_values),
                    self.rare_token,
                )

            df[col] = series

        # Create crossed categorical features.
        for left_col, right_col in self.cross_pairs:
            cross_col = f"{left_col}__X__{right_col}"

            df[cross_col] = (
                df[left_col].astype(str)
                + "__X__"
                + df[right_col].astype(str)
            )

        return df

    def get_output_feature_columns(self):
        """
        Return the output numerical and categorical feature columns.
        """
        cross_cols = get_cross_feature_names(self.cross_pairs)
        output_numeric_cols = self.numeric_cols
        output_categorical_cols = self.categorical_cols + cross_cols

        return output_numeric_cols, output_categorical_cols

    def _clean_categorical_series(self, series: pd.Series) -> pd.Series:
        """
        Convert categorical values to strings and handle missing values.
        """
        cleaned = series.astype(str)
        cleaned = cleaned.fillna(self.missing_token)
        cleaned = cleaned.replace("nan", self.missing_token)
        cleaned = cleaned.replace("None", self.missing_token)

        return cleaned

    def _validate_input_columns(self, X):
        """
        Check whether required columns exist.
        """
        required_cols = self.numeric_cols + self.categorical_cols
        missing_cols = [col for col in required_cols if col not in X.columns]

        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")