from sklearn.base import BaseEstimator, TransformerMixin


class CategoricalToDictTransformer(BaseEstimator, TransformerMixin):
    """
    Convert categorical feature columns into dictionaries for FeatureHasher.

    Example
    -------
    Input row:
        C1 = "user_12", C2 = "ad_35"

    Output dictionary:
        {
            "C1=user_12": 1,
            "C2=ad_35": 1
        }

    This format can be consumed by sklearn.feature_extraction.FeatureHasher.
    """

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """
        Parameters
        ----------
        X:
            A pandas DataFrame or numpy array containing categorical columns.

        Returns
        -------
        records:
            A list of dictionaries.
            Each dictionary represents one sample.
        """
        if hasattr(X, "columns"):
            records = []
            for _, row in X.iterrows():
                feature_dict = {}
                for col, value in row.items():
                    token = f"{col}={value}"
                    feature_dict[token] = 1
                records.append(feature_dict)
            return records

        # Fallback for numpy array input.
        records = []
        for row in X:
            feature_dict = {}
            for j, value in enumerate(row):
                token = f"C{j + 1}={value}"
                feature_dict[token] = 1
            records.append(feature_dict)

        return records