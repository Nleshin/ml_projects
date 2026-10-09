from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


class Preprocessor:
    """Preprocessing methods for pandas DataFrames."""

    def __init__(self, df: "pd.DataFrame"):
        self.df = df

    def standard_scaler(
        self,
        column_names: Sequence[str],
    ) -> "pd.DataFrame":
        """Apply StandardScaler to selected columns in place."""
        self._validate_columns(column_names)

        try:
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise ImportError(
                "Preprocessor.standard_scaler requires scikit-learn. "
                "Install it with: pip install scikit-learn"
            ) from exc

        self.df[column_names] = self.df[column_names].astype(float)

        scaler = StandardScaler()
        self.df[column_names] = scaler.fit_transform(self.df[column_names])

        return self.df

    def onehot_encoder(
        self,
        column_names: Sequence[str],
    ) -> "pd.DataFrame":
        """Apply OneHotEncoder to selected columns in place."""
        self._validate_columns(column_names)

        try:
            import pandas as pd
            from sklearn.preprocessing import OneHotEncoder
        except ImportError as exc:
            raise ImportError(
                "Preprocessor.onehot_encoder requires pandas and scikit-learn. "
                "Install them with: pip install pandas scikit-learn"
            ) from exc

        try:
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        except TypeError:
            encoder = OneHotEncoder(sparse=False, handle_unknown="ignore")

        encoded_values = encoder.fit_transform(self.df.loc[:, column_names])
        encoded_columns = encoder.get_feature_names_out(column_names)
        encoded_dataset = pd.DataFrame(
            encoded_values,
            columns=encoded_columns,
            index=self.df.index,
        )

        self.df.drop(columns=column_names, inplace=True)
        for column in encoded_dataset.columns:
            self.df.loc[:, column] = encoded_dataset[column]

        return self.df

    def ordinal_encoder(
        self,
        column_names: Sequence[str],
        categories: Sequence[Sequence[object]] | str = "auto",
        handle_unknown: str = "use_encoded_value",
        unknown_value: int | None = -1,
    ) -> "pd.DataFrame":
        """Apply OrdinalEncoder to selected columns in place."""
        self._validate_columns(column_names)

        try:
            from sklearn.preprocessing import OrdinalEncoder
        except ImportError as exc:
            raise ImportError(
                "Preprocessor.ordinal_encoder requires scikit-learn. "
                "Install it with: pip install scikit-learn"
            ) from exc

        encoder = OrdinalEncoder(
            categories=categories,
            handle_unknown=handle_unknown,
            unknown_value=unknown_value,
        )
        self.df[column_names] = encoder.fit_transform(self.df[column_names])

        return self.df

    def simple_imputer(
        self,
        column_names: Sequence[str],
        strategy: str = "mean",
        fill_value: object | None = None,
    ) -> "pd.DataFrame":
        """Apply SimpleImputer to selected columns in place."""
        self._validate_columns(column_names)

        try:
            from sklearn.impute import SimpleImputer
        except ImportError as exc:
            raise ImportError(
                "Preprocessor.simple_imputer requires scikit-learn. "
                "Install it with: pip install scikit-learn"
            ) from exc

        imputer = SimpleImputer(strategy=strategy, fill_value=fill_value)
        self.df.loc[:, column_names] = imputer.fit_transform(
            self.df.loc[:, column_names]
        )

        return self.df

    def binary_encoder(
        self,
        column_name: str,
        mapping: dict[object, int],
    ) -> "pd.DataFrame":
        """Apply binary mapping to one column in place."""
        self._validate_columns([column_name])

        if len(set(mapping.values())) != 2:
            raise ValueError("mapping must contain exactly two different encoded values")

        values = self.df[column_name].dropna().unique()
        unexpected_values = [value for value in values if value not in mapping]
        if unexpected_values:
            values_text = ", ".join(str(value) for value in unexpected_values)
            raise ValueError(f"Unexpected values in {column_name}: {values_text}")

        self.df.loc[:, column_name] = self.df[column_name].map(mapping)

        return self.df

    def _validate_columns(
        self,
        column_names: Sequence[str],
    ) -> None:
        if not column_names:
            raise ValueError("column_names must contain at least one column name")

        missing_columns = [column for column in column_names if column not in self.df.columns]
        if missing_columns:
            columns = ", ".join(missing_columns)
            raise ValueError(f"Columns not found in dataset: {columns}")
