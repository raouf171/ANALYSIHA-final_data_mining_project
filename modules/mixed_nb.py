from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.preprocessing import LabelEncoder


class MixedNaiveBayesPipeline:
    """
    Self-contained Mixed Naive Bayes pipeline:
      - Numerical columns -> SimpleImputer(median) + GaussianNB (no encoding / no scaling)
      - Categorical columns -> Train-mode fill + LabelEncoder (string->ID) + CategoricalNB
      - Combined in log-space subtracting log P(Class) once to avoid double-counting the prior.
    """

    def __init__(self) -> None:
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.num_imputer: Optional[SimpleImputer] = None
        self.cat_fill_values: Dict[str, str] = {}
        self.encoders: Dict[str, LabelEncoder] = {}
        self.category_counts: List[int] = []
        self.gnb: Optional[GaussianNB] = None
        self.cnb: Optional[CategoricalNB] = None
        self.classes_: Optional[np.ndarray] = None
        self.mode_label: str = "Naïve Bayes"

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        numeric_cols: List[str],
        categorical_cols: List[str],
    ) -> "MixedNaiveBayesPipeline":
        self.numeric_cols = [c for c in numeric_cols if c in X_train.columns]
        self.categorical_cols = [c for c in categorical_cols if c in X_train.columns]

        if not self.numeric_cols and not self.categorical_cols:
            raise ValueError("No supported numerical or categorical attributes found.")

        if self.numeric_cols and self.categorical_cols:
            self.mode_label = "Mixed Naïve Bayes (GaussianNB + CategoricalNB)"
        elif self.numeric_cols:
            self.mode_label = "GaussianNB"
        else:
            self.mode_label = "CategoricalNB"

        if self.numeric_cols:
            self.num_imputer = SimpleImputer(strategy="median")
            X_tr_num = self.num_imputer.fit_transform(
                X_train[self.numeric_cols].astype(float)
            )
            self.gnb = GaussianNB()
            self.gnb.fit(X_tr_num, y_train)

        if self.categorical_cols:
            X_tr_cat = pd.DataFrame(index=X_train.index)
            self.cat_fill_values = {}
            self.encoders = {}
            self.category_counts = []

            for col in self.categorical_cols:
                s_tr = X_train[col].astype("string")
                modes = s_tr.mode(dropna=True)
                fill_val = str(modes.iloc[0]) if len(modes) > 0 else "__MISSING__"
                self.cat_fill_values[col] = fill_val

                s_tr = s_tr.fillna(fill_val)
                enc = LabelEncoder()
                X_tr_cat[col] = enc.fit_transform(s_tr)
                self.encoders[col] = enc
                # +1 extra category slot for unseen values at inference time
                self.category_counts.append(len(enc.classes_) + 1)

            X_tr_cat_arr = X_tr_cat.to_numpy(dtype=int)
            self.cnb = CategoricalNB(min_categories=np.array(self.category_counts))
            self.cnb.fit(X_tr_cat_arr, y_train)

        self.classes_ = (
            self.gnb.classes_ if self.gnb is not None else self.cnb.classes_
        )
        return self

    def _transform_numeric(self, X_df: pd.DataFrame) -> np.ndarray:
        assert self.num_imputer is not None
        return np.asarray(
            self.num_imputer.transform(X_df[self.numeric_cols].astype(float)),
            dtype=float,
        )

    def _transform_categorical(self, X_df: pd.DataFrame) -> np.ndarray:
        encoded = pd.DataFrame(index=X_df.index)
        for col in self.categorical_cols:
            s = X_df[col].astype("string").fillna(self.cat_fill_values[col])
            enc = self.encoders[col]
            mapping = {cat: idx for idx, cat in enumerate(enc.classes_)}
            encoded[col] = s.map(mapping).fillna(len(enc.classes_)).astype(int)
        return encoded.to_numpy(dtype=int)

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.gnb is not None and self.cnb is not None:
            X_num = self._transform_numeric(X_df)
            X_cat = self._transform_categorical(X_df)
            jll_num = self.gnb._joint_log_likelihood(X_num)
            jll_cat = self.cnb._joint_log_likelihood(X_cat)
            log_prior = np.log(self.gnb.class_prior_)
            combined_jll = jll_num + jll_cat - log_prior
            log_proba = combined_jll - logsumexp(combined_jll, axis=1, keepdims=True)
            return np.exp(log_proba)

        if self.gnb is not None:
            X_num = self._transform_numeric(X_df)
            return self.gnb.predict_proba(X_num)

        assert self.cnb is not None
        X_cat = self._transform_categorical(X_df)
        return self.cnb.predict_proba(X_cat)

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X_df)
        assert self.classes_ is not None
        return self.classes_[np.argmax(proba, axis=1)]
