"""A collection of shared utilities for all encoders, not intended for external use."""

from __future__ import annotations

import warnings
from abc import abstractmethod
from enum import Enum, auto
from typing import Hashable, Sequence

import numpy as np
import pandas as pd
import sklearn.base
from pandas.api.types import is_numeric_dtype, is_object_dtype, is_string_dtype
from pandas.core.dtypes.dtypes import CategoricalDtype
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import LabelEncoder

try:
    from sklearn.utils._set_output import _SetOutputMixin
    _HAS_SET_OUTPUT_MIXIN = True
except ImportError:
    _HAS_SET_OUTPUT_MIXIN = False

try:
    from sklearn.utils import Tags
    _HAS_TAGS_CLASS = True
except ImportError:
    _HAS_TAGS_CLASS = False

__author__ = 'willmcginnis'

X_type = np.ndarray | pd.DataFrame | list | np.generic | csr_matrix
y_type = list | pd.Series | np.ndarray | tuple | pd.DataFrame


def convert_cols_to_list(
    cols: pd.Series | np.ndarray | set | tuple | CategoricalDtype | str | int,
) -> list:
    """Convert columns to list.

    Parameters
    ----------
    cols: columns as Series, array, set, tuple, ...

    Returns
    -------
    columns as list.

    """
    if isinstance(cols, pd.Series):
        return cols.tolist()
    elif isinstance(cols, np.ndarray):
        return cols.tolist()
    elif np.isscalar(cols):
        return [cols]
    elif isinstance(cols, set):
        return list(cols)
    elif isinstance(cols, tuple):
        return list(cols)
    elif isinstance(cols, CategoricalDtype):
        return cols.astype(object).tolist()

    return cols


def get_categorical_cols(df: pd.DataFrame) -> list[str]:
    """Returns names of categorical columns in the DataFrame.

    These include columns of types: object, category, string, string[pyarrow].

    Parameters
    ----------
    df DataFrame

    Returns
    -------
    list of columns

    """
    obj_cols = []
    for col, dtype in df.dtypes.items():
        if is_object_dtype(dtype) or is_category(dtype) or is_string_dtype(dtype):
            # if not isinstance(col, str):
            #     raise ValueError(f'DataFrame column names must be strings not {col}.')
            obj_cols.append(col)

    if not obj_cols:
        msg = (
            'Warning: No categorical columns found. '
            "Calling 'transform' will only return input data."
        )
        print(msg)

    return obj_cols


def is_category(dtype: pd.core.dtypes.dtypes.ExtensionDtype) -> bool:
    """Check if dtype is pandas categorical type.

    Parameters
    ----------
    dtype pandas dtype

    Returns
    -------
    True if CategoricalDtype, False otherwise.

    """
    return isinstance(dtype, CategoricalDtype)


def convert_inputs(
    X: X_type,
    y: y_type | None,
    columns: Sequence = None,
    index: Sequence = None,
    deep: bool = False,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """
    Unite arraylike `X` and vectorlike `y` into a DataFrame and Series.

    If both are pandas types already, raises an error if their indexes do not match.
    If one is pandas, the returns will share that index.
    If neither is pandas, a default index will be used, unless `index` is passed.

    Parameters
    ----------
    X: arraylike
    y: listlike
    columns: listlike
        Specifies column names to use for `X`.
        Ignored if `X` is already a dataframe.
        If `None`, use the default pandas column names.
    index: listlike
        The index to use, if neither `X` nor `y` is a pandas type.
        (If one has an index, then this has no effect.)
        If `None`, use the default pandas index.
    deep: bool
        Whether to deep-copy `X`.
    """
    X_alt_index = y.index if isinstance(y, pd.Series) else index
    X = convert_input(X, columns=columns, deep=deep, index=X_alt_index)
    if y is not None:
        y = convert_input_vector(y, index=X.index)
        # N.B.: If either was already pandas, it keeps its index.

        if any(X.index != y.index):
            msg = (
                '`X` and `y` both have indexes, but they do not match. If you are shuffling '
                'your input data on purpose (e.g. via permutation_test_score) use '
                'np arrays instead of data frames / series'
            )
            raise ValueError(msg)
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                'The length of X is '
                + str(X.shape[0])
                + ' but length of y is '
                + str(y.shape[0])
                + '.'
            )
    return X, y


def convert_input(
    X: X_type, columns: Sequence = None, index: Sequence = None, deep: bool = False
) -> pd.DataFrame:
    """Unite data into a DataFrame.

    Objects that do not contain column names take the names from the argument.
    Optionally perform deep copy of the data.

    Parameters
    ----------
    X: data
    columns: column names to assign, ignored if data is already a data frame.
    index: index to use for the dataframe. Defaults to range(len(data)).
    deep: flag whether the data should be copied when creating the data frame.

    Returns
    -------
    A dataframe with the data and columns and index properly set.
    """
    if not isinstance(X, pd.DataFrame):
        if isinstance(X, pd.Series):
            X = pd.DataFrame(X, copy=deep)
        else:
            if columns is not None and np.size(X, 1) != len(columns):
                raise ValueError(
                    'The count of the column names does not correspond to the count of the columns'
                )
            if isinstance(X, list):
                X = pd.DataFrame(
                    X, columns=columns, copy=deep, index=index
                )  # lists are always copied, but for consistency, we still pass the argument
            elif isinstance(X, (np.generic, np.ndarray)):
                X = pd.DataFrame(X, columns=columns, copy=deep, index=index)
            elif isinstance(X, csr_matrix):
                X = pd.DataFrame(X.todense(), columns=columns, copy=deep, index=index)
            else:
                raise ValueError(f'Unexpected input type: {type(X)}')
    elif deep:
        X = X.copy(deep=True)

    return X


def convert_input_vector(y: y_type, index: Sequence) -> pd.Series:
    """Unite target data type into a Series.

    If the target is a Series or a DataFrame, we preserve its index.
    But if the target does not contain index attribute, we use the index from the argument.

    Parameters
    ----------
    y: target data to convert to series.
    index: index to be used for the series.

    Returns
    -------
    pd.Series containing the target.

    """
    if y is None:
        raise ValueError(
            'Supervised encoders need a target for the fitting. The target cannot be None'
        )
    if isinstance(y, pd.Series):
        return y
    elif isinstance(y, np.ndarray):
        if len(np.shape(y)) == 1:  # vector
            return pd.Series(y, name='target', index=index)
        elif len(np.shape(y)) == 2 and np.shape(y)[0] == 1:  # single row in a matrix
            return pd.Series(y[0, :], name='target', index=index)
        elif len(np.shape(y)) == 2 and np.shape(y)[1] == 1:  # single column in a matrix
            return pd.Series(y[:, 0], name='target', index=index)
        else:
            raise ValueError(f'Unexpected input shape: {np.shape(y)}')
    elif np.isscalar(y):
        raise ValueError('y must be a list, an np.ndarray or a pd.Series. Not a scalar')
    elif isinstance(y, list):
        if len(y) == 0:  # empty list
            return pd.Series(y, name='target', index=index, dtype=float)
        elif len(y) > 0 and not isinstance(y[0], list):  # vector
            return pd.Series(y, name='target', index=index)
        elif len(y) > 0 and isinstance(y[0], list) and len(y[0]) == 1:  # single row in a matrix

            def flatten(y):
                return [item for sublist in y for item in sublist]

            return pd.Series(flatten(y), name='target', index=index)
        elif (
            len(y) == 1 and len(y[0]) == 0 and isinstance(y[0], list)
        ):  # single empty column in a matrix
            return pd.Series(y[0], name='target', index=index, dtype=float)
        elif len(y) == 1 and isinstance(y[0], list):  # single column in a matrix
            return pd.Series(y[0], name='target', index=index, dtype=type(y[0][0]))
        else:
            raise ValueError('Unexpected input shape')
    elif isinstance(y, pd.DataFrame):
        if len(list(y)) == 0:  # empty DataFrame
            return pd.Series(name='target', index=index, dtype=float)
        if len(list(y)) == 1:  # a single column
            return y.iloc[:, 0]
        else:
            raise ValueError(f'Unexpected input shape: {y.shape}')
    else:
        return pd.Series(
            y, name='target', index=index
        )  # this covers tuples and other directly convertible types


def get_generated_cols(
    X_original: pd.DataFrame, X_transformed: pd.DataFrame, to_transform: list[Hashable]
) -> list[Hashable]:
    """
    Returns a list of the generated/transformed columns.

    Arguments:
        X_original: df
            the original (input) DataFrame.
        X_transformed: df
            the transformed (current) DataFrame.
        to_transform: [str]
            a list of columns that were transformed (as in the original DataFrame),
            commonly self.feature_names_in.

    Output:
        a list of columns that were transformed (as in the current DataFrame).
    """
    original_cols = list(X_original.columns)

    if len(to_transform) > 0:
        [original_cols.remove(c) for c in to_transform]

    current_cols = list(X_transformed.columns)
    if len(original_cols) > 0:
        [current_cols.remove(c) for c in original_cols]

    return current_cols


def flatten_reverse_dict(dict_to_flatten: dict) -> dict:
    """Flatten a dictionary into a tuple of nested keys.

    Parameters
    ----------
    dict_to_flatten

    Returns
    -------
    the flattened dictionary with tuples as keys indicating the hierarchy.

    """
    sep = '___'
    [flat_dict] = pd.json_normalize(dict_to_flatten, sep=sep).to_dict(orient='records')
    reversed_flat_dict = {v: tuple(k.split(sep)) for k, v in flat_dict.items()}
    return reversed_flat_dict


class EncodingRelation(Enum):
    """Relation of how many input features are encoded into how many output features."""

    # one input feature get encoded into one output feature
    ONE_TO_ONE = auto()
    # one input feature get encoded into as many output features as it has distinct values
    ONE_TO_N_UNIQUE = auto()
    # one input feature get encoded into m output features
    # that are not the number of distinct values
    ONE_TO_M = auto()
    # all N input features are encoded into M output features.
    # The encoding is done globally on all the input not on a per-feature basis
    N_TO_M = auto()


def get_docstring_output_shape(in_out_relation: EncodingRelation) -> str:
    """Find how many encoded features are expected.

    Parameters
    ----------
    in_out_relation

    Returns
    -------
    A string saying how many features to expect.

    """
    if in_out_relation == EncodingRelation.ONE_TO_ONE:
        return 'n_features'
    elif in_out_relation == EncodingRelation.ONE_TO_N_UNIQUE:
        return 'n_features * respective cardinality'
    elif in_out_relation == EncodingRelation.ONE_TO_M:
        return 'M features (n_features < M)'
    elif in_out_relation == EncodingRelation.N_TO_M:
        return 'M features (M can be anything)'


if _HAS_TAGS_CLASS:
    from dataclasses import dataclass, fields

    @dataclass
    class EncoderTags(Tags):
        """Custom Tags for encoders."""

        predict_depends_on_y: bool = False

        @classmethod
        def from_sk_tags(cls, tags: Tags) -> "EncoderTags":
            """Initialize EncoderTags from given sklearn Tags."""
            as_dict = {
                field.name: getattr(tags, field.name)
                for field in fields(tags)
            }
            return cls(**as_dict)
else:
    class _TargetTags:
        """Fallback target tags for sklearn < 1.6."""
        def __init__(self):
            self.required = False

    class EncoderTags:
        """Custom Tags for encoders (fallback for sklearn < 1.6)."""

        def __init__(self):
            self.predict_depends_on_y = False
            self.estimator_type = "transformer"
            self.target_tags = _TargetTags()

        @classmethod
        def from_sk_tags(cls, tags_dict: dict) -> "EncoderTags":
            """Initialize EncoderTags from given sklearn tags dict."""
            instance = cls()
            for key, value in tags_dict.items():
                if key == "requires_y":
                    instance.target_tags.required = value
                else:
                    setattr(instance, key, value)
            return instance


def _get_output_config(transformer, method_name: str = "transform") -> str:
    """Get the output configuration for a transformer.
    
    This function checks if the transformer has an output configuration set
    via set_output() or if the global sklearn config is set.
    
    Parameters
    ----------
    transformer : estimator
        The transformer to check.
    method_name : str, default="transform"
        The method name to check for output config.
        
    Returns
    -------
    str
        The output format: "default", "pandas", or "polars".
    """
    if hasattr(transformer, '_sklearn_output_config'):
        config = transformer._sklearn_output_config
        if method_name in config:
            return config[method_name]
    
    try:
        from sklearn import get_config
        return get_config().get('transform_output', 'default')
    except (ImportError, AttributeError):
        return 'default'


class BaseEncoder(BaseEstimator):
    """BaseEstimator class for all encoders.

    This follows the sklearn estimator / transformer pattern.
    
    This base class provides:
    - Standard sklearn estimator interface (fit, transform, fit_transform)
    - Feature name management (feature_names_in_, feature_names_out_, get_feature_names_out)
    - Output configuration support (set_output for pandas output)
    - sklearn Tags for estimator metadata
    """

    _dim: int | None
    cols: list[str]
    use_default_cols: bool
    use_all_cols: bool
    handle_missing: str
    handle_unknown: str
    verbose: int
    drop_invariant: bool
    invariant_cols: list[str] = []
    return_df: bool
    supervised: bool
    encoding_relation: EncodingRelation
    _sklearn_output_config: dict

    INVARIANCE_THRESHOLD = (
        10e-5  # Deprecated: previously used as a variance threshold for invariant detection.
        # Now invariant columns are detected by checking nunique() <= 1, which is
        # scale-independent and handles normalized/proportion values correctly.
    )

    def __init__(
        self,
        verbose: int = 0,
        cols: list[str] = None,
        drop_invariant: bool = False,
        return_df: bool = True,
        handle_unknown: str = 'value',
        handle_missing: str = 'value',
        **kwargs,
    ):
        """Initialize the encoder.

        Parameters
        ----------
        verbose: int
            integer indicating verbosity of output. 0 for none.
        cols: list or "all"
            a list of columns to encode, if None, all string and categorical columns
            will be encoded. If "all", all columns will be encoded regardless of dtype.
        drop_invariant: bool
            boolean for whether to drop columns with 0 variance.
        return_df: bool
            boolean for whether to return a pandas DataFrame from transform and inverse transform
            (otherwise it will be a numpy array).
        handle_missing: str
            how to handle missing values at fit time. Options are 'error', 'return_nan',
            and 'value'. Default 'value', which treat nans as a countable category at
            fit time.
        handle_unknown: str, int or dict of {column : option, ...}.
            how to handle unknown labels at transform time. Options are 'error'
            'return_nan', 'value' and int. Defaults to None which uses nan behaviour
            specified at fit time. Passing an int will fill with this int value.
        kwargs: dict.
            additional encoder specific parameters like regularisation.
        """
        self.return_df = return_df
        self.drop_invariant = drop_invariant
        self.invariant_cols = []
        self.verbose = verbose
        # if True, even a repeated call of fit() will select string columns from X
        self.use_default_cols = cols is None
        # if True, even a repeated call of fit() will select all columns from X
        self.use_all_cols = isinstance(cols, str) and cols.lower() == 'all'
        # note that cols are only the columns to be encoded, feature_names_in_ are all columns
        self.cols = cols
        self.mapping = None
        self.handle_unknown = handle_unknown
        self.handle_missing = handle_missing
        self._dim = None
        self._sklearn_output_config = {}

    def _more_tags(self) -> dict:
        """Provide sklearn tags for sklearn < 1.6 compatibility."""
        tags = {
            "requires_y": self.supervised if hasattr(self, 'supervised') else False,
        }
        return tags

    def __sklearn_tags__(self) -> EncoderTags:
        """Set scikit transformer tags.
        
        Returns
        -------
        EncoderTags
            Tags describing the encoder's capabilities.
        """
        if _HAS_TAGS_CLASS:
            sk_tags = super().__sklearn_tags__()
            tags = EncoderTags.from_sk_tags(sk_tags)
            tags.estimator_type = "transformer"
            return tags
        else:
            tags_dict = self._get_tags()
            tags_dict["requires_y"] = self.supervised if hasattr(self, 'supervised') else False
            return EncoderTags.from_sk_tags(tags_dict)
    
    def set_output(self, *, transform: str | None = None) -> "BaseEncoder":
        """Set the output container for transform.
        
        This method enables the encoder to output pandas DataFrames when
        transform is called, following sklearn's set_output API.
        
        Parameters
        ----------
        transform : {"default", "pandas"}, default=None
            Configure output of transform.
            - "default": Default output format (numpy array if return_df=False, else DataFrame)
            - "pandas": Always output pandas DataFrame
            
        Returns
        -------
        self : estimator
            Returns self for method chaining.
            
        Examples
        --------
        >>> from category_encoders import OrdinalEncoder
        >>> encoder = OrdinalEncoder().set_output(transform="pandas")
        >>> # Now transform will always return a DataFrame
        """
        if transform is None:
            return self
            
        if transform not in ("default", "pandas"):
            raise ValueError(
                f"transform must be 'default' or 'pandas', got {transform!r}"
            )
        
        self._sklearn_output_config["transform"] = transform
        return self
    
    def _resolve_output_format(self, override_return_df: bool = False) -> str:
        """Resolve the output format based on configuration.
        
        Priority order:
        1. override_return_df=True -> always DataFrame
        2. set_output(transform="pandas") -> DataFrame
        3. global sklearn config transform_output="pandas" -> DataFrame
        4. self.return_df -> DataFrame if True, else numpy array
        
        Returns
        -------
        str
            "pandas" or "numpy"
        """
        if override_return_df:
            return "pandas"
        
        output_config = _get_output_config(self, "transform")
        if output_config == "pandas":
            return "pandas"
        
        return "pandas" if self.return_df else "numpy"

    def fit(self, X: X_type, y: y_type | None = None, **kwargs):
        """Fits the encoder according to X and y.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            Training vectors, where n_samples is the number of samples
            and n_features is the number of features.
        y : array-like, shape = [n_samples]
            Target values.

        Returns
        -------
        self : encoder
            Returns self.

        """
        X, y = convert_inputs(X, y)
        self._check_fit_inputs(X, y)
        self.feature_names_in_ = X.columns.tolist()
        self.n_features_in_ = len(self.feature_names_in_)

        if self.__sklearn_tags__().target_tags.required:
            if not is_numeric_dtype(y):
                self.lab_encoder_ = LabelEncoder()
                y = pd.Series(self.lab_encoder_.fit_transform(y), index=y.index)
            else:
                self.lab_encoder_ = None

        self._dim = X.shape[1]
        self._determine_fit_columns(X)

        if not set(self.cols).issubset(X.columns):
            raise ValueError('X does not contain the columns listed in cols')

        if self.handle_missing == 'error':
            if X[self.cols].isna().any().any():
                raise ValueError('Columns to be encoded cannot contain null')

        self._fit(X, y, **kwargs)

        # for finding invariant columns transform without y (as is done on the test set)
        self.feature_names_out_ = None  # Issue#437
        X_transformed = self.transform(X, override_return_df=True)
        self.feature_names_out_ = X_transformed.columns.to_numpy()

        # drop all output columns with 0 variance.
        if self.drop_invariant:
            generated_cols = get_generated_cols(X, X_transformed, self.cols)
            self.invariant_cols = [
                x for x in generated_cols if X_transformed[x].nunique() <= 1
            ]
            self.feature_names_out_ = np.fromiter(
                (x for x in self.feature_names_out_ if x not in self.invariant_cols),
                dtype=self.feature_names_out_.dtype,
            )

        return self

    def _check_fit_inputs(self, X: X_type, y: y_type) -> None:
        if self.__sklearn_tags__().target_tags.required:
            if y is None:
                raise ValueError(
                    'Supervised encoders need a target for the fitting. The target cannot be None'
                )
            else:
                if y.isna().any():  # Target column should never have missing values
                    raise ValueError('The target column y must not contain missing values.')

    def _check_transform_inputs(self, df: pd.DataFrame) -> None:
        if self.handle_missing == 'error':
            if df[self.cols].isna().any().any():
                raise ValueError('Columns to be encoded cannot contain null')

        if self._dim is None:
            raise NotFittedError('Must train encoder before it can be used to transform data.')

        # then make sure that it is the right size
        if df.shape[1] != self._dim:
            raise ValueError(f'Unexpected input dimension {df.shape[1]}, expected {self._dim}')

    def _drop_invariants(
        self, df: pd.DataFrame, override_return_df: bool
    ) -> np.ndarray | pd.DataFrame:
        if self.drop_invariant:
            df = df.drop(columns=self.invariant_cols)

        output_format = self._resolve_output_format(override_return_df)
        if output_format == "pandas":
            return df
        else:
            return df.to_numpy()

    def _determine_fit_columns(self, X: pd.DataFrame) -> None:
        """Determine columns used by encoder.

        Note that the implementation also deals with re-fitting the same encoder object
        with different columns.

        :param X: input data frame
        :return: none, sets self.cols as a side effect
        """
        # if columns aren't passed, just use every string column
        if self.use_all_cols:
            self.cols = X.columns.tolist()
        elif self.use_default_cols:
            self.cols = get_categorical_cols(X)
        else:
            self.cols = convert_cols_to_list(self.cols)

    def get_feature_names(self) -> np.ndarray:
        """Deprecated method to get feature names. Use `get_feature_names_out` instead."""
        msg = (
            '`get_feature_names` is deprecated in all of sklearn. '
            'Use `get_feature_names_out` instead.'
        )
        warnings.warn(msg, category=FutureWarning, stacklevel=2)
        return self.get_feature_names_out()

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Get the names of all transformed / added columns.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Input feature names. This parameter is ignored but kept for sklearn
            compatibility. The output feature names are determined during fit.

        Returns
        -------
        feature_names: np.ndarray
            A numpy array with all feature names transformed or added.
            Note: potentially dropped features (because the feature is constant/invariant)
            are not included!

        Raises
        ------
        NotFittedError
            If the encoder has not been fitted yet.
        """
        out_feats = getattr(self, 'feature_names_out_', None)
        if not isinstance(out_feats, np.ndarray):
            raise NotFittedError('Estimator has to be fitted to return feature names.')
        
        if input_features is not None:
            input_features = np.asarray(input_features, dtype=object)
            if not np.array_equal(input_features, self.feature_names_in_):
                warnings.warn(
                    "input_features is not equal to feature_names_in_. "
                    "The output feature names are determined during fit and "
                    "input_features is ignored.",
                    UserWarning,
                    stacklevel=2
                )
        
        return out_feats.copy()

    def get_feature_names_in(self) -> np.ndarray:
        """Get the names of all input columns present when fitting.

        These columns are necessary for the transform step.
        """
        in_feats = getattr(self, 'feature_names_in_', None)
        if isinstance(in_feats, list):
            in_feats = np.array(in_feats)
        if not isinstance(in_feats, np.ndarray):
            raise NotFittedError('Estimator has to be fitted to return feature names.')
        else:
            return in_feats

    @abstractmethod
    def _fit(self, X: pd.DataFrame, y: pd.Series | None, **kwargs): ...


class SupervisedTransformerMixin(sklearn.base.TransformerMixin):
    """Mixin for supervised transformers (with target).
    
    This mixin provides the transform and fit_transform methods for supervised
    encoders that require a target variable during fitting.
    
    Supervised encoders use the target variable to create meaningful encodings
    that capture the relationship between categorical features and the target.
    
    Key behaviors:
    - fit() requires y to be provided
    - transform() can optionally accept y for certain encoders (e.g., LeaveOneOutEncoder)
    - fit_transform() uses y for both fitting and transforming
    """

    def _more_tags(self) -> dict:
        """Provide sklearn tags for sklearn < 1.6 compatibility."""
        return {"requires_y": True}

    def __sklearn_tags__(self) -> EncoderTags:
        """Set scikit transformer tags for supervised encoders.
        
        Returns
        -------
        EncoderTags
            Tags indicating this encoder requires a target variable.
        """
        if _HAS_TAGS_CLASS:
            sk_tags = super().__sklearn_tags__()
            tags = EncoderTags.from_sk_tags(sk_tags)
            tags.target_tags.required = True
            tags.estimator_type = "transformer"
            return tags
        else:
            tags_dict = self._get_tags()
            tags_dict["requires_y"] = True
            return EncoderTags.from_sk_tags(tags_dict)

    def transform(self, X: X_type, y: y_type | None = None, override_return_df: bool = False):
        """Perform the transformation to new categorical data.

        Some encoders behave differently on whether or not y is given.
        This is mainly due to regularisation in order to avoid overfitting.
        On training data transform should be called with y, on test data without.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The data to transform.
        y : array-like, shape = [n_samples] or None
            Target values. Some supervised encoders (like LeaveOneOutEncoder)
            can use y during transform for better regularization.
        override_return_df : bool
            Override self.return_df to force returning a DataFrame.

        Returns
        -------
        p : array or DataFrame, shape = [n_samples, n_features_out]
            Transformed values with encoding applied.

        """
        X, y = convert_inputs(X, y, deep=True)
        self._check_transform_inputs(X)
        if y is not None and hasattr(self, 'lab_encoder_') and self.lab_encoder_ is not None:
            y = pd.Series(self.lab_encoder_.transform(y), index=y.index)

        if not list(self.cols):
            output_format = self._resolve_output_format(override_return_df)
            if output_format == "pandas":
                return X
            else:
                return X.to_numpy()

        X = self._transform(X, y)

        return self._drop_invariants(X, override_return_df)

    @abstractmethod
    def _transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame: ...

    def fit_transform(self, X: X_type, y: y_type | None = None, **fit_params):
        """Fit and transform using the target information.

        This method fits the encoder and then transforms the data using
        the target information. For supervised encoders, this is the
        recommended way to transform training data.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            Training data.
        y : array-like, shape = [n_samples]
            Target values. Required for supervised encoders.
        **fit_params : dict
            Additional fit parameters.

        Returns
        -------
        X_transformed : array or DataFrame
            Transformed training data.
            
        Raises
        ------
        TypeError
            If y is not provided.
        """
        if y is None:
            raise TypeError('fit_transform() missing required argument: y')
        return self.fit(X, y, **fit_params).transform(X, y)


class UnsupervisedTransformerMixin(sklearn.base.TransformerMixin):
    """Mixin for Transformers without target information.
    
    This mixin provides the transform method for unsupervised encoders
    that do not require a target variable during fitting.
    
    Unsupervised encoders create encodings based solely on the categorical
    features themselves, without using target information. Examples include
    OneHotEncoder, OrdinalEncoder, and BinaryEncoder.
    
    Key behaviors:
    - fit() does not require y
    - transform() does not accept y
    - fit_transform() does not require y
    """

    def _more_tags(self) -> dict:
        """Provide sklearn tags for sklearn < 1.6 compatibility."""
        return {"requires_y": False}

    def __sklearn_tags__(self) -> EncoderTags:
        """Set scikit transformer tags for unsupervised encoders.
        
        Returns
        -------
        EncoderTags
            Tags indicating this encoder does not require a target variable.
        """
        if _HAS_TAGS_CLASS:
            sk_tags = super().__sklearn_tags__()
            tags = EncoderTags.from_sk_tags(sk_tags)
            tags.target_tags.required = False
            tags.estimator_type = "transformer"
            return tags
        else:
            tags_dict = self._get_tags()
            tags_dict["requires_y"] = False
            return EncoderTags.from_sk_tags(tags_dict)

    def transform(self, X: X_type, override_return_df: bool = False):
        """Perform the transformation to new categorical data.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The data to transform.
        override_return_df : bool
            Override self.return_df to force returning a DataFrame.

        Returns
        -------
        p : array or DataFrame, shape = [n_samples, n_features_out]
            Transformed values with encoding applied.
        """
        X = convert_input(X, deep=True)
        self._check_transform_inputs(X)

        if not list(self.cols):
            output_format = self._resolve_output_format(override_return_df)
            if output_format == "pandas":
                return X
            else:
                return X.to_numpy()

        X = self._transform(X)
        return self._drop_invariants(X, override_return_df)

    @abstractmethod
    def _transform(self, X: pd.DataFrame) -> pd.DataFrame: ...
    
    def fit_transform(self, X: X_type, y: y_type | None = None, **fit_params):
        """Fit and transform the data.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            Training data.
        y : array-like, shape = [n_samples], optional
            Target values. Ignored for unsupervised encoders.
        **fit_params : dict
            Additional fit parameters.

        Returns
        -------
        X_transformed : array or DataFrame
            Transformed data.
        """
        return self.fit(X, y, **fit_params).transform(X)
