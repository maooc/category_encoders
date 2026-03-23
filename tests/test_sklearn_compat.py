"""Tests for scikit-learn compatibility enhancements."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import category_encoders as ce


class TestSklearnCompat:
    """Test scikit-learn compatibility features."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        X = pd.DataFrame({
            'category': ['A', 'B', 'C', 'A', 'B', 'C', 'A', 'B', 'C', 'A'],
            'numeric': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'another_cat': ['X', 'Y', 'X', 'Y', 'X', 'Y', 'X', 'Y', 'X', 'Y']
        })
        y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        return X, y

    def test_set_output_pandas(self, sample_data):
        """Test set_output API returns pandas DataFrame."""
        X, y = sample_data
        encoder = ce.OneHotEncoder(cols=['category', 'another_cat'])
        encoder.set_output(transform='pandas')
        encoder.fit(X, y)
        
        result = encoder.transform(X)
        assert isinstance(result, pd.DataFrame)
        assert hasattr(encoder, 'get_feature_names_out')

    def test_set_output_default(self, sample_data):
        """Test set_output API returns numpy array when requested."""
        X, y = sample_data
        encoder = ce.OneHotEncoder(cols=['category', 'another_cat'], return_df=False)
        encoder.set_output(transform='default')
        encoder.fit(X, y)
        
        result = encoder.transform(X)
        assert isinstance(result, np.ndarray)

    def test_get_feature_names_out(self, sample_data):
        """Test get_feature_names_out returns correct feature names."""
        X, y = sample_data
        encoder = ce.OneHotEncoder(cols=['category'])
        encoder.fit(X, y)
        
        feature_names = encoder.get_feature_names_out()
        assert isinstance(feature_names, np.ndarray)
        assert len(feature_names) > 0
        
        # Test with input_features parameter
        input_feats = np.array(['category', 'numeric', 'another_cat'], dtype=object)
        feature_names2 = encoder.get_feature_names_out(input_features=input_feats)
        assert isinstance(feature_names2, np.ndarray)

    def test_pipeline_integration(self, sample_data):
        """Test encoder works correctly in sklearn Pipeline."""
        X, y = sample_data
        
        pipeline = Pipeline([
            ('encoder', ce.OneHotEncoder(cols=['category', 'another_cat'])),
            ('scaler', StandardScaler())
        ])
        
        result = pipeline.fit_transform(X, y)
        assert result is not None
        assert result.shape[0] == X.shape[0]

    def test_column_transformer_integration(self, sample_data):
        """Test encoder works correctly in sklearn ColumnTransformer."""
        X, y = sample_data
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', ce.OneHotEncoder(cols=['category', 'another_cat']), ['category', 'another_cat']),
                ('num', StandardScaler(), ['numeric'])
            ])
        
        result = preprocessor.fit_transform(X, y)
        assert result is not None
        assert result.shape[0] == X.shape[0]

    def test_supervised_encoder_in_pipeline(self, sample_data):
        """Test supervised encoders work correctly in Pipeline."""
        X, y = sample_data
        
        pipeline = Pipeline([
            ('encoder', ce.TargetEncoder(cols=['category', 'another_cat'])),
            ('classifier', LogisticRegression(max_iter=1000))
        ])
        
        pipeline.fit(X, y)
        predictions = pipeline.predict(X)
        assert len(predictions) == len(y)

    def test_feature_names_consistency(self, sample_data):
        """Test feature names consistency between fit and transform."""
        X, y = sample_data
        
        encoder = ce.OneHotEncoder(cols=['category'])
        encoder.fit(X, y)
        
        transformed = encoder.transform(X)
        if isinstance(transformed, pd.DataFrame):
            assert list(transformed.columns) == list(encoder.get_feature_names_out())

    def test_ndarray_input_output(self, sample_data):
        """Test encoder works with numpy array input and output."""
        X, y = sample_data
        X_np = X.to_numpy()
        
        encoder = ce.OneHotEncoder(cols=[0, 2])
        encoder.fit(X_np, y)
        
        result = encoder.transform(X_np)
        assert result is not None
        assert result.shape[0] == X_np.shape[0]

    def test_sklearn_tags(self, sample_data):
        """Test that encoders have proper sklearn tags."""
        # get_tags location varies by sklearn version
        try:
            from sklearn.utils._tags import get_tags
        except ImportError:
            try:
                from sklearn.utils import get_tags
            except ImportError:
                # sklearn < 1.2 uses __sklearn_tags__ directly
                get_tags = None
        
        X, y = sample_data
        
        # Test supervised encoder
        supervised_enc = ce.TargetEncoder(cols=['category'])
        supervised_enc.fit(X, y)
        
        if get_tags:
            tags = get_tags(supervised_enc)
            assert tags is not None
        else:
            # Directly check for __sklearn_tags__ method
            assert hasattr(supervised_enc, '__sklearn_tags__')
            tags = supervised_enc.__sklearn_tags__()
            assert tags is not None
        
        # Test unsupervised encoder
        unsupervised_enc = ce.OneHotEncoder(cols=['category'])
        unsupervised_enc.fit(X, y)
        
        if get_tags:
            tags = get_tags(unsupervised_enc)
            assert tags is not None
        else:
            # Directly check for __sklearn_tags__ method
            assert hasattr(unsupervised_enc, '__sklearn_tags__')
            tags = unsupervised_enc.__sklearn_tags__()
            assert tags is not None

    def test_wrapper_sklearn_compat(self, sample_data):
        """Test wrapper classes maintain sklearn compatibility."""
        X, y = sample_data
        
        # Test PolynomialWrapper
        base_enc = ce.TargetEncoder(cols=['category'])
        wrapper = ce.wrapper.PolynomialWrapper(base_enc)
        wrapper.fit(X, y)
        result = wrapper.transform(X)
        assert result is not None
        assert hasattr(wrapper, 'get_feature_names_out')
        assert hasattr(wrapper, 'set_output')
        
        # Test NestedCVWrapper
        base_enc2 = ce.TargetEncoder(cols=['category'])
        cv_wrapper = ce.wrapper.NestedCVWrapper(base_enc2, cv=3)
        cv_wrapper.fit(X, y)
        result2 = cv_wrapper.transform(X)
        assert result2 is not None
        assert hasattr(cv_wrapper, 'get_feature_names_out')
        assert hasattr(cv_wrapper, 'set_output')

    def test_feature_names_in_attribute(self, sample_data):
        """Test feature_names_in_ attribute is set correctly."""
        X, y = sample_data
        
        encoder = ce.OneHotEncoder(cols=['category'])
        encoder.fit(X, y)
        
        assert hasattr(encoder, 'feature_names_in_')
        assert len(encoder.feature_names_in_) == X.shape[1]

    def test_hashing_encoder_feature_names(self, sample_data):
        """Test HashingEncoder produces consistent feature names."""
        X, y = sample_data
        
        encoder = ce.HashingEncoder(cols=['category', 'another_cat'], n_components=4)
        encoder.fit(X, y)
        
        feature_names = encoder.get_feature_names_out()
        assert isinstance(feature_names, np.ndarray)
        assert len(feature_names) > 0
        
        result = encoder.transform(X)
        if isinstance(result, pd.DataFrame):
            assert list(result.columns) == list(feature_names)

    def test_ordinal_encoder_feature_names(self, sample_data):
        """Test OrdinalEncoder produces consistent feature names."""
        X, y = sample_data
        
        encoder = ce.OrdinalEncoder(cols=['category'])
        encoder.fit(X, y)
        
        feature_names = encoder.get_feature_names_out()
        assert isinstance(feature_names, np.ndarray)
        
        result = encoder.transform(X)
        if isinstance(result, pd.DataFrame):
            assert list(result.columns) == list(feature_names)
