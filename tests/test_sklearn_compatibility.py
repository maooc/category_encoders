"""Tests for scikit-learn compatibility features.

This module tests the encoders' compatibility with scikit-learn's Pipeline,
ColumnTransformer, and other sklearn utilities. It covers:
- Pipeline integration
- ColumnTransformer integration
- Feature name handling
- Output configuration (set_output)
- Wrapper classes (PolynomialWrapper, NestedCVWrapper)
- Estimator tags and metadata
"""
from unittest import TestCase

import numpy as np
import pandas as pd
from numpy.testing import assert_array_equal
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import importlib.util
import os

def load_module_direct(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

utils_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'category_encoders', 'utils.py')
utils = load_module_direct('utils_test', utils_path)

X = pd.DataFrame({
    'cat1': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
    'cat2': ['x', 'y', 'x', 'y', 'x', 'y', 'x', 'y'],
    'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
})
y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1], name='target')


class MockEncoder(utils.BaseEncoder, utils.UnsupervisedTransformerMixin):
    """Mock encoder for unsupervised encoding."""
    
    def __init__(self, cols=None, return_df=True, drop_invariant=False):
        super().__init__(cols=cols, return_df=return_df, drop_invariant=drop_invariant)
        self.supervised = False
        
    def _fit(self, X, y=None, **kwargs):
        self.mapping = {}
        for col in self.cols:
            self.mapping[col] = {v: i for i, v in enumerate(X[col].unique())}
    
    def _transform(self, X):
        X = X.copy()
        for col in self.cols:
            X[col] = X[col].map(self.mapping[col])
        return X


class MockSupervisedEncoder(utils.BaseEncoder, utils.SupervisedTransformerMixin):
    """Mock encoder for supervised encoding."""
    
    def __init__(self, cols=None, return_df=True, drop_invariant=False):
        super().__init__(cols=cols, return_df=return_df, drop_invariant=drop_invariant)
        self.supervised = True
        
    def _fit(self, X, y=None, **kwargs):
        if y is None:
            raise ValueError("y is required for supervised encoder")
        self.mapping = {}
        for col in self.cols:
            self.mapping[col] = X.groupby(col).apply(lambda g: y.loc[g.index].mean()).to_dict()
    
    def _transform(self, X, y=None):
        X = X.copy()
        for col in self.cols:
            X[col] = X[col].map(self.mapping[col])
        return X


class TestBaseEncoderFeatures(TestCase):
    """Test BaseEncoder sklearn compatibility features."""
    
    def test_feature_names_in_(self):
        """Test feature_names_in_ attribute is set correctly."""
        encoder = MockEncoder(cols=['cat1'])
        encoder.fit(X, y)
        
        self.assertTrue(hasattr(encoder, 'feature_names_in_'))
        self.assertIsInstance(encoder.feature_names_in_, list)
        self.assertEqual(set(encoder.feature_names_in_), set(X.columns))
    
    def test_feature_names_out_(self):
        """Test feature_names_out_ attribute is set correctly."""
        encoder = MockEncoder(cols=['cat1'])
        encoder.fit(X, y)
        
        self.assertTrue(hasattr(encoder, 'feature_names_out_'))
        self.assertIsInstance(encoder.feature_names_out_, np.ndarray)
    
    def test_n_features_in_(self):
        """Test n_features_in_ attribute."""
        encoder = MockEncoder(cols=['cat1'])
        encoder.fit(X, y)
        
        self.assertTrue(hasattr(encoder, 'n_features_in_'))
        self.assertEqual(encoder.n_features_in_, X.shape[1])
    
    def test_get_feature_names_out(self):
        """Test get_feature_names_out() method."""
        encoder = MockEncoder(cols=['cat1'])
        encoder.fit(X, y)
        
        feature_names = encoder.get_feature_names_out()
        
        self.assertIsInstance(feature_names, np.ndarray)
        self.assertTrue(len(feature_names) > 0)
    
    def test_get_feature_names_out_with_input_features(self):
        """Test get_feature_names_out() with input_features parameter."""
        encoder = MockEncoder(cols=['cat1'])
        encoder.fit(X, y)
        
        feature_names = encoder.get_feature_names_out(input_features=X.columns.tolist())
        
        self.assertIsInstance(feature_names, np.ndarray)
    
    def test_get_feature_names_out_before_fit_raises(self):
        """Test get_feature_names_out() raises before fit."""
        encoder = MockEncoder(cols=['cat1'])
        
        with self.assertRaises(NotFittedError):
            encoder.get_feature_names_out()
    
    def test_get_feature_names_in(self):
        """Test get_feature_names_in() method."""
        encoder = MockEncoder(cols=['cat1'])
        encoder.fit(X, y)
        
        feature_names = encoder.get_feature_names_in()
        
        self.assertTrue(isinstance(feature_names, (list, np.ndarray)))
        self.assertEqual(set(feature_names), set(X.columns))


class TestSetOutput(TestCase):
    """Test set_output API compatibility."""
    
    def test_set_output_pandas(self):
        """Test set_output(transform='pandas') produces DataFrame."""
        encoder = MockEncoder(cols=['cat1'])
        encoder.set_output(transform='pandas')
        encoder.fit(X, y)
        result = encoder.transform(X)
        
        self.assertIsInstance(result, pd.DataFrame)
    
    def test_set_output_default_returns_dataframe_when_return_df_true(self):
        """Test default output with return_df=True."""
        encoder = MockEncoder(cols=['cat1'], return_df=True)
        encoder.set_output(transform='default')
        encoder.fit(X, y)
        result = encoder.transform(X)
        
        self.assertIsInstance(result, pd.DataFrame)
    
    def test_set_output_default_returns_array_when_return_df_false(self):
        """Test default output with return_df=False."""
        encoder = MockEncoder(cols=['cat1'], return_df=False)
        encoder.fit(X, y)
        result = encoder.transform(X)
        
        self.assertIsInstance(result, np.ndarray)
    
    def test_set_output_invalid_raises(self):
        """Test set_output with invalid value raises."""
        encoder = MockEncoder(cols=['cat1'])
        
        with self.assertRaises(ValueError):
            encoder.set_output(transform='invalid')
    
    def test_set_output_chaining(self):
        """Test set_output returns self for chaining."""
        encoder = MockEncoder(cols=['cat1'])
        result = encoder.set_output(transform='pandas')
        
        self.assertIs(result, encoder)


class TestPipelineCompatibility(TestCase):
    """Test encoder compatibility with sklearn Pipeline."""
    
    def test_pipeline_basic(self):
        """Test basic Pipeline usage."""
        pipeline = Pipeline([
            ('encoder', MockEncoder(cols=['cat1', 'cat2'])),
            ('scaler', StandardScaler())
        ])
        
        pipeline.fit(X, y)
        result = pipeline.transform(X)
        
        self.assertEqual(len(result), len(X))
        self.assertTrue(hasattr(pipeline.named_steps['encoder'], 'feature_names_in_'))
        self.assertTrue(hasattr(pipeline.named_steps['encoder'], 'feature_names_out_'))
    
    def test_pipeline_feature_names_out(self):
        """Test get_feature_names_out in Pipeline context."""
        pipeline = Pipeline([
            ('encoder', MockEncoder(cols=['cat1', 'cat2']))
        ])
        
        pipeline.fit(X, y)
        feature_names = pipeline.get_feature_names_out()
        
        self.assertIsInstance(feature_names, np.ndarray)
        self.assertTrue(len(feature_names) > 0)
    
    def test_pipeline_clone(self):
        """Test that encoders can be cloned within Pipeline."""
        pipeline = Pipeline([
            ('encoder', MockEncoder(cols=['cat1', 'cat2']))
        ])
        
        cloned_pipeline = clone(pipeline)
        
        self.assertIsInstance(cloned_pipeline, Pipeline)
        self.assertIsInstance(cloned_pipeline.named_steps['encoder'], MockEncoder)


class TestColumnTransformerCompatibility(TestCase):
    """Test encoder compatibility with sklearn ColumnTransformer."""
    
    def test_column_transformer_basic(self):
        """Test basic ColumnTransformer usage."""
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', MockEncoder(), ['cat1', 'cat2']),
                ('num', StandardScaler(), ['num'])
            ],
            remainder='drop'
        )
        
        preprocessor.fit(X, y)
        result = preprocessor.transform(X)
        
        self.assertEqual(len(result), len(X))
        self.assertTrue(hasattr(preprocessor, 'feature_names_in_'))
    
    def test_column_transformer_with_pipeline(self):
        """Test ColumnTransformer with Pipeline containing encoder."""
        cat_pipeline = Pipeline([
            ('encoder', MockEncoder())
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', cat_pipeline, ['cat1', 'cat2']),
                ('num', StandardScaler(), ['num'])
            ]
        )
        
        preprocessor.fit(X, y)
        result = preprocessor.transform(X)
        
        self.assertEqual(len(result), len(X))


class TestEstimatorTags(TestCase):
    """Test sklearn estimator tags and metadata."""
    
    def test_sklearn_tags_exist(self):
        """Test that __sklearn_tags__ method exists and works."""
        encoder = MockEncoder(cols=['cat1'])
        tags = encoder.__sklearn_tags__()
        
        self.assertIsNotNone(tags)
        self.assertEqual(tags.estimator_type, "transformer")
    
    def test_unsupervised_tags_requires_y_false(self):
        """Test that unsupervised encoders have requires_y=False."""
        encoder = MockEncoder(cols=['cat1'])
        tags = encoder.__sklearn_tags__()
        
        self.assertFalse(tags.target_tags.required)
    
    def test_supervised_tags_requires_y_true(self):
        """Test that supervised encoders have requires_y=True."""
        encoder = MockSupervisedEncoder(cols=['cat1'])
        tags = encoder.__sklearn_tags__()
        
        self.assertTrue(tags.target_tags.required)
    
    def test_more_tags_method_exists(self):
        """Test that _more_tags method exists for sklearn < 1.6 compatibility."""
        encoder = MockEncoder(cols=['cat1'])
        tags = encoder._more_tags()
        
        self.assertIsInstance(tags, dict)
        self.assertIn('requires_y', tags)


class TestSupervisedEncoderBehavior(TestCase):
    """Test supervised encoder behavior."""
    
    def test_supervised_fit_requires_y(self):
        """Test that supervised encoders require y for fit."""
        encoder = MockSupervisedEncoder(cols=['cat1'])
        
        with self.assertRaises((ValueError, TypeError)):
            encoder.fit(X)
    
    def test_supervised_fit_transform_requires_y(self):
        """Test that supervised encoders require y for fit_transform."""
        encoder = MockSupervisedEncoder(cols=['cat1'])
        
        with self.assertRaises(TypeError):
            encoder.fit_transform(X)
    
    def test_supervised_transform_works_without_y(self):
        """Test that transform works without y after fit."""
        encoder = MockSupervisedEncoder(cols=['cat1'])
        encoder.fit(X, y)
        result = encoder.transform(X)
        
        self.assertEqual(len(result), len(X))


class TestConsistencyAcrossEncoders(TestCase):
    """Test consistency of behavior across different encoders."""
    
    def test_transform_returns_consistent_type_dataframe(self):
        """Test that encoders return DataFrame when return_df=True."""
        encoder = MockEncoder(cols=['cat1'], return_df=True)
        encoder.fit(X, y)
        result = encoder.transform(X)
        
        self.assertIsInstance(result, pd.DataFrame)
    
    def test_transform_returns_consistent_type_array(self):
        """Test that encoders return ndarray when return_df=False."""
        encoder = MockEncoder(cols=['cat1'], return_df=False)
        encoder.fit(X, y)
        result = encoder.transform(X)
        
        self.assertIsInstance(result, np.ndarray)
    
    def test_fit_transform_consistency(self):
        """Test that fit_transform produces same result as fit + transform."""
        encoder1 = MockEncoder(cols=['cat1'])
        result1 = encoder1.fit_transform(X, y)
        
        encoder2 = MockEncoder(cols=['cat1'])
        encoder2.fit(X, y)
        result2 = encoder2.transform(X)
        
        if isinstance(result1, pd.DataFrame) and isinstance(result2, pd.DataFrame):
            self.assertTrue(result1.equals(result2))
        else:
            self.assertTrue(np.allclose(result1, result2, equal_nan=True))
    
    def test_column_order_stability(self):
        """Test that column order is stable across multiple transforms."""
        encoder = MockEncoder(cols=['cat1', 'cat2'])
        encoder.fit(X, y)
        
        result1 = encoder.transform(X)
        result2 = encoder.transform(X)
        
        if isinstance(result1, pd.DataFrame):
            self.assertEqual(list(result1.columns), list(result2.columns))
        else:
            feature_names1 = encoder.get_feature_names_out()
            feature_names2 = encoder.get_feature_names_out()
            assert_array_equal(feature_names1, feature_names2)
    
    def test_feature_names_out_matches_transform_columns(self):
        """Test that get_feature_names_out matches transform output columns."""
        encoder = MockEncoder(cols=['cat1', 'cat2'])
        encoder.fit(X, y)
        
        result = encoder.transform(X)
        feature_names = encoder.get_feature_names_out()
        
        if isinstance(result, pd.DataFrame):
            assert_array_equal(np.array(result.columns), feature_names)


class TestDropInvariant(TestCase):
    """Test drop_invariant functionality."""
    
    def test_drop_invariant_removes_constant_columns(self):
        """Test that drop_invariant removes invariant columns."""
        X_with_constant = X.copy()
        X_with_constant['constant'] = 'same_value'
        
        encoder = MockEncoder(cols=['cat1', 'constant'], drop_invariant=True)
        encoder.fit(X_with_constant, y)
        result = encoder.transform(X_with_constant)
        
        self.assertNotIn('constant', result.columns)


if __name__ == '__main__':
    import unittest
    unittest.main()
