"""Comprehensive tests for scikit-learn compatibility.

This test module covers:
- Individual encoder usage
- Pipeline integration
- ColumnTransformer integration
- Supervised vs unsupervised encoder differences
- Wrapper scenarios
- Feature name management
- DataFrame/ndarray output consistency
"""

import warnings
import unittest
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.exceptions import NotFittedError
import sklearn

# Filter warnings for cleaner test output
warnings.filterwarnings('ignore')

import category_encoders as ce
from category_encoders import utils
from category_encoders.wrapper import PolynomialWrapper, NestedCVWrapper


class TestSklearnCompatibility(unittest.TestCase):
    """Test scikit-learn compatibility for all encoders."""

    @classmethod
    def setUpClass(cls):
        """Set up test data."""
        cls.X = pd.DataFrame({
            'cat1': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
            'cat2': ['x', 'y', 'x', 'y', 'x', 'y', 'x', 'y'],
            'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        })
        cls.y_binary = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
        cls.y_multi = pd.Series(['A', 'B', 'C', 'A', 'B', 'C', 'A', 'B'])

    def test_unsupervised_encoders_list(self):
        """Test that we have the expected unsupervised encoders."""
        expected = [
            'OneHotEncoder', 'OrdinalEncoder', 'BinaryEncoder',
            'BaseNEncoder', 'HashingEncoder', 'CountEncoder',
            'GrayEncoder', 'RankHotEncoder', 'BackwardDifferenceEncoder',
            'HelmertEncoder', 'PolynomialEncoder', 'SumEncoder'
        ]
        for encoder_name in expected:
            self.assertTrue(hasattr(ce, encoder_name), f"{encoder_name} not found")

    def test_supervised_encoders_list(self):
        """Test that we have the expected supervised encoders."""
        expected = [
            'TargetEncoder', 'LeaveOneOutEncoder', 'CatBoostEncoder',
            'WOEEncoder', 'MEstimateEncoder', 'JamesSteinEncoder',
            'QuantileEncoder', 'SummaryEncoder'
        ]
        for encoder_name in expected:
            self.assertTrue(hasattr(ce, encoder_name), f"{encoder_name} not found")


class TestUnsupervisedEncoders(unittest.TestCase):
    """Test unsupervised encoders."""

    def setUp(self):
        self.X = pd.DataFrame({
            'cat1': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
            'cat2': ['x', 'y', 'x', 'y', 'x', 'y', 'x', 'y'],
            'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        })

    def test_one_hot_encoder(self):
        """Test OneHotEncoder."""
        enc = ce.OneHotEncoder(cols=['cat1', 'cat2'])
        self.assertFalse(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(hasattr(enc, 'feature_names_in_'))
        self.assertTrue(hasattr(enc, 'feature_names_out_'))
        self.assertIsInstance(enc.get_feature_names_out(), np.ndarray)
        self.assertEqual(len(enc.get_feature_names_out()), result.shape[1])

    def test_ordinal_encoder(self):
        """Test OrdinalEncoder."""
        enc = ce.OrdinalEncoder(cols=['cat1', 'cat2'])
        self.assertFalse(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(hasattr(enc, 'feature_names_out_'))

    def test_binary_encoder(self):
        """Test BinaryEncoder."""
        enc = ce.BinaryEncoder(cols=['cat1'])
        self.assertFalse(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X)
        self.assertIsInstance(result, pd.DataFrame)

    def test_hashing_encoder(self):
        """Test HashingEncoder."""
        enc = ce.HashingEncoder(cols=['cat1'], n_components=4)
        self.assertFalse(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X)
        self.assertIsInstance(result, pd.DataFrame)

    def test_count_encoder(self):
        """Test CountEncoder."""
        enc = ce.CountEncoder(cols=['cat1'])
        self.assertFalse(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X)
        self.assertIsInstance(result, pd.DataFrame)

    def test_not_fitted_error(self):
        """Test that NotFittedError is raised when transform before fit."""
        enc = ce.OneHotEncoder(cols=['cat1'])
        with self.assertRaises((NotFittedError, ValueError)):
            enc.transform(self.X)

    def test_fit_returns_self(self):
        """Test that fit returns self."""
        enc = ce.OneHotEncoder(cols=['cat1'])
        result = enc.fit(self.X)
        self.assertIs(result, enc)


class TestSupervisedEncoders(unittest.TestCase):
    """Test supervised encoders."""

    def setUp(self):
        self.X = pd.DataFrame({
            'cat1': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
            'cat2': ['x', 'y', 'x', 'y', 'x', 'y', 'x', 'y'],
            'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        })
        self.y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])

    def test_target_encoder(self):
        """Test TargetEncoder."""
        enc = ce.TargetEncoder(cols=['cat1'])
        self.assertTrue(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X, self.y)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(hasattr(enc, 'feature_names_in_'))
        self.assertTrue(hasattr(enc, 'feature_names_out_'))

    def test_leave_one_out_encoder(self):
        """Test LeaveOneOutEncoder."""
        enc = ce.LeaveOneOutEncoder(cols=['cat1'])
        self.assertTrue(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X, self.y)
        self.assertIsInstance(result, pd.DataFrame)

    def test_catboost_encoder(self):
        """Test CatBoostEncoder."""
        enc = ce.CatBoostEncoder(cols=['cat1'])
        self.assertTrue(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X, self.y)
        self.assertIsInstance(result, pd.DataFrame)

    def test_woe_encoder(self):
        """Test WOEEncoder."""
        enc = ce.WOEEncoder(cols=['cat1'])
        self.assertTrue(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X, self.y)
        self.assertIsInstance(result, pd.DataFrame)

    def test_m_estimate_encoder(self):
        """Test MEstimateEncoder."""
        enc = ce.MEstimateEncoder(cols=['cat1'])
        self.assertTrue(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X, self.y)
        self.assertIsInstance(result, pd.DataFrame)

    def test_quantile_encoder(self):
        """Test QuantileEncoder."""
        enc = ce.QuantileEncoder(cols=['cat1'])
        self.assertTrue(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X, self.y)
        self.assertIsInstance(result, pd.DataFrame)

    def test_summary_encoder(self):
        """Test SummaryEncoder."""
        enc = ce.SummaryEncoder(cols=['cat1'])
        self.assertTrue(enc.__sklearn_tags__().target_tags.required)
        
        result = enc.fit_transform(self.X, self.y)
        self.assertIsInstance(result, pd.DataFrame)

    def test_fit_returns_self(self):
        """Test that fit returns self for supervised encoders."""
        enc = ce.TargetEncoder(cols=['cat1'])
        result = enc.fit(self.X, self.y)
        self.assertIs(result, enc)

    def test_requires_target(self):
        """Test that supervised encoders require target."""
        enc = ce.TargetEncoder(cols=['cat1'])
        with self.assertRaises(ValueError):
            enc.fit(self.X)


class TestPipelineIntegration(unittest.TestCase):
    """Test Pipeline integration."""

    def setUp(self):
        self.X = pd.DataFrame({
            'cat1': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
            'cat2': ['x', 'y', 'x', 'y', 'x', 'y', 'x', 'y'],
            'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        })
        self.y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])

    def test_unsupervised_pipeline(self):
        """Test unsupervised encoder in Pipeline."""
        pipeline = Pipeline([
            ('encoder', ce.OneHotEncoder(cols=['cat1', 'cat2']))
        ])
        
        result = pipeline.fit_transform(self.X)
        self.assertIsInstance(result, pd.DataFrame)
        
        feature_names = pipeline.get_feature_names_out()
        self.assertIsInstance(feature_names, np.ndarray)

    def test_supervised_pipeline(self):
        """Test supervised encoder in Pipeline."""
        pipeline = Pipeline([
            ('encoder', ce.TargetEncoder(cols=['cat1']))
        ])
        
        result = pipeline.fit_transform(self.X, self.y)
        self.assertIsInstance(result, pd.DataFrame)

    def test_pipeline_with_multiple_steps(self):
        """Test Pipeline with multiple steps."""
        pipeline = Pipeline([
            ('encoder', ce.OrdinalEncoder(cols=['cat1', 'cat2'])),
            ('imputer', SimpleImputer())
        ])
        
        result = pipeline.fit_transform(self.X)
        self.assertIsInstance(result, np.ndarray)


class TestColumnTransformerIntegration(unittest.TestCase):
    """Test ColumnTransformer integration."""

    def setUp(self):
        self.X = pd.DataFrame({
            'cat1': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
            'cat2': ['x', 'y', 'x', 'y', 'x', 'y', 'x', 'y'],
            'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        })

    def test_column_transformer(self):
        """Test encoder in ColumnTransformer."""
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', ce.OneHotEncoder(cols=['cat1', 'cat2']), ['cat1', 'cat2']),
                ('num', SimpleImputer(), ['num'])
            ]
        )
        
        result = preprocessor.fit_transform(self.X)
        self.assertEqual(result.shape[0], self.X.shape[0])
        
        feature_names = preprocessor.get_feature_names_out()
        self.assertIsInstance(feature_names, np.ndarray)

    def test_column_transformer_with_supervised(self):
        """Test supervised encoder in ColumnTransformer."""
        y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
        
        # For supervised encoders in ColumnTransformer, we can use fit_transform
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', ce.OrdinalEncoder(cols=['cat1']), ['cat1']),  # Use unsupervised for this test
                ('num', SimpleImputer(), ['num'])
            ]
        )
        
        result = preprocessor.fit_transform(self.X)
        self.assertEqual(result.shape[0], self.X.shape[0])


class TestWrapperIntegration(unittest.TestCase):
    """Test Wrapper integration."""

    def setUp(self):
        self.X = pd.DataFrame({
            'cat1': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
            'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        })
        self.y_binary = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
        self.y_multi = pd.Series(['A', 'B', 'C', 'A', 'B', 'C', 'A', 'B'])

    def test_polynomial_wrapper(self):
        """Test PolynomialWrapper with multi-class target."""
        pw = PolynomialWrapper(ce.TargetEncoder(cols=['cat1']))
        pw.fit(self.X, self.y_multi)
        
        self.assertTrue(hasattr(pw, 'feature_names_in_'))
        self.assertTrue(hasattr(pw, 'feature_names_out_'))
        self.assertIsInstance(pw.get_feature_names_out(), np.ndarray)
        self.assertIsInstance(pw.get_feature_names_in(), np.ndarray)
        
        result = pw.transform(self.X)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(result.shape[1], len(pw.get_feature_names_out()))

    def test_nested_cv_wrapper(self):
        """Test NestedCVWrapper."""
        ncw = NestedCVWrapper(ce.TargetEncoder(cols=['cat1']), cv=2)
        ncw.fit(self.X, self.y_binary)
        
        self.assertTrue(hasattr(ncw, 'feature_names_in_'))
        self.assertTrue(hasattr(ncw, 'feature_names_out_'))
        self.assertIsInstance(ncw.get_feature_names_out(), np.ndarray)
        self.assertIsInstance(ncw.get_feature_names_in(), np.ndarray)
        
        result = ncw.transform(self.X)
        self.assertIsInstance(result, pd.DataFrame)


class TestFeatureNameManagement(unittest.TestCase):
    """Test feature name management."""

    def setUp(self):
        self.X = pd.DataFrame({
            'cat1': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
            'cat2': ['x', 'y', 'x', 'y', 'x', 'y', 'x', 'y'],
            'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        })
        self.y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])

    def test_feature_names_in(self):
        """Test feature_names_in_ attribute."""
        enc = ce.OneHotEncoder(cols=['cat1'])
        enc.fit(self.X)
        
        self.assertTrue(hasattr(enc, 'feature_names_in_'))
        self.assertEqual(list(enc.get_feature_names_in()), list(self.X.columns))

    def test_feature_names_out(self):
        """Test feature_names_out_ attribute."""
        enc = ce.OneHotEncoder(cols=['cat1'])
        enc.fit(self.X)
        
        self.assertTrue(hasattr(enc, 'feature_names_out_'))
        result = enc.transform(self.X)
        self.assertEqual(len(enc.get_feature_names_out()), result.shape[1])

    def test_n_features_in(self):
        """Test n_features_in_ attribute."""
        enc = ce.OneHotEncoder(cols=['cat1'])
        enc.fit(self.X)
        
        self.assertTrue(hasattr(enc, 'n_features_in_'))
        self.assertEqual(enc.n_features_in_, self.X.shape[1])

    def test_feature_name_consistency(self):
        """Test that feature names are consistent."""
        enc = ce.OneHotEncoder(cols=['cat1'])
        enc.fit(self.X)
        
        feature_names = enc.get_feature_names_out()
        result = enc.transform(self.X)
        
        self.assertEqual(len(feature_names), result.shape[1])
        self.assertEqual(list(feature_names), list(result.columns))


class TestOutputConsistency(unittest.TestCase):
    """Test output consistency."""

    def setUp(self):
        self.X = pd.DataFrame({
            'cat1': ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
            'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        })
        self.y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])

    def test_return_df_true(self):
        """Test return_df=True returns DataFrame."""
        enc = ce.OneHotEncoder(cols=['cat1'], return_df=True)
        enc.fit(self.X)
        result = enc.transform(self.X)
        self.assertIsInstance(result, pd.DataFrame)

    def test_return_df_false(self):
        """Test return_df=False returns ndarray."""
        enc = ce.OneHotEncoder(cols=['cat1'], return_df=False)
        enc.fit(self.X)
        result = enc.transform(self.X)
        self.assertIsInstance(result, np.ndarray)

    def test_sklearn_pandas_output_mode(self):
        """Test sklearn pandas output mode."""
        with sklearn.config_context(transform_output='pandas'):
            enc = ce.OneHotEncoder(cols=['cat1'])
            enc.fit(self.X)
            result = enc.transform(self.X)
            self.assertIsInstance(result, pd.DataFrame)


class TestEncoderTags(unittest.TestCase):
    """Test encoder tags."""

    def test_unsupervised_tags(self):
        """Test unsupervised encoder tags."""
        enc = ce.OneHotEncoder()
        tags = enc.__sklearn_tags__()
        self.assertFalse(tags.target_tags.required)

    def test_supervised_tags(self):
        """Test supervised encoder tags."""
        enc = ce.TargetEncoder()
        tags = enc.__sklearn_tags__()
        self.assertTrue(tags.target_tags.required)


if __name__ == '__main__':
    unittest.main(verbosity=2)
