"""Category encoders library.

.. module:: category_encoders
  :synopsis:
  :platform:

"""

import warnings

# Core encoders (no optional dependencies)
from category_encoders.backward_difference import BackwardDifferenceEncoder
from category_encoders.basen import BaseNEncoder
from category_encoders.binary import BinaryEncoder
from category_encoders.cat_boost import CatBoostEncoder
from category_encoders.count import CountEncoder
from category_encoders.gray import GrayEncoder
from category_encoders.hashing import HashingEncoder
from category_encoders.helmert import HelmertEncoder
from category_encoders.james_stein import JamesSteinEncoder
from category_encoders.leave_one_out import LeaveOneOutEncoder
from category_encoders.m_estimate import MEstimateEncoder
from category_encoders.one_hot import OneHotEncoder
from category_encoders.ordinal import OrdinalEncoder
from category_encoders.polynomial import PolynomialEncoder
from category_encoders.quantile_encoder import QuantileEncoder, SummaryEncoder
from category_encoders.rankhot import RankHotEncoder
from category_encoders.sum_coding import SumEncoder
from category_encoders.target_encoder import TargetEncoder
from category_encoders.woe import WOEEncoder

__version__ = '2.8.1'

__author__ = 'willmcginnis', 'cmougan', 'paulwestenthanner'

__all__ = [
    'BackwardDifferenceEncoder',
    'BinaryEncoder',
    'GrayEncoder',
    'CountEncoder',
    'HashingEncoder',
    'HelmertEncoder',
    'OneHotEncoder',
    'OrdinalEncoder',
    'SumEncoder',
    'PolynomialEncoder',
    'BaseNEncoder',
    'LeaveOneOutEncoder',
    'TargetEncoder',
    'WOEEncoder',
    'MEstimateEncoder',
    'JamesSteinEncoder',
    'CatBoostEncoder',
    'GLMMEncoder',
    'QuantileEncoder',
    'SummaryEncoder',
    'RankHotEncoder',
]

# Lazy import for encoders with optional dependencies
_lazy_imports = {
    'GLMMEncoder': ('category_encoders.glmm', 'GLMMEncoder'),
}


def __getattr__(name):
    """Lazy import of encoders with optional dependencies."""
    if name in _lazy_imports:
        module_name, class_name = _lazy_imports[name]
        import importlib
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
