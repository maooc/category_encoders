"""Category encoders library.

.. module:: category_encoders
  :synopsis:
  :platform:

"""

import warnings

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

__version__ = '2.10.0'

__author__ = 'willmcginnis', 'cmougan', 'paulwestenthanner'

# Base list of available encoders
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
    'QuantileEncoder',
    'SummaryEncoder',
    'RankHotEncoder',
]

# GLMMEncoder has optional dependency on statsmodels which may not be available
# or compatible with current scipy version
try:
    from category_encoders.glmm import GLMMEncoder
    __all__.append('GLMMEncoder')
except ImportError as e:
    warnings.warn(
        f"GLMMEncoder could not be imported due to missing or incompatible dependencies. "
        "GLMMEncoder will not be available. "
        "To use GLMMEncoder, please install compatible versions of statsmodels and scipy.",
        ImportWarning,
        stacklevel=2
    )
