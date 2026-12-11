'''
Test that the exceptions thrown in the C++ backend reach Python with the right type and message
'''

import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(1, '../CLUEstering/')
import CLUEstering as clue


@pytest.fixture
def dataset():
    '''
    Returns the dataframe containing the sissa dataset 1000 points
    '''
    return pd.read_csv("../data/sissa_1000.csv")


@pytest.mark.parametrize("kernel, parameters, message", [
    ("flat", [-1.], "Flat kernel parameter must be positive"),
    ("exp", [-1., 1.], "Exponential kernel parameters must be positive"),
    ("gaus", [-1., 1.], "Gaussian kernel parameters must be positive"),
])
def test_invalid_kernel_parameters(kernel, parameters, message):
    '''
    Test that the std::invalid_argument thrown by the kernel constructors is a ValueError
    '''
    c = clue.clusterer(21., 10., 21.)
    with pytest.raises(ValueError, match=message):
        c.choose_kernel(kernel, parameters)


def test_invalid_clustering_parameters(dataset):
    '''
    Test that the std::invalid_argument thrown by the clusterer is a ValueError
    '''
    c = clue.clusterer(-1., 10.)
    c.read_data(dataset)
    with pytest.raises(ValueError, match="Invalid clustering parameter density_radius"):
        c.run_clue(backend="cpu serial")


def test_invalid_metric_parameters(dataset):
    '''
    Test that the std::invalid_argument thrown for a metric with the wrong number of weights
    is a ValueError
    '''
    c = clue.clusterer(21., 10., 21.)
    c.read_data(dataset)
    c.choose_metric("weighted_euclidean", [1., 1., 1.])
    with pytest.raises(ValueError, match="requires exactly 2 weight"):
        c.run_clue(backend="cpu serial")


def test_unsupported_number_of_dimensions():
    '''
    Test that clustering data with more dimensions than the bindings support raises a ValueError
    '''
    rng = np.random.default_rng(0)
    c = clue.clusterer(.5, 5.)
    c.read_data(np.vstack([rng.random((5, 100)), np.ones(100)]))
    with pytest.raises(ValueError, match="only supports up to 4 dimensions"):
        c.run_clue(backend="cpu serial")
