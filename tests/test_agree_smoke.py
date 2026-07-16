"""Focused structural tests for the AGREE package."""

import numpy as np

from AGREE import AGREEConfig
from AGREE.utils import compute_partition_weights


def test_public_configuration_has_three_fields():
    config = AGREEConfig()
    assert config.embedding_dim == 16
    assert config.walk_length == 10
    assert config.window_size == 2


def test_identical_partitions_receive_equal_weights():
    labels = np.array([0, 0, 1, 1])
    weights = compute_partition_weights([labels, labels.copy()])
    np.testing.assert_allclose(weights, np.ones(2))
