"""Independent support-boundary checks for the version-three IPCW auditor."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import verify_incidentlens_ipcw_v3 as audit


@pytest.mark.parametrize('upper', [3 * 86400, 86400 / 2])
def test_floored_uniform_excludes_its_upper_censor_endpoint(upper):
    # C=floor(lo+U*(upper-lo)), U<1, cannot observe a terminal at upper.
    actual = audit.unsupported_terminal_mask(
        [upper - 1, upper, upper + 1], upper, exclusive_upper=True)
    np.testing.assert_array_equal(actual, [False, True, True])


def test_administrative_maximum_is_an_inclusive_endpoint():
    upper = 30 * 86400 - 3600 - 1
    actual = audit.unsupported_terminal_mask(
        [upper - 1, upper, upper + 1], upper, exclusive_upper=False)
    np.testing.assert_array_equal(actual, [False, False, True])


def test_integer_times_above_a_noninteger_exclusive_endpoint():
    actual = audit.unsupported_terminal_mask(
        [43199, 43200, 43201], 43200.5, exclusive_upper=True)
    np.testing.assert_array_equal(actual, [False, False, True])
