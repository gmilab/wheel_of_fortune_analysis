"""Participant codes for the public release.

Participants are published as P01 to P20. The identifiers used in the
original recordings are not part of this repository.

To run against the original data, copy config_local_template.py to
config_local.py and fill in the identifier each code corresponds to in
your own data tree. That file stays on your own system: .gitignore
excludes it, so it never becomes part of this repository.
"""
try:
    from config_local import LOCAL_ID
except ImportError:
    LOCAL_ID = {}


def sid(code):
    """Identifier used in the data tree for a published code."""
    return LOCAL_ID.get(code, code)


ALL = ['P%02d' % i for i in range(1, 21)]

# The 19 participants with a usable ventral striatal recording.
SUBJECTS = [sid(c) for c in ALL if c != 'P10']

# P10 had no usable ventral striatal recording.
NO_VS_RECORDING = sid('P10')

# P12's target was spanned by two adjacent bipolar pairs, which are summed.
SUMMED_BIPOLAR = sid('P12')

# Pair excluded by default in the sensitivity analysis.
SENSITIVITY_DEFAULT = [sid('P01'), sid('P02')]

# Participant used in the single-subject demonstration.
EXAMPLE_SUBJECT = sid('P14')
