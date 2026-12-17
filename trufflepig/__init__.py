"""trufflepig — RNA tumor analysis built on the pirlygenes data package.

Public entry points:

* :func:`trufflepig.main.analyze` — single-sample analyze (was
  ``pirlygenes analyze`` before the migration).
* :func:`trufflepig.main.compare_analyze` — multi-sample longitudinal
  comparison (was ``pirlygenes compare-analyze``).
* :func:`trufflepig.brief.recommend_therapies` — select typed therapy-review
  candidates using patient history, clinical eligibility, and RNA context.
* :mod:`trufflepig.cli` — argparse entry point exposed as the
  ``trufflepig`` console script.

The CLI and web UI share the production analysis path and report finalization.
"""

import warnings

from .purity_evidence import (
    PURITY_EVIDENCE_SCHEMA,
    PURITY_EVIDENCE_SCHEMA_VERSION,
    build_purity_evidence_estimate,
    build_purity_evidence_record,
    write_purity_evidence_record,
)
from .version import __version__

warnings.filterwarnings(
    "ignore",
    message=r"Downcasting object dtype arrays on \.fillna, \.ffill, \.bfill "
    r"is deprecated.*",
    category=FutureWarning,
    module=r"pirlygenes\.gene_sets_cancer",
)

__all__ = [
    "PURITY_EVIDENCE_SCHEMA",
    "PURITY_EVIDENCE_SCHEMA_VERSION",
    "__version__",
    "build_purity_evidence_estimate",
    "build_purity_evidence_record",
    "write_purity_evidence_record",
]
