"""Backward-compat shim. Import from loci.adherence directly."""
from loci.adherence import *  # noqa: F401, F403
from loci.adherence import (  # noqa: F401
    AdherenceStore, PolicyAdherenceRecord, default_adherence_dir, read_records, list_adherence_policies,
    PRODUCTION_SOURCE, REFUSAL_OUTCOMES, UNGRADED_OUTCOMES, UNKNOWN_CALLER, GRADED_MAX_TOKENS_FLOOR,
    read_labels, record_label, rotated_out_call, keep_rotated_default,
)
