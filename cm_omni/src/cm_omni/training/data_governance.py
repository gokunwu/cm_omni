"""Backward-compatible data governance exports."""

from cm_omni.data_governance import (  # noqa: F401
    DataGovernanceProfile,
    apply_data_governance,
    detect_pii_spans,
    drop_semantic_duplicates,
    load_data_governance_profile,
    toxicity_score,
    validate_data_governance_profile,
)

__all__ = [
    "DataGovernanceProfile",
    "apply_data_governance",
    "load_data_governance_profile",
    "validate_data_governance_profile",
    "detect_pii_spans",
    "toxicity_score",
    "drop_semantic_duplicates",
]
