"""Clean-room Indonesian 8K RAG hallucination verification dataset generators."""

from .domains_citizen import CITIZEN_CLUSTERS
from .domains_public import PUBLIC_CLUSTERS
from .generator import (
    DOMAIN_SECTION_PROSE,
    ALL_CLUSTERS,
    format_sft_example,
    generate_split_rows,
    summarize_split,
)

__all__ = [
    "ALL_CLUSTERS",
    "CITIZEN_CLUSTERS",
    "DOMAIN_SECTION_PROSE",
    "PUBLIC_CLUSTERS",
    "format_sft_example",
    "generate_split_rows",
    "summarize_split",
]
