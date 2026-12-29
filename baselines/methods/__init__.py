"""Public baseline implementations for FinFUND comparisons."""

from .common import BASELINE_METHODS, ChatClient, EmbedClient, load_items
from .direct import run_bm25, run_closed, run_dense, run_fullcontext
from .dos_rag import run_dos
from .fincards import run_fincards
from .finlongdocagent import run_finlongdocagent
from .lightrag_adapter import run_lightrag
from .pot import run_pot

__all__ = [
    "BASELINE_METHODS",
    "ChatClient",
    "EmbedClient",
    "load_items",
    "run_bm25",
    "run_closed",
    "run_dense",
    "run_dos",
    "run_fincards",
    "run_finlongdocagent",
    "run_fullcontext",
    "run_lightrag",
    "run_pot",
]
