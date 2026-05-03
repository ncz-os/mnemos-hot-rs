"""mnemos_hot — server-side Rust hot-path extensions for MNEMOS.

The compiled extension lives in ``mnemos_hot/mnemos_hot.<abi>.so``
(maturin's mixed-layout convention). This wrapper re-exports the
extension symbols at the package root so callers can just
``import mnemos_hot`` and use ``mnemos_hot.cosine(...)`` etc.

Without this wrapper, the default maturin scaffolding writes an
``__init__.py`` that does ``from .mnemos_hot import *`` followed by
``__doc__ = mnemos_hot.__doc__`` — the latter raises NameError
because the wildcard import does not bring the inner module name
into scope. We re-export explicitly to keep the surface clean.
"""
from . import mnemos_hot as _ext

__doc__ = _ext.__doc__ or __doc__
__version__ = _ext.__version__

cosine = _ext.cosine
cosine_batch = _ext.cosine_batch
top_k = _ext.top_k
judge_deterministic_score = _ext.judge_deterministic_score
normalize_embeddings = _ext.normalize_embeddings
rerank_composite = _ext.rerank_composite
sha256_batch = _ext.sha256_batch
parse_embedding = _ext.parse_embedding

__all__ = [
    "__version__",
    "cosine",
    "cosine_batch",
    "top_k",
    "judge_deterministic_score",
    "normalize_embeddings",
    "rerank_composite",
    "sha256_batch",
    "parse_embedding",
]
