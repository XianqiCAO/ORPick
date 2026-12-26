"""Independent deterministic verifiers + de-circularity cross-check."""
from .verifier import VerifyResult, verify
from .independent import independent_eval, cross_check, CrossCheck

__all__ = ["VerifyResult", "verify", "independent_eval", "cross_check", "CrossCheck"]
