"""BiMSGP: bidirectional Mamba genomic prediction."""

__all__ = ["BiMSGP"]
__version__ = "1.0.0"


def __getattr__(name):
    if name == "BiMSGP":
        from .model import BiMSGP as _cls

        return _cls
    raise AttributeError(name)
