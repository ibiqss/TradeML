"""Auditable Turkish mutual-fund research components.

This namespace is intentionally isolated from the Binance live/research
pipeline.  It starts with point-in-time TEFAS snapshots and later enriches
them with KAP fund documents and Ziraat execution rules.
"""

__all__ = ["tefas_snapshot"]
