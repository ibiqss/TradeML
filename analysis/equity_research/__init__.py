"""Provider-neutral U.S. equity research contracts.

This package is deliberately isolated from Binance live-trading code. It
contains research plans and validation contracts only; importing it must never
open a broker connection or place an order. Contract helpers live in
``contract_validator`` and are intentionally not imported eagerly so the CLI
can run without module re-import warnings.
"""
