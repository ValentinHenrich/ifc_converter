"""Ermöglicht den Aufruf mit ``python -m ifc_conversion``."""

from .converter import main


if __name__ == "__main__":
    raise SystemExit(main())
