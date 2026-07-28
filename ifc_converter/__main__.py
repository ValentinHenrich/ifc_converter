"""Ermöglicht den Aufruf mit ``python -m ifc_converter``."""

from .converter import main


if __name__ == "__main__":
    raise SystemExit(main())
