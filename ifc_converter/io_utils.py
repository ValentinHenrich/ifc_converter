"""Dateinamen und IFC-Eingabezugriff."""

import shutil
import tempfile
from pathlib import Path
from typing import Any


def is_ifc_input(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".ifc") or name.endswith(".ifc.cac")


def _default_output_path(ifc_path: Path, suffix: str) -> Path:
    if ifc_path.name.lower().endswith(".ifc.cac"):
        return ifc_path.with_name(ifc_path.name[:-8] + suffix)
    return ifc_path.with_suffix(suffix)


def default_step_path(ifc_path: Path) -> Path:
    return _default_output_path(ifc_path, ".step")


def default_print_path(ifc_path: Path) -> Path:
    return _default_output_path(ifc_path, ".stl")


def default_multi_object_path(ifc_path: Path) -> Path:
    return _default_output_path(ifc_path, ".3mf")


def open_ifc_file(ifcopenshell: Any, ifc_path: Path) -> Any:
    """Öffnet IFC-Inhalt auch bei zusätzlicher .cac-Endung."""
    temporary_ifc: tempfile.TemporaryDirectory[str] | None = None
    try:
        path_to_open = ifc_path
        if ifc_path.name.lower().endswith(".ifc.cac"):
            temporary_ifc = tempfile.TemporaryDirectory(prefix="ifc_cac_")
            path_to_open = Path(temporary_ifc.name) / ifc_path.name[:-4]
            shutil.copyfile(ifc_path, path_to_open)
        return ifcopenshell.open(str(path_to_open))
    finally:
        if temporary_ifc is not None:
            temporary_ifc.cleanup()
