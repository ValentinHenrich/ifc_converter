"""Konvertierungs-Engine für IFC, STEP, STL und 3MF."""
from __future__ import annotations
import argparse
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

from .io_utils import (
    default_multi_object_path,
    default_print_path,
    default_step_path,
    is_ifc_input,
    open_ifc_file,
)
from .ui import ProgressBar, setup_logging


LOGGER = logging.getLogger("ifc_to_step")


def convert_ifc_to_stl(
    ifc_path: Path,
    stl_path: Path,
    workers: int,
    min_size: float,
    keep_floating: bool,
    support_gap: float,
    min_wall_thickness: float,
    plate_ratio: float,
    target_bed_size: float,
    max_triangles: int,
    separate_objects: bool,
) -> tuple[int, int, int]:
    """Schneller, triangulierter IFC-Export für 3D-Druck und Vorschau."""
    try:
        import ifcopenshell
        import ifcopenshell.geom
        import fast_simplification  # noqa: F401 - Trimesh-Decimation
        import manifold3d  # noqa: F401 - stellt die Trimesh-Boolean-Engine bereit
        import mapbox_earcut  # noqa: F401 - trianguliert Polygonflächen
        import lxml  # noqa: F401 - wird für den 3MF-Export benötigt
        import numpy as np
        import trimesh
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
    except ImportError as exc:
        raise RuntimeError(
            "Für den schnellen Druckmodus fehlen Pakete. Bitte ausführen:\n"
            "python -m pip install ifcopenshell numpy trimesh manifold3d "
            "fast-simplification shapely mapbox-earcut lxml"
        ) from exc

    if not ifc_path.is_file():
        raise FileNotFoundError(f"IFC-Datei nicht gefunden: {ifc_path}")

    def numpy_vertex_normals(mesh):
        """Berechnet flächengewichtete Vertex-Normalen ohne SciPy."""
        triangles = mesh.vertices[mesh.faces]
        face_vectors = np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        )
        vertex_vectors = np.zeros_like(mesh.vertices, dtype=np.float64)
        np.add.at(vertex_vectors, mesh.faces[:, 0], face_vectors)
        np.add.at(vertex_vectors, mesh.faces[:, 1], face_vectors)
        np.add.at(vertex_vectors, mesh.faces[:, 2], face_vectors)
        lengths = np.linalg.norm(vertex_vectors, axis=1)
        valid = lengths > 1.0e-15
        vertex_vectors[valid] /= lengths[valid, None]
        return vertex_vectors

    def faces_as_closed_prisms(mesh, thickness):
        """Verdickt jedes Dreieck unabhängig zu einem geschlossenen Prisma."""
        triangles = np.asarray(mesh.vertices[mesh.faces], dtype=np.float64)
        face_normals = np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        )
        lengths = np.linalg.norm(face_normals, axis=1)
        valid = lengths > 1.0e-15
        if not np.any(valid):
            return None
        triangles = triangles[valid]
        face_normals = face_normals[valid] / lengths[valid, None]
        offset = face_normals[:, None, :] * (thickness / 2.0)
        top = triangles + offset
        bottom = triangles - offset
        prism_vertices = np.concatenate((top, bottom), axis=1).reshape(-1, 3)

        base_faces = np.asarray(
            (
                (0, 1, 2),
                (5, 4, 3),
                (0, 3, 4),
                (0, 4, 1),
                (1, 4, 5),
                (1, 5, 2),
                (2, 5, 3),
                (2, 3, 0),
            ),
            dtype=np.int64,
        )
        prism_faces = (
            base_faces[None, :, :]
            + (np.arange(len(triangles), dtype=np.int64) * 6)[:, None, None]
        ).reshape(-1, 3)
        result = trimesh.Trimesh(
            vertices=prism_vertices,
            faces=prism_faces,
            process=False,
        )
        return result if result.is_watertight else None

    def planar_mesh_as_filled_solid(mesh, thickness):
        """Vereinigt planare Dreiecke in 2D und extrudiert die gefüllte Kontur."""
        points = np.asarray(mesh.vertices, dtype=np.float64)
        center = points.mean(axis=0)
        centered = points - center
        eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
        if eigenvalues[1] <= 1.0e-15:
            return None
        # Auch bereits verdickte Rahmen besitzen eine kleine, aber nicht exakt
        # null große dritte Ausdehnung. Bis 2 % gilt das Produkt als Platte.
        if eigenvalues[0] / eigenvalues[1] >= 0.02:
            return None

        normal = eigenvectors[:, 0]
        axis_u = eigenvectors[:, 1]
        axis_v = eigenvectors[:, 2]
        if np.linalg.det(np.column_stack((axis_u, axis_v, normal))) < 0:
            axis_v *= -1.0

        coordinates_2d = np.column_stack(
            (centered @ axis_u, centered @ axis_v)
        )
        polygons = []
        for face in mesh.faces:
            polygon = Polygon(coordinates_2d[face])
            if polygon.is_valid and polygon.area > 1.0e-12:
                polygons.append(polygon)
        if not polygons:
            return None

        footprint = unary_union(polygons)
        polygon_parts = (
            [footprint]
            if footprint.geom_type == "Polygon"
            else list(getattr(footprint, "geoms", ()))
        )
        solids = []
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack((axis_u, axis_v, normal))
        transform[:3, 3] = center - normal * (thickness / 2.0)
        for polygon in polygon_parts:
            if polygon.geom_type != "Polygon" or polygon.area <= 1.0e-12:
                continue
            try:
                # Für das vereinfachte Druckmodell Innenkonturen bewusst
                # schließen: Fensterrahmen, ringförmige Fassadenplatten und
                # ähnliche Geometrien werden zu einer vollen Platte.
                polygon = Polygon(polygon.exterior)
                solid = trimesh.creation.extrude_polygon(
                    polygon,
                    height=thickness,
                    engine="earcut",
                )
                solid.apply_transform(transform)
                if solid.is_watertight:
                    solids.append(solid)
            except Exception as exc:
                LOGGER.warning("Polygonextrusion fehlgeschlagen: %s", exc)
        if not solids:
            return None
        result = trimesh.util.concatenate(solids)
        return result if result.is_watertight else None

    def plate_as_oriented_box(mesh):
        """Ersetzt ein annähernd plattenförmiges Netz durch einen sauberen Quader."""
        points = np.asarray(mesh.vertices, dtype=np.float64)
        center = points.mean(axis=0)
        centered = points - center
        covariance = centered.T @ centered / max(len(points), 1)
        _, axes = np.linalg.eigh(covariance)
        # Eigenvektoren sind Spalten; ein rechtshändiges Koordinatensystem
        # verhindert gespiegelte beziehungsweise inkonsistente Boxflächen.
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1.0
        local = centered @ axes
        local_min = local.min(axis=0)
        local_max = local.max(axis=0)
        extents = local_max - local_min
        ordered = np.sort(extents)
        if ordered[1] <= 1.0e-9 or ordered[0] > ordered[1] * plate_ratio:
            return None

        extents = np.maximum(extents, min_wall_thickness)
        local_center = (local_min + local_max) / 2.0
        world_center = center + axes @ local_center
        transform = np.eye(4)
        transform[:3, :3] = axes
        transform[:3, 3] = world_center
        return trimesh.creation.box(extents=extents, transform=transform)

    started_at = time.monotonic()
    LOGGER.info("Lade IFC für schnellen Druckexport: %s", ifc_path)
    try:
        model = open_ifc_file(ifcopenshell, ifc_path)
    except Exception as exc:
        raise RuntimeError(f"IFC-Datei konnte nicht geladen werden: {exc}") from exc

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    settings.set("weld-vertices", True)
    settings.set("apply-default-materials", False)

    products = [
        product
        for product in model.by_type("IfcProduct")
        if getattr(product, "Representation", None)
        and not product.is_a("IfcOpeningElement")
    ]
    LOGGER.info(
        "Starte parallele Tessellierung von %d Produkten mit %d Workern",
        len(products),
        workers,
    )

    iterator = ifcopenshell.geom.iterator(
        settings,
        model,
        workers,
        include=products,
        geometry_library="hybrid-cgal-simple-opencascade",
    )
    if not iterator.initialize():
        raise RuntimeError("IfcOpenShell konnte die Geometrieiteration nicht starten.")

    meshes = []
    processed = 0
    skipped = 0
    triangle_count = 0
    strengthened = 0
    open_input_meshes = 0
    standardized_plates = 0
    tessellation_progress = ProgressBar("IFC-Tessellierung", len(products))
    while True:
        shape = iterator.get()
        processed += 1
        try:
            vertices = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
            faces = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
            if len(vertices) == 0 or len(faces) == 0:
                skipped += 1
            else:
                # IfcOpenShell gibt Geometrie standardmäßig in SI-Metern aus;
                # STL ist einheitenlos, wird von Slicern aber als mm interpretiert.
                vertices *= 1000.0
                mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
                if min_size > 0 and max(mesh.extents) < min_size:
                    skipped += 1
                elif len(mesh.faces):
                    mesh_usable = True
                    standardized = (
                        plate_as_oriented_box(mesh) if plate_ratio > 0 else None
                    )
                    if standardized is not None:
                        mesh = standardized
                        standardized_plates += 1
                        strengthened += 1
                    elif min_wall_thickness > 0:
                        # Sowohl offene Flächen als auch bereits geschlossene
                        # dünne Rahmen in ein gefülltes Polygonprisma überführen.
                        filled_plate = planar_mesh_as_filled_solid(
                            mesh, min_wall_thickness
                        )
                        if filled_plate is not None:
                            mesh = filled_plate
                            strengthened += 1
                            LOGGER.debug(
                                "Planare IFC-Fläche %s inklusive Innenkonturen "
                                "als volles Polygonprisma extrudiert",
                                getattr(shape, "id", "?"),
                            )
                        if mesh.is_watertight and mesh.is_winding_consistent:
                            # Tatsächliche Dicke entlang der kleinsten
                            # Hauptachse messen. Nur wenn sie zu klein ist,
                            # Vorder- und Rückseite auf den garantierten
                            # Zielabstand setzen. Die Kontur in der Plattenebene
                            # bleibt dabei unverändert.
                            points = np.asarray(mesh.vertices, dtype=np.float64)
                            center = points.mean(axis=0)
                            centered = points - center
                            covariance = centered.T @ centered
                            _, axes = np.linalg.eigh(covariance)
                            local = centered @ axes
                            local_min = local.min(axis=0)
                            local_max = local.max(axis=0)
                            extents = local_max - local_min
                            thin_axis = int(np.argmin(extents))
                            if extents[thin_axis] < min_wall_thickness:
                                middle = (
                                    local_min[thin_axis]
                                    + local_max[thin_axis]
                                ) / 2.0
                                positive = local[:, thin_axis] >= middle
                                local[positive, thin_axis] = (
                                    middle + min_wall_thickness / 2.0
                                )
                                local[~positive, thin_axis] = (
                                    middle - min_wall_thickness / 2.0
                                )
                                expanded = mesh.copy()
                                expanded.vertices = center + local @ axes.T
                                if (
                                    expanded.is_watertight
                                    and expanded.is_winding_consistent
                                ):
                                    mesh = expanded
                                    strengthened += 1
                                else:
                                    LOGGER.warning(
                                        "Dickenanpassung von IFC-Produkt %s "
                                        "war ungültig; Original wird verwendet",
                                        getattr(shape, "id", "?"),
                                    )
                        else:
                            # Offene Flächen symmetrisch verdicken: Vorder- und
                            # Rückseite versetzen und jede freie Randkante mit
                            # zwei Seitendreiecken schließen.
                            half = min_wall_thickness / 2.0
                            count_vertices = len(mesh.vertices)
                            normals = numpy_vertex_normals(mesh)
                            centered_vertices = (
                                mesh.vertices - mesh.vertices.mean(axis=0)
                            )
                            eigenvalues, eigenvectors = np.linalg.eigh(
                                centered_vertices.T @ centered_vertices
                            )
                            # Für eine planare Platte eine einzige Normale
                            # verwenden. So bleiben alle Punkte der beiden
                            # Deckflächen exakt koplanar.
                            if (
                                eigenvalues[1] > 1.0e-15
                                and eigenvalues[0] / eigenvalues[1] < 1.0e-6
                            ):
                                plane_normal = eigenvectors[:, 0]
                                average_normal = normals.sum(axis=0)
                                if np.dot(plane_normal, average_normal) < 0:
                                    plane_normal *= -1.0
                                normals = np.repeat(
                                    plane_normal[None, :],
                                    count_vertices,
                                    axis=0,
                                )
                            thick_vertices = np.vstack(
                                (
                                    mesh.vertices + normals * half,
                                    mesh.vertices - normals * half,
                                )
                            )
                            top_faces = mesh.faces.copy()
                            bottom_faces = (
                                mesh.faces[:, ::-1] + count_vertices
                            )
                            directed_edges = np.vstack(
                                (
                                    mesh.faces[:, [0, 1]],
                                    mesh.faces[:, [1, 2]],
                                    mesh.faces[:, [2, 0]],
                                )
                            )
                            edge_keys = np.sort(directed_edges, axis=1)
                            _, inverse, edge_counts = np.unique(
                                edge_keys,
                                axis=0,
                                return_inverse=True,
                                return_counts=True,
                            )
                            boundary_edges = directed_edges[
                                edge_counts[inverse] == 1
                            ]
                            side_faces = []
                            for edge_start, edge_end in boundary_edges:
                                side_faces.append(
                                    (
                                        edge_start,
                                        edge_start + count_vertices,
                                        edge_end + count_vertices,
                                    )
                                )
                                side_faces.append(
                                    (
                                        edge_start,
                                        edge_end + count_vertices,
                                        edge_end,
                                    )
                                )
                            if side_faces:
                                thick_faces = np.vstack(
                                    (top_faces, bottom_faces, side_faces)
                                )
                                thick_mesh = trimesh.Trimesh(
                                    vertices=thick_vertices,
                                    faces=thick_faces,
                                    process=True,
                                )
                                if thick_mesh.is_watertight:
                                    mesh = thick_mesh
                                    strengthened += 1
                                else:
                                    fallback_mesh = faces_as_closed_prisms(
                                        mesh, min_wall_thickness
                                    )
                                    if fallback_mesh is not None:
                                        mesh = fallback_mesh
                                        strengthened += 1
                                        LOGGER.debug(
                                            "Offenes IFC-Produkt %s wurde als "
                                            "%d geschlossene Flächenprismen erhalten",
                                            getattr(shape, "id", "?"),
                                            len(fallback_mesh.faces) // 8,
                                        )
                                    else:
                                        open_input_meshes += 1
                                        mesh_usable = False
                                        LOGGER.warning(
                                            "Offenes IFC-Produkt %s konnte auch "
                                            "als Flächenprismen nicht verdickt werden",
                                            getattr(shape, "id", "?"),
                                        )
                            else:
                                fallback_mesh = faces_as_closed_prisms(
                                    mesh, min_wall_thickness
                                )
                                if fallback_mesh is not None:
                                    mesh = fallback_mesh
                                    strengthened += 1
                                else:
                                    open_input_meshes += 1
                                    mesh_usable = False
                    if mesh_usable:
                        product = model.by_id(int(shape.id))
                        product_name = (
                            getattr(product, "Name", None)
                            or getattr(shape, "guid", None)
                            or f"IFC_{shape.id}"
                        )
                        mesh.metadata["name"] = (
                            f"{product.is_a()}_{shape.id}_{product_name}"
                        )
                        meshes.append(mesh)
                        triangle_count += len(mesh.faces)
                    else:
                        skipped += 1
                else:
                    skipped += 1
        except Exception as exc:
            skipped += 1
            LOGGER.warning("Tesselliertes Produkt übersprungen: %s", exc)

        tessellation_progress.update(processed)
        if not iterator.next():
            break
    tessellation_progress.finish()

    if not meshes:
        raise RuntimeError("Keine exportierbare Dreiecksgeometrie gefunden.")

    # Zuerst auf die endgültige Druckgröße skalieren. Würde erst der Slicer
    # verkleinern, würde auch die zuvor erzeugte Mindestwandstärke mitschrumpfen.
    if target_bed_size > 0:
        model_bounds = np.asarray([mesh.bounds for mesh in meshes])
        global_min = model_bounds[:, 0, :].min(axis=0)
        global_max = model_bounds[:, 1, :].max(axis=0)
        global_size = global_max - global_min
        largest_xy = float(max(global_size[0], global_size[1]))
        print_scale = min(1.0, target_bed_size / largest_xy)
        model_center = (global_min + global_max) / 2.0
        if print_scale < 1.0:
            for mesh in meshes:
                mesh.vertices = (
                    np.asarray(mesh.vertices) - model_center
                ) * print_scale
            LOGGER.info(
                "Modell proportional um Faktor %.6f auf %.1f x %.1f mm skaliert",
                print_scale,
                global_size[0] * print_scale,
                global_size[1] * print_scale,
            )
        else:
            LOGGER.info(
                "Modell passt bereits auf %.1f mm Druckbett; keine Verkleinerung",
                target_bed_size,
            )

    # Nach der Skalierung die Zielstärke erneut in finalen Druckmillimetern
    # erzwingen. Das erhält besonders senkrechte und diagonale dünne Bauteile.
    post_scale_strengthened = 0
    if min_wall_thickness > 0:
        for mesh in meshes:
            if not mesh.is_watertight:
                continue
            points = np.asarray(mesh.vertices, dtype=np.float64)
            center = points.mean(axis=0)
            centered = points - center
            _, axes = np.linalg.eigh(centered.T @ centered)
            local = centered @ axes
            local_min = local.min(axis=0)
            local_max = local.max(axis=0)
            extents = local_max - local_min
            thin_axis = int(np.argmin(extents))
            if extents[thin_axis] >= min_wall_thickness:
                continue
            middle = (local_min[thin_axis] + local_max[thin_axis]) / 2.0
            positive = local[:, thin_axis] >= middle
            local[positive, thin_axis] = middle + min_wall_thickness / 2.0
            local[~positive, thin_axis] = middle - min_wall_thickness / 2.0
            mesh.vertices = center + local @ axes.T
            post_scale_strengthened += 1
        LOGGER.info(
            "Nach Druckskalierung %d Teilnetze auf mindestens %.3f mm verstärkt",
            post_scale_strengthened,
            min_wall_thickness,
        )

    LOGGER.info(
        "Mindestwandstärke %.3f mm: %d geschlossene Teilnetze verstärkt, "
        "%d offene Teilnetze nicht aufweitbar; %d Platten durch Standardprismen ersetzt",
        min_wall_thickness,
        strengthened,
        open_input_meshes,
        standardized_plates,
    )

    # Nur Teilnetze behalten, die direkt oder über eine Kette anderer Teilnetze
    # mit der untersten Bauebene verbunden sind. Die Bounding-Box-Toleranz
    # überbrückt kleine Fugen, die durch IFC-Modellierungsungenauigkeiten entstehen.
    floating_removed = 0
    if not keep_floating and len(meshes) > 1:
        LOGGER.info(
            "Suche schwebende Teile mit %.3f mm Verbindungstoleranz ...",
            support_gap,
        )
        bounds = np.asarray([mesh.bounds for mesh in meshes])
        model_min_z = float(bounds[:, 0, 2].min())
        connected = {
            index
            for index, box in enumerate(bounds)
            if box[0, 2] <= model_min_z + support_gap
        }

        changed = True
        while changed:
            changed = False
            for candidate in range(len(meshes)):
                if candidate in connected:
                    continue
                candidate_box = bounds[candidate]
                for anchor in connected:
                    anchor_box = bounds[anchor]
                    boxes_touch = bool(
                        np.all(
                            candidate_box[0] <= anchor_box[1] + support_gap
                        )
                        and np.all(
                            anchor_box[0] <= candidate_box[1] + support_gap
                        )
                    )
                    if boxes_touch:
                        connected.add(candidate)
                        changed = True
                        break

        floating_removed = len(meshes) - len(connected)
        meshes = [mesh for index, mesh in enumerate(meshes) if index in connected]
        if not meshes:
            raise RuntimeError(
                "Nach dem Entfernen schwebender Teile ist keine Geometrie übrig."
            )
        LOGGER.info(
            "Standprüfung beendet: %d Teilnetze behalten, %d schwebende entfernt",
            len(meshes),
            floating_removed,
        )

    if separate_objects:
        # 3MF kann im Gegensatz zu STL mehrere benannte Objekte enthalten.
        object_bounds = np.asarray([mesh.bounds for mesh in meshes])
        global_min = object_bounds[:, 0, :].min(axis=0)
        global_max = object_bounds[:, 1, :].max(axis=0)
        translation = (
            -float((global_min[0] + global_max[0]) / 2.0),
            -float((global_min[1] + global_max[1]) / 2.0),
            -float(global_min[2]),
        )
        scene = trimesh.Scene()
        object_triangles = 0
        for object_index, mesh in enumerate(meshes, start=1):
            mesh.apply_translation(translation)
            name = str(mesh.metadata.get("name") or f"IFC_Object_{object_index}")
            scene.add_geometry(
                mesh,
                node_name=f"{object_index:04d}_{name}",
                geom_name=f"{object_index:04d}_{name}",
            )
            object_triangles += len(mesh.faces)

        stl_path.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.info(
            "Schreibe 3MF mit %d einzeln bearbeitbaren Objekten und %d Dreiecken: %s",
            len(meshes),
            object_triangles,
            stl_path,
        )
        scene.export(stl_path, file_type="3mf")
        LOGGER.info(
            "Mehrkörper-3MF fertig: %.1f MB, Dauer %.1f s",
            stl_path.stat().st_size / (1024 * 1024),
            time.monotonic() - started_at,
        )
        return len(meshes), skipped, object_triangles

    LOGGER.info(
        "Vereinige %d Teilnetze mit der Manifold-Mesh-Engine ...", len(meshes)
    )
    boolean_started = time.monotonic()
    try:
        combined = trimesh.boolean.union(
            meshes, engine="manifold", check_volume=False
        )
    except Exception as exc:
        raise RuntimeError(
            "Die Teilnetze konnten nicht manifold vereinigt werden. Mindestens "
            f"ein IFC-Teilnetz ist wahrscheinlich offen oder ungültig: {exc}"
        ) from exc
    if combined is None or len(combined.faces) == 0:
        raise RuntimeError("Die Manifold-Vereinigung lieferte kein Drucknetz.")
    LOGGER.info(
        "Manifold-Vereinigung abgeschlossen: %d Dreiecke (%.1f s)",
        len(combined.faces),
        time.monotonic() - boolean_started,
    )
    LOGGER.info(
        "Netzstatus direkt nach Boolean: wasserdicht=%s, Orientierung=%s",
        combined.is_watertight,
        combined.is_winding_consistent,
    )
    # Das Ergebnis der Manifold-Engine ist bereits topologisch bereinigt.
    # Nachträgliches Verschmelzen naher Punkte oder erneutes Lochfüllen kann
    # getrennte, aber dicht beieinanderliegende Shells verbinden und dadurch
    # gerade wieder Non-Manifold-Kanten erzeugen.

    if max_triangles > 0 and len(combined.faces) > max_triangles:
        LOGGER.info(
            "Reduziere Drucknetz von %d auf maximal %d Dreiecke ...",
            len(combined.faces),
            max_triangles,
        )
        simplify_started = time.monotonic()
        try:
            simplified = combined.simplify_quadric_decimation(
                face_count=max_triangles
            )
            if (
                simplified is not None
                and len(simplified.faces) > 0
                and simplified.is_watertight
                and simplified.is_winding_consistent
            ):
                combined = simplified
                LOGGER.info(
                    "Netzreduktion abgeschlossen: %d Dreiecke (%.1f s)",
                    len(combined.faces),
                    time.monotonic() - simplify_started,
                )
            else:
                LOGGER.warning(
                    "Reduziertes Netz wäre nicht manifold; verwende das "
                    "gültige unreduzierte Netz"
                )
        except Exception as exc:
            LOGGER.warning(
                "Netzreduktion fehlgeschlagen; verwende unreduziertes Netz: %s",
                exc,
            )

    # Große IFC-Georeferenzkoordinaten verlieren beim Float32-STL-Export
    # Präzision. Deshalb X/Y um den Modellmittelpunkt zentrieren und Z auf das
    # Druckbett setzen. Form und Abmessungen bleiben unverändert.
    z_offset = float(combined.bounds[0, 2])
    xy_center = combined.bounds.mean(axis=0)[:2]
    translation = (-float(xy_center[0]), -float(xy_center[1]), -z_offset)
    combined.apply_translation(translation)
    LOGGER.info(
        "Modell zum STL-Ursprung verschoben: X=%.3f, Y=%.3f, Z=%.3f mm",
        *translation,
    )

    if not combined.is_watertight or not combined.is_winding_consistent:
        edge_use_count = np.bincount(
            combined.edges_unique_inverse,
            minlength=len(combined.edges_unique),
        )
        open_edges = int(np.count_nonzero(edge_use_count == 1))
        nonmanifold_edges = int(np.count_nonzero(edge_use_count > 2))
        raise RuntimeError(
            "Das vereinigte Netz ist weiterhin nicht manifold/wasserdicht. "
            f"Offene Kanten: {open_edges}, mehrfach belegte Kanten: "
            f"{nonmanifold_edges}. Die STL-Datei wurde nicht geschrieben."
        )

    stl_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info(
        "Schreibe STL mit %d Dreiecken: %s", len(combined.faces), stl_path
    )
    combined.export(stl_path, file_type="stl")
    # STL nutzt Float32. Deshalb die tatsächlich geschriebene Datei erneut
    # prüfen, nicht nur das genauere Float64-Netz im Arbeitsspeicher.
    exported_mesh = trimesh.load_mesh(stl_path, file_type="stl", process=True)
    if not exported_mesh.is_watertight:
        edge_use_count = np.bincount(
            exported_mesh.edges_unique_inverse,
            minlength=len(exported_mesh.edges_unique),
        )
        raise RuntimeError(
            "Die geschriebene Float32-STL ist nicht manifold. "
            f"Offene Kanten: {int(np.count_nonzero(edge_use_count == 1))}, "
            "mehrfach belegte Kanten: "
            f"{int(np.count_nonzero(edge_use_count > 2))}."
        )
    LOGGER.info(
        "Druckexport fertig: %.1f MB, wasserdicht=%s, Dauer %.1f s",
        stl_path.stat().st_size / (1024 * 1024),
        combined.is_watertight,
        time.monotonic() - started_at,
    )
    if floating_removed:
        LOGGER.info("%d schwebende Teilnetze wurden entfernt", floating_removed)
    return processed - skipped, skipped, len(combined.faces)


def convert_stl_to_faceted_step(stl_path: Path, step_path: Path) -> tuple[int, int]:
    """Baut aus einem vereinfachten Manifold-STL facettierte STEP-Solids."""
    try:
        import numpy as np
        import trimesh
        from OCP.BRep import BRep_Builder
        from OCP.BRepBuilderAPI import (
            BRepBuilderAPI_MakeFace,
            BRepBuilderAPI_MakePolygon,
            BRepBuilderAPI_MakeSolid,
            BRepBuilderAPI_Sewing,
        )
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.IFSelect import IFSelect_ReturnStatus
        from OCP.Interface import Interface_Static
        from OCP.gp import gp_Pnt
        from OCP.STEPControl import (
            STEPControl_Reader,
            STEPControl_StepModelType,
            STEPControl_Writer,
        )
        from OCP.TopAbs import TopAbs_ShapeEnum
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS, TopoDS_Compound
    except ImportError as exc:
        raise RuntimeError(
            "Für facettiertes STEP fehlen Pakete. Bitte installieren:\n"
            "python -m pip install trimesh numpy cadquery-ocp"
        ) from exc

    mesh = trimesh.load_mesh(stl_path, file_type="stl", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise RuntimeError("Das vereinfachte STL enthält kein verwendbares Netz.")
    if not mesh.is_watertight:
        raise RuntimeError("Das vereinfachte STL ist nicht wasserdicht.")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    sewing = BRepBuilderAPI_Sewing(1.0e-4, True, True, True, False)
    LOGGER.info(
        "Erzeuge %d facettierte OpenCASCADE-Flächen für STEP ...", len(faces)
    )
    facet_progress = ProgressBar("STEP-Facetten", len(faces))
    for face_index, indices in enumerate(faces, start=1):
        polygon = BRepBuilderAPI_MakePolygon()
        for vertex_index in indices:
            x, y, z = vertices[vertex_index]
            polygon.Add(gp_Pnt(float(x), float(y), float(z)))
        polygon.Close()
        if polygon.IsDone():
            made_face = BRepBuilderAPI_MakeFace(polygon.Wire(), True)
            if made_face.IsDone():
                sewing.Add(made_face.Face())
        facet_progress.update(face_index)
    facet_progress.finish()

    LOGGER.info("Vernähe facettierte STEP-Flächen ...")
    sewing.Perform()
    sewn_shape = sewing.SewedShape()
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    shell_count = 0
    solid_count = 0
    shell_explorer = TopExp_Explorer(
        sewn_shape, TopAbs_ShapeEnum.TopAbs_SHELL
    )
    while shell_explorer.More():
        shell_count += 1
        shell = TopoDS.Shell_s(shell_explorer.Current())
        solid = BRepBuilderAPI_MakeSolid(shell).Solid()
        if (
            not solid.IsNull()
            and shell.Closed()
            and BRepCheck_Analyzer(solid).IsValid()
        ):
            builder.Add(compound, solid)
            solid_count += 1
        shell_explorer.Next()

    if solid_count == 0:
        raise RuntimeError(
            "Die facettierten Flächen konnten nicht zu einem geschlossenen "
            "STEP-Solid vernäht werden."
        )

    step_path.parent.mkdir(parents=True, exist_ok=True)
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetIVal_s("write.step.assembly", 0)
    writer = STEPControl_Writer()
    if (
        writer.Transfer(compound, STEPControl_StepModelType.STEPControl_AsIs)
        != IFSelect_ReturnStatus.IFSelect_RetDone
    ):
        raise RuntimeError("Facettiertes Modell konnte nicht an STEP übergeben werden.")
    LOGGER.info("Schreibe approximierte STEP-Datei: %s", step_path)
    if writer.Write(str(step_path)) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError("Approximierte STEP-Datei konnte nicht geschrieben werden.")

    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError("Approximierte STEP-Datei ist nicht wieder einlesbar.")
    LOGGER.info(
        "Facettiertes STEP fertig: %d Solids aus %d Shells, %.1f MB",
        solid_count,
        shell_count,
        step_path.stat().st_size / (1024 * 1024),
    )
    return solid_count, len(faces)


def convert_ifc_to_faceted_step(
    ifc_path: Path,
    step_path: Path,
    workers: int,
    min_size: float,
    keep_floating: bool,
    support_gap: float,
    min_wall_thickness: float,
    plate_ratio: float,
    target_bed_size: float,
    max_triangles: int,
) -> tuple[int, int, int, int]:
    """Führt den vereinfachten Mesh-Workflow aus und überträgt ihn nach STEP."""
    with tempfile.TemporaryDirectory(prefix="ifc_mesh_step_") as temp_dir:
        temporary_stl = Path(temp_dir) / "simplified.stl"
        exported, skipped, _ = convert_ifc_to_stl(
            ifc_path,
            temporary_stl,
            workers,
            min_size,
            keep_floating,
            support_gap,
            min_wall_thickness,
            plate_ratio,
            target_bed_size,
            max_triangles,
            False,
        )
        solids, triangles = convert_stl_to_faceted_step(
            temporary_stl, step_path
        )
    return exported, skipped, solids, triangles


def _dependencies():
    try:
        import ifcopenshell
        import ifcopenshell.geom
        from ifcopenshell import ifcopenshell_wrapper
        from OCP.BRep import BRep_Builder
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.BRepClass3d import BRepClass3d
        from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
        from OCP.BRepTools import BRepTools
        from OCP.IFSelect import IFSelect_ReturnStatus
        from OCP.Interface import Interface_Static
        from OCP.GeomAbs import GeomAbs_SurfaceType
        from OCP.gp import gp_Vec
        from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TopAbs import TopAbs_ShapeEnum
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopTools import TopTools_ListOfShape
        from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
    except ImportError as exc:
        raise RuntimeError(
            "Abhängigkeiten fehlen. Bitte ausführen:\n"
            "python -m pip install ifcopenshell cadquery-ocp"
        ) from exc

    return (
        ifcopenshell,
        ifcopenshell.geom,
        ifcopenshell_wrapper,
        BRep_Builder,
        BRepAdaptor_Surface,
        BRepAlgoAPI_Fuse,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_Sewing,
        BRepCheck_Analyzer,
        BRepClass3d,
        BRepPrimAPI_MakePrism,
        BRepTools,
        IFSelect_ReturnStatus,
        Interface_Static,
        GeomAbs_SurfaceType,
        gp_Vec,
        STEPControl_StepModelType,
        STEPControl_Writer,
        STEPControl_Reader,
        TopAbs_ShapeEnum,
        TopExp_Explorer,
        TopTools_ListOfShape,
        TopoDS,
        TopoDS_Compound,
        TopoDS_Shape,
    )


def convert_ifc_to_step(
    ifc_path: Path,
    step_path: Path,
    surface_thickness: float = 2.0,
    fuse_step: bool = False,
) -> tuple[int, int, int, int, int]:
    """Lädt *ifc_path* und exportiert alle Körper gemeinsam nach *step_path*."""
    (
        ifcopenshell,
        ifc_geom,
        ifc_wrapper,
        BRep_Builder,
        BRepAdaptor_Surface,
        BRepAlgoAPI_Fuse,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_Sewing,
        BRepCheck_Analyzer,
        BRepClass3d,
        BRepPrimAPI_MakePrism,
        BRepTools,
        IFSelect_ReturnStatus,
        Interface_Static,
        GeomAbs_SurfaceType,
        gp_Vec,
        STEPControl_StepModelType,
        STEPControl_Writer,
        STEPControl_Reader,
        TopAbs_ShapeEnum,
        TopExp_Explorer,
        TopTools_ListOfShape,
        TopoDS,
        TopoDS_Compound,
        TopoDS_Shape,
    ) = _dependencies()

    if not ifc_path.is_file():
        raise FileNotFoundError(f"IFC-Datei nicht gefunden: {ifc_path}")

    started_at = time.monotonic()
    LOGGER.info("Lade IFC-Datei: %s", ifc_path)
    temporary_ifc: tempfile.TemporaryDirectory[str] | None = None
    try:
        path_to_open = ifc_path
        if ifc_path.name.lower().endswith(".ifc.cac"):
            temporary_ifc = tempfile.TemporaryDirectory(prefix="ifc_cac_")
            path_to_open = Path(temporary_ifc.name) / ifc_path.name[:-4]
            shutil.copyfile(ifc_path, path_to_open)
        model = ifcopenshell.open(str(path_to_open))
    except Exception as exc:
        if ifc_path.name.lower().endswith(".ifc.cac"):
            raise RuntimeError(
                "Die .ifc.cac-Datei wurde erkannt, konnte aber nicht als IFC "
                "gelesen werden. Möglicherweise ist sie komprimiert, verschlüsselt "
                "oder ein proprietäres Cache-Format und muss zuerst durch das "
                "erzeugende Programm als reguläre .ifc-Datei exportiert werden. "
                f"Technische Meldung: {exc}"
            ) from exc
        raise RuntimeError(f"IFC-Datei konnte nicht geladen werden: {exc}") from exc
    finally:
        if temporary_ifc is not None:
            temporary_ifc.cleanup()

    products = model.by_type("IfcProduct")
    LOGGER.info(
        "IFC geladen: %d Produkte gefunden (%.1f s)",
        len(products),
        time.monotonic() - started_at,
    )

    settings = ifc_geom.settings()
    # SERIALIZED liefert exakte B-Rep-Daten statt eines Dreiecksnetzes.
    # Weltkoordinaten sorgen dafür, dass alle Bauteile richtig positioniert sind.
    try:
        settings.set("iterator-output", ifc_wrapper.SERIALIZED)
        settings.set("use-world-coords", True)
    except Exception as exc:
        raise RuntimeError(
            "Die installierte IfcOpenShell-Version unterstützt keine serialisierte "
            "OpenCASCADE-B-Rep-Ausgabe. Bitte IfcOpenShell aktualisieren."
        ) from exc

    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    all_solids = []
    exported = 0
    skipped = 0
    solid_count = 0
    surface_products = 0
    sewing = BRepBuilderAPI_Sewing(1.0e-4, True, True, True, False)

    with tempfile.TemporaryDirectory(prefix="ifc_step_") as temp_dir:
        temp_path = Path(temp_dir)

        LOGGER.info("Erzeuge und analysiere OpenCASCADE-Geometrie ...")
        geometry_progress = ProgressBar("STEP-Geometrie", len(products))
        for product_index, product in enumerate(products, start=1):
            geometry_progress.update(product_index)
            # Öffnungselemente sind Abzugskörper und sollen nicht selbst erscheinen.
            if product.is_a("IfcOpeningElement"):
                continue
            if not getattr(product, "Representation", None):
                continue

            try:
                result = ifc_geom.create_shape(
                    settings, product, geometry_library="opencascade"
                )
                geometry = result.geometry
                brep_data = geometry.brep_data
                if isinstance(brep_data, bytes):
                    brep_data = brep_data.decode("utf-8")

                brep_file = temp_path / f"product_{product.id()}.brep"
                brep_file.write_text(brep_data, encoding="utf-8")

                shape = TopoDS_Shape()
                read_builder = BRep_Builder()
                if not BRepTools.Read_s(shape, str(brep_file), read_builder):
                    raise RuntimeError("B-Rep konnte nicht eingelesen werden")
                if shape.IsNull():
                    raise RuntimeError("B-Rep ist leer")

                # IFC-Elemente bestehen häufig selbst aus verschachtelten
                # Compounds. Nur die tatsächlichen Solids zu übernehmen hält die
                # STEP-Struktur flach und wird von Web-Viewern besser unterstützt.
                explorer = TopExp_Explorer(shape, TopAbs_ShapeEnum.TopAbs_SOLID)
                product_solids = 0
                while explorer.More():
                    all_solids.append(TopoDS.Solid_s(explorer.Current()))
                    product_solids += 1
                    solid_count += 1
                    explorer.Next()

                if product_solids == 0:
                    face_explorer = TopExp_Explorer(
                        shape, TopAbs_ShapeEnum.TopAbs_FACE
                    )
                    product_faces = 0
                    while face_explorer.More():
                        sewing.Add(face_explorer.Current())
                        product_faces += 1
                        face_explorer.Next()
                    if product_faces == 0:
                        raise RuntimeError("Geometrie enthält weder Körper noch Flächen")
                    surface_products += 1
                exported += 1
            except Exception as exc:
                skipped += 1
                print(
                    f"Warnung: #{product.id()} {product.is_a()} wurde "
                    f"übersprungen: {exc}",
                    file=sys.stderr,
                )
        geometry_progress.finish()

    LOGGER.info(
        "Geometrieaufbereitung beendet: %d Produkte, %d Ausgangskörper, "
        "%d Flächenprodukte, %d übersprungen (%.1f s)",
        exported,
        solid_count,
        surface_products,
        skipped,
        time.monotonic() - started_at,
    )

    if exported == 0:
        raise RuntimeError(
            "Die IFC-Datei enthält keine konvertierbare Geometrie."
        )

    # Einzelflächen zu Shells vernähen und geschlossene Shells in echte
    # Volumenkörper umwandeln.
    open_shells = 0
    thickened_faces = 0
    local_fuse_before = 0
    local_fuse_after = 0

    def add_thickened_planar_faces(open_shape) -> int:
        """Verdickt und vereinigt planare Flächen innerhalb einer offenen Hülle."""
        nonlocal local_fuse_before, local_fuse_after
        local_solids = []
        face_iterator = TopExp_Explorer(
            open_shape, TopAbs_ShapeEnum.TopAbs_FACE
        )
        while face_iterator.More():
            face = TopoDS.Face_s(face_iterator.Current())
            try:
                surface = BRepAdaptor_Surface(face, True)
                if surface.GetType() != GeomAbs_SurfaceType.GeomAbs_Plane:
                    face_iterator.Next()
                    continue

                direction = surface.Plane().Axis().Direction()
                extrusion = gp_Vec(
                    direction.X() * surface_thickness,
                    direction.Y() * surface_thickness,
                    direction.Z() * surface_thickness,
                )
                prism_shape = BRepPrimAPI_MakePrism(
                    face, extrusion, True, True
                ).Shape()
                prism_iterator = TopExp_Explorer(
                    prism_shape, TopAbs_ShapeEnum.TopAbs_SOLID
                )
                while prism_iterator.More():
                    prism_solid = TopoDS.Solid_s(prism_iterator.Current())
                    if BRepCheck_Analyzer(prism_solid).IsValid():
                        local_solids.append(prism_solid)
                    prism_iterator.Next()
            except Exception as exc:
                LOGGER.warning("Offene Fläche konnte nicht verdickt werden: %s", exc)
            face_iterator.Next()

        if len(local_solids) <= 1:
            all_solids.extend(local_solids)
            return len(local_solids)

        # Ein lokaler Fuse pro Shell ist deutlich günstiger als die frühere
        # modellweite Vereinigung. Sehr große Gruppen werden nicht boolesch
        # bearbeitet, damit kein neuer stundenlanger Engpass entsteht.
        if len(local_solids) > 500:
            LOGGER.warning(
                "Lokale Shell enthält %d Prismen; Fuse aus Laufzeitgründen "
                "übersprungen",
                len(local_solids),
            )
            all_solids.extend(local_solids)
            return len(local_solids)

        local_arguments = TopTools_ListOfShape()
        for local_solid in local_solids:
            local_arguments.Append(local_solid)
        local_fuser = BRepAlgoAPI_Fuse()
        local_fuser.SetArguments(local_arguments)
        local_fuser.SetFuzzyValue(1.0e-4)
        local_fuser.SetNonDestructive(True)
        local_fuser.Build()

        if not local_fuser.IsDone() or local_fuser.Shape().IsNull():
            all_solids.extend(local_solids)
            return len(local_solids)

        fused_local_solids = []
        local_explorer = TopExp_Explorer(
            local_fuser.Shape(), TopAbs_ShapeEnum.TopAbs_SOLID
        )
        while local_explorer.More():
            fused_local_solids.append(
                TopoDS.Solid_s(local_explorer.Current())
            )
            local_explorer.Next()
        if not fused_local_solids:
            all_solids.extend(local_solids)
            return len(local_solids)

        all_solids.extend(fused_local_solids)
        local_fuse_before += len(local_solids)
        local_fuse_after += len(fused_local_solids)
        return len(fused_local_solids)

    if surface_products:
        sewing_started = time.monotonic()
        LOGGER.info(
            "Vernähe Flächen von %d Produkten; dieser Schritt kann länger dauern ...",
            surface_products,
        )
        sewing.Perform()
        LOGGER.info(
            "Flächen vernäht (%.1f s)", time.monotonic() - sewing_started
        )
        sewn_shape = sewing.SewedShape()
        shell_explorer = TopExp_Explorer(
            sewn_shape, TopAbs_ShapeEnum.TopAbs_SHELL
        )
        while shell_explorer.More():
            shell = TopoDS.Shell_s(shell_explorer.Current())
            if not shell.Closed():
                open_shells += 1
                added = add_thickened_planar_faces(shell)
                thickened_faces += added
                solid_count += added
                shell_explorer.Next()
                continue

            solid = BRepBuilderAPI_MakeSolid(shell).Solid()
            if solid.IsNull() or not BRepCheck_Analyzer(solid).IsValid():
                open_shells += 1
                added = add_thickened_planar_faces(shell)
                thickened_faces += added
                solid_count += added
            else:
                all_solids.append(solid)
                solid_count += 1
            shell_explorer.Next()
        LOGGER.info(
            "Shell-Auswertung beendet: %d Körper, %d offene/ungültige Hüllen, "
            "%d resultierende Körper aus verdickten Flächen mit %.3f mm",
            solid_count,
            open_shells,
            thickened_faces,
            surface_thickness,
        )
        if local_fuse_before:
            LOGGER.info(
                "Lokale Shell-Vereinigung: %d Flächenprismen -> %d Körper",
                local_fuse_before,
                local_fuse_after,
            )

    if solid_count == 0:
        raise RuntimeError(
            "Die IFC-Flächen bilden auch nach dem Vernähen keine geschlossene "
            "Hülle. Für einen Vollkörper müssen die Außenflächen lückenlos sein."
        )

    # Innere Shells (z. B. vollständig eingeschlossene Räume) entfernen. Aus
    # der äußeren Shell entsteht ein gefüllter Solid, was Materialfehler und
    # unnötige Innengeometrie beim 3D-Druck vermeidet.
    printable_solids = []
    LOGGER.info(
        "Entferne innere Hohlräume aus %d Körpern ...", len(all_solids)
    )
    cavity_progress = ProgressBar("Hohlräume", len(all_solids))
    for solid_index, solid in enumerate(all_solids, start=1):
        cavity_progress.update(solid_index)
        try:
            outer_shell = BRepClass3d.OuterShell_s(solid)
            filled = BRepBuilderAPI_MakeSolid(outer_shell).Solid()
            if not filled.IsNull() and BRepCheck_Analyzer(filled).IsValid():
                printable_solids.append(filled)
            else:
                printable_solids.append(solid)
        except Exception:
            printable_solids.append(solid)
    cavity_progress.finish()

    if not fuse_step:
        # Ein STEP-Produkt darf mehrere Solids enthalten. Das direkte Verpacken
        # vermeidet den extrem teuren O(n)- bis O(n²)-Boolean-Fallback.
        result_shapes = printable_solids
        LOGGER.info(
            "Schneller STEP-Modus: Boolean-Vereinigung von %d Körpern "
            "übersprungen; Körper werden in ein gemeinsames STEP-Produkt gepackt",
            len(printable_solids),
        )
    else:
        # Optionaler exakter Fuse für Fälle, in denen wirklich ein einziges
        # geometrisch verschmolzenes Solid benötigt wird.
        arguments = TopTools_ListOfShape()
        for solid in printable_solids:
            arguments.Append(solid)

        fuse_started = time.monotonic()
        LOGGER.info(
            "Starte globale Boolean-Vereinigung von %d Körpern ...",
            len(printable_solids),
        )
        fuser = BRepAlgoAPI_Fuse()
        fuser.SetArguments(arguments)
        fuser.SetFuzzyValue(1.0e-4)
        fuser.SetNonDestructive(True)
        fuser.Build()
        if fuser.IsDone() and not fuser.Shape().IsNull():
            LOGGER.info(
                "Globale Boolean-Vereinigung erfolgreich (%.1f s)",
                time.monotonic() - fuse_started,
            )
            result_shapes = [fuser.Shape()]
        else:
            LOGGER.warning(
                "Globale Vereinigung fehlgeschlagen (%.1f s); "
                "verwende die unveränderten Körper ohne langsamen Paar-Fallback",
                time.monotonic() - fuse_started,
            )
            result_shapes = printable_solids

    fused_shape = TopoDS_Compound()
    fused_builder = BRep_Builder()
    fused_builder.MakeCompound(fused_shape)
    for result_shape in result_shapes:
        fused_builder.Add(fused_shape, result_shape)

    remaining_solids = 0
    result_explorer = TopExp_Explorer(
        fused_shape, TopAbs_ShapeEnum.TopAbs_SOLID
    )
    while result_explorer.More():
        remaining_solids += 1
        result_explorer.Next()

    # Genau ein Top-Level-Shape an den STEP-Writer übergeben. Falls räumlich
    # getrennte Körper vorhanden sind, liegen sie dennoch in einem STEP-Produkt.
    builder.Add(compound, fused_shape)
    LOGGER.info(
        "Vereinigung enthält %d räumlich getrennte Volumenkörper",
        remaining_solids,
    )

    step_path.parent.mkdir(parents=True, exist_ok=True)
    # AP214 ist breit unterstützt. Assembly=0 verhindert, dass der flache
    # Compound erneut als tausendteilige STEP-Baugruppe serialisiert wird.
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetIVal_s("write.step.assembly", 0)
    LOGGER.info("Übergebe Geometrie an STEP-Writer ...")
    writer = STEPControl_Writer()
    transfer_status = writer.Transfer(
        compound, STEPControl_StepModelType.STEPControl_AsIs
    )
    if transfer_status != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError("Die Geometrie konnte nicht an den STEP-Writer übergeben werden.")

    LOGGER.info("Schreibe STEP-Datei: %s", step_path)
    write_started = time.monotonic()
    write_status = writer.Write(str(step_path))
    if write_status != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError(f"STEP-Datei konnte nicht geschrieben werden: {step_path}")
    LOGGER.info(
        "STEP-Datei geschrieben: %.1f MB (%.1f s)",
        step_path.stat().st_size / (1024 * 1024),
        time.monotonic() - write_started,
    )

    # Nicht nur den Rückgabecode des Writers prüfen, sondern sicherstellen, dass
    # ein unabhängiger STEP-Reader die Datei wirklich wieder öffnen kann.
    reader = STEPControl_Reader()
    LOGGER.info("Validiere die erzeugte STEP-Datei durch erneutes Einlesen ...")
    read_status = reader.ReadFile(str(step_path))
    if read_status != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError(
            "Die erzeugte STEP-Datei ist nicht wieder einlesbar und wurde "
            "daher als ungültig erkannt."
        )
    if reader.NbRootsForTransfer() < 1:
        raise RuntimeError("Die STEP-Datei enthält keinen übertragbaren Volumenkörper.")
    LOGGER.info(
        "Konvertierung und Validierung abgeschlossen (Gesamtdauer %.1f s)",
        time.monotonic() - started_at,
    )

    return exported, skipped, solid_count, open_shells, remaining_solids


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Konvertiert eine IFC-Datei in eine STEP-Datei."
    )
    parser.add_argument("input", type=Path, help="IFC-Eingabedatei")
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        help="STEP-Ausgabedatei (Standard: Eingabename mit Endung .step)",
    )
    parser.add_argument(
        "--surface-thickness",
        type=float,
        default=2.0,
        metavar="MM",
        help=(
            "Dicke für offene planare IFC-Flächen in Millimetern "
            "(Standard: 2.0)"
        ),
    )
    parser.add_argument(
        "--print-mode",
        action="store_true",
        help=(
            "Schneller triangulierter 3D-Druckexport als STL; überspringt die "
            "langsamen exakten STEP-Boolean-Operationen"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Anzahl paralleler IFC-Geometrie-Worker im Druckmodus",
    )
    parser.add_argument(
        "--min-size",
        type=float,
        default=0.0,
        metavar="MM",
        help="Bauteile kleiner als dieser Wert werden im Druckmodus ausgelassen",
    )
    parser.add_argument(
        "--keep-floating",
        action="store_true",
        help="Schwebende, nicht mit der Grundebene verbundene Teile beibehalten",
    )
    parser.add_argument(
        "--support-gap",
        type=float,
        default=0.5,
        metavar="MM",
        help=(
            "Maximaler Abstand, der bei der Standprüfung als Verbindung gilt "
            "(Standard: 0.5 mm)"
        ),
    )
    parser.add_argument(
        "--min-wall-thickness",
        type=float,
        default=1.0,
        metavar="MM",
        help=(
            "Garantierte Mindestdicke plattenartiger und offener Flächen "
            "(Standard: 1.0 mm, 0 deaktiviert)"
        ),
    )
    parser.add_argument(
        "--plate-ratio",
        type=float,
        default=0.0,
        metavar="RATIO",
        help=(
            "Experimenteller Quaderersatz für Platten: Verhältnis "
            "Dicke/zweitkleinste Ausdehnung; kann Originalkonturen überfüllen "
            "(Standard: 0, also deaktiviert)"
        ),
    )
    parser.add_argument(
        "--target-bed-size",
        type=float,
        default=350.0,
        metavar="MM",
        help=(
            "Modell proportional auf diese maximale X/Y-Ausdehnung skalieren; "
            "0 deaktiviert (Standard: 350 mm)"
        ),
    )
    parser.add_argument(
        "--max-triangles",
        type=int,
        default=200_000,
        metavar="N",
        help=(
            "Drucknetz manifold-erhaltend auf höchstens N Dreiecke reduzieren; "
            "0 deaktiviert (Standard: 200000)"
        ),
    )
    parser.add_argument(
        "--separate-objects",
        action="store_true",
        help=(
            "IFC-Produkte als einzeln bearbeitbare Objekte in einer 3MF-Datei "
            "exportieren; überspringt die globale Vereinigung"
        ),
    )
    parser.add_argument(
        "--step-fuse",
        action="store_true",
        help=(
            "STEP-Körper boolesch verschmelzen; bei großen IFC-Modellen sehr "
            "langsam (Standard: schneller gemeinsamer STEP-Verbund ohne Fuse)"
        ),
    )
    parser.add_argument(
        "--mesh-step",
        action="store_true",
        help=(
            "Vereinfachten, skalierten Manifold-Mesh-Workflow als facettiertes "
            "STEP exportieren statt exakter IFC-B-Rep-Geometrie"
        ),
    )
    return parser.parse_args()


def main() -> int:
    setup_logging()
    args = parse_arguments()
    ifc_path = args.input.expanduser().resolve()
    if not is_ifc_input(ifc_path):
        print(
            "Fehler: Die Eingabedatei muss auf .ifc oder .ifc.cac enden.",
            file=sys.stderr,
        )
        return 2

    step_path = (
        args.output.expanduser().resolve()
        if args.output
        else (
            (
                default_multi_object_path(ifc_path)
                if args.separate_objects
                else default_print_path(ifc_path)
            )
            if args.print_mode
            else default_step_path(ifc_path)
        )
    )

    allowed_suffixes = (
        ({".3mf"} if args.separate_objects else {".stl"})
        if args.print_mode
        else {".step", ".stp"}
    )
    if step_path.suffix.lower() not in allowed_suffixes:
        expected = (
            ".3mf"
            if args.print_mode and args.separate_objects
            else (".stl" if args.print_mode else ".step oder .stp")
        )
        print(f"Fehler: Die Ausgabe muss auf {expected} enden.", file=sys.stderr)
        return 2
    if args.surface_thickness <= 0:
        print(
            "Fehler: --surface-thickness muss größer als 0 sein.",
            file=sys.stderr,
        )
        return 2
    if args.workers < 1:
        print("Fehler: --workers muss mindestens 1 sein.", file=sys.stderr)
        return 2
    if args.min_size < 0:
        print("Fehler: --min-size darf nicht negativ sein.", file=sys.stderr)
        return 2
    if args.support_gap < 0:
        print("Fehler: --support-gap darf nicht negativ sein.", file=sys.stderr)
        return 2
    if args.min_wall_thickness < 0:
        print(
            "Fehler: --min-wall-thickness darf nicht negativ sein.",
            file=sys.stderr,
        )
        return 2
    if not 0 <= args.plate_ratio <= 1:
        print("Fehler: --plate-ratio muss zwischen 0 und 1 liegen.", file=sys.stderr)
        return 2
    if args.target_bed_size < 0:
        print("Fehler: --target-bed-size darf nicht negativ sein.", file=sys.stderr)
        return 2
    if args.max_triangles < 0:
        print("Fehler: --max-triangles darf nicht negativ sein.", file=sys.stderr)
        return 2
    if args.separate_objects and not args.print_mode:
        print(
            "Fehler: --separate-objects kann nur mit --print-mode verwendet werden.",
            file=sys.stderr,
        )
        return 2
    if args.step_fuse and args.print_mode:
        print(
            "Fehler: --step-fuse gilt nur für den STEP-Export ohne --print-mode.",
            file=sys.stderr,
        )
        return 2
    if args.mesh_step and args.print_mode:
        print(
            "Fehler: --mesh-step wird ohne --print-mode verwendet.",
            file=sys.stderr,
        )
        return 2
    if args.mesh_step and args.step_fuse:
        print(
            "Fehler: --mesh-step und --step-fuse können nicht kombiniert werden.",
            file=sys.stderr,
        )
        return 2

    try:
        if args.print_mode:
            exported, skipped, triangles = convert_ifc_to_stl(
                ifc_path,
                step_path,
                args.workers,
                args.min_size,
                args.keep_floating,
                args.support_gap,
                args.min_wall_thickness,
                args.plate_ratio,
                args.target_bed_size,
                args.max_triangles,
                args.separate_objects,
            )
            print(
                f"Fertig: {exported} IFC-Produkte mit {triangles} Dreiecken "
                f"nach '{step_path}' exportiert."
            )
            if skipped:
                print(f"{skipped} Produkte wurden ausgelassen.")
            return 0

        if args.mesh_step:
            exported, skipped, solids, triangles = convert_ifc_to_faceted_step(
                ifc_path,
                step_path,
                args.workers,
                args.min_size,
                args.keep_floating,
                args.support_gap,
                args.min_wall_thickness,
                args.plate_ratio,
                args.target_bed_size,
                args.max_triangles,
            )
            print(
                f"Fertig: {exported} IFC-Produkte als {solids} facettierte "
                f"STEP-Solids mit {triangles} Dreiecken exportiert."
            )
            if skipped:
                print(f"{skipped} Produkte wurden ausgelassen.")
            return 0

        exported, skipped, solid_count, open_shells, remaining_solids = convert_ifc_to_step(
            ifc_path, step_path, args.surface_thickness, args.step_fuse
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        return 1

    print(
        f"Fertig: {exported} IFC-Produkte mit {solid_count} Volumenkörpern "
        f"nach '{step_path}' exportiert und validiert."
    )
    if skipped:
        print(f"{skipped} Produkte konnten nicht konvertiert werden.")
    if open_shells:
        print(
            f"Hinweis: {open_shells} offene oder ungültige Flächenhüllen wurden "
            "nicht als Volumenkörper exportiert."
        )
    if remaining_solids > 1:
        print(
            f"Hinweis: Das STEP enthält ein Bauteil, aber noch "
            f"{remaining_solids} räumlich getrennte Volumenkörper. Für einen "
            "zusammenhängenden Druck müssen diese sich geometrisch berühren."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
