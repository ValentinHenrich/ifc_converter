# IFC to STEP / STL / 3MF Compiler

Konvertiert `.ifc`- und lesbare `.ifc.cac`-Dateien nach STEP, STL oder 3MF.

## Installation

Voraussetzung: 64-Bit Python 3.10 oder neuer.

```powershell
cd C:\Pfad\zum\ifc_to_stp_compiler
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Falls PowerShell die Aktivierung blockiert:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Anwendung

Vor der Verwendung die Umgebung aktivieren:

```powershell
.\.venv\Scripts\Activate.ps1
```

Durch `python -m pip install -e .` wird der Konsolenbefehl `ifc-convert`
installiert. Alternativ funktionieren weiterhin:

```powershell
python -m ifc_converter --help
python .\ifc_to_stp_compiler.py --help
```

### Vereinfachtes STEP

Empfohlen für große Modelle:

```powershell
ifc-convert model.ifc model.step `
  --mesh-step `
  --target-bed-size 350 `
  --min-wall-thickness 1.2 `
  --max-triangles 30000
```

### Exaktes STEP

```powershell
ifc-convert model.ifc model.step
```

### Vereinigtes STL für den 3D-Druck

```powershell
ifc-convert model.ifc model.stl `
  --print-mode `
  --target-bed-size 350 `
  --min-wall-thickness 1.2 `
  --max-triangles 200000
```

### Mehrere einzeln bearbeitbare Objekte als 3MF

```powershell
ifc-convert model.ifc model.3mf `
  --print-mode `
  --separate-objects `
  --target-bed-size 350 `
  --min-wall-thickness 1.2
```

Alle Optionen:

```powershell
ifc-convert --help
```

### Argumente

| Argument | Funktion |
|---|---|
| `input` | IFC-Eingabedatei (`.ifc` oder lesbare `.ifc.cac`). |
| `output` | Optionale Ausgabedatei. Die Endung richtet sich nach dem Exportmodus. |
| `--mesh-step` | Erzeugt ein vereinfachtes, facettiertes STEP statt des exakten B-Rep-STEP. |
| `--print-mode` | Aktiviert den schnellen Mesh-Workflow für STL oder 3MF. |
| `--separate-objects` | Exportiert IFC-Produkte als einzeln bearbeitbare Objekte in eine 3MF-Datei. Nur mit `--print-mode`. |
| `--target-bed-size MM` | Skaliert das Modell proportional auf maximal diese X/Y-Ausdehnung. Standard: `350`. Mit `0` deaktivieren. |
| `--min-wall-thickness MM` | Mindestdicke für dünne und offene Flächen im Mesh-Workflow. Standard: `1.0`. |
| `--max-triangles N` | Reduziert das Drucknetz auf höchstens diese Dreiecksanzahl. Standard: `200000`. Mit `0` deaktivieren. |
| `--workers N` | Anzahl paralleler Worker für die IFC-Tessellierung. Standard: verfügbare CPU-Kerne minus eins. |
| `--min-size MM` | Lässt Produkte aus, deren größte Ausdehnung kleiner als dieser Wert ist. Standard: `0`. |
| `--support-gap MM` | Maximaler Abstand, der bei der Standprüfung noch als Verbindung gilt. Standard: `0.5`. |
| `--keep-floating` | Behält schwebende, nicht mit der Grundgeometrie verbundene Teile. |
| `--surface-thickness MM` | Dicke für offene planare Flächen im exakten STEP-Modus. Standard: `2.0`. |
| `--step-fuse` | Versucht alle exakten STEP-Körper boolesch zu verschmelzen. Kann bei großen Modellen sehr lange dauern. |
| `--plate-ratio RATIO` | Experimenteller Quaderersatz für plattenartige Geometrie. Standard: `0` (deaktiviert). |

Die wichtigsten Modusoptionen sind:

- ohne Modusoption: exaktes STEP,
- `--mesh-step`: vereinfachtes STEP,
- `--print-mode`: vereinigtes STL,
- `--print-mode --separate-objects`: Mehrkörper-3MF.

## Löschung

Virtuelle Umgebung verlassen:

```powershell
deactivate
```

Nur die installierte virtuelle Umgebung löschen:

```powershell
Remove-Item -LiteralPath .\.venv -Recurse -Force
```

Das Projekt besteht aus:

```text
ifc_converter/          Python-Paket
ifc_to_stp_compiler.py  kompatibler direkter Einstiegspunkt
pyproject.toml          Installation und Konsolenbefehl
requirements.txt        Abhängigkeitsliste
README.md               Kurzanleitung
```

Zum vollständigen Entfernen kann der gesamte Projektordner nach Sicherung
benötigter IFC-, STEP-, STL- oder 3MF-Dateien gelöscht werden. Die generierten
Modelldateien gehören nicht zum Programm.

