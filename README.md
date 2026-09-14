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

### Empfohlener Standardbefehl

> **Empfehlung für fehleranfällige IFC-Modelle:** Der voxelbasierte
> **Hüllkörpermodus ist die sicherste Variante für den 3D-Druck.** Er ist
> deutlich toleranter gegenüber offenen Flächen, fehlerhaften Verbindungen,
> kleinen Spalten und nicht-manifold Geometrie als die direkte Mesh- oder
> STEP-Konvertierung.

Wenn die Eingabedatei `model.ifc` heißt, kann dieser Befehl direkt kopiert und
in PowerShell ausgeführt werden:

```powershell
ifc-converter model.ifc model_huelle.3mf --print-mode --envelope --voxel-size 0.4 --envelope-closing 0.8 --min-wall-thickness 1.2 --target-bed-size 350
```

Für einen anderen Dateinamen müssen nur `model.ifc` und bei Bedarf
`model_huelle.3mf` ersetzt werden.

Durch `python -m pip install -e .` wird der Konsolenbefehl `ifc-converter`
installiert. Alternativ funktionieren weiterhin:

```powershell
python -m ifc_converter --help
python .\ifc_converter.py --help
```

### Vereinfachtes STEP

Empfohlen für große Modelle:

```powershell
ifc-converter model.ifc model.step `
  --mesh-step `
  --target-bed-size 350 `
  --min-wall-thickness 1.2 `
  --max-triangles 30000
```

### Exaktes STEP

```powershell
ifc-converter model.ifc model.step
```

### Vereinigtes STL für den 3D-Druck

```powershell
ifc-converter model.ifc model.stl `
  --print-mode `
  --target-bed-size 350 `
  --min-wall-thickness 1.2 `
  --max-triangles 0
```

### Voxelbasierter Hüllkörper – empfohlen für problematische Modelle

Dieser Modus legt ein gemeinsames, wasserdichtes Volumenraster über die
ursprünglich tessellierte IFC-Geometrie. Er umgeht die fehleranfällige direkte
Vereinigung der einzelnen IFC-Flächen und ist daher die robusteste Exportart
für Modelle mit fehlenden Flächen, kleinen Lücken oder ungültigen Kanten:

```powershell
ifc-converter model.ifc model_huelle.3mf `
  --print-mode `
  --envelope `
  --voxel-size 0.4 `
  --envelope-closing 0.8 `
  --target-bed-size 350 `
  --min-wall-thickness 1.2
```

Als Ausgabe sind STL und 3MF möglich. Die Hülle ist immer ein einziges Objekt.
Kleinere Voxel erhalten mehr Details, erhöhen aber Laufzeit und Speicherbedarf.
Da die Geometrie gerastert wird, können Details verschwinden, die kleiner als
die gewählte Voxelgröße sind. Für ein Druckbett bis 350 mm ist `0.4 mm` ein
sinnvoller und robuster Ausgangswert.

### Mehrere einzeln bearbeitbare Objekte als 3MF

```powershell
ifc-converter model.ifc model.3mf `
  --print-mode `
  --separate-objects `
  --target-bed-size 350 `
  --min-wall-thickness 1.2
```

Alle Optionen:

```powershell
ifc-converter --help
```

### Argumente

| Argument | Funktion |
|---|---|
| `input` | IFC-Eingabedatei (`.ifc` oder lesbare `.ifc.cac`). |
| `output` | Optionale Ausgabedatei. Die Endung richtet sich nach dem Exportmodus. |
| `--mesh-step` | Erzeugt ein vereinfachtes, facettiertes STEP statt des exakten B-Rep-STEP. |
| `--print-mode` | Aktiviert den schnellen Mesh-Workflow für STL oder 3MF. |
| `--separate-objects` | Exportiert IFC-Produkte als einzeln bearbeitbare Objekte in eine 3MF-Datei. Nur mit `--print-mode`. |
| `--envelope` | Erzeugt mit `--print-mode` einen gemeinsamen, wasserdichten Voxel-Hüllkörper als STL oder 3MF. Nicht mit `--separate-objects` kombinierbar. |
| `--voxel-size MM` | Auflösung des Hüllkörperrasters. Kleinere Werte erhalten mehr Details und benötigen mehr Speicher. Standard: `0.4`. |
| `--envelope-closing MM` | Schließt kleine Spalten in der Hülle bis ungefähr zu diesem Maß. Standard: `0.8`; mit `0` deaktivieren. |
| `--target-bed-size MM` | Skaliert das Modell proportional auf maximal diese X/Y-Ausdehnung. Standard: `350`. Mit `0` deaktivieren. |
| `--min-wall-thickness MM` | Dicke für offene Flächen und nach dem Skalieren zu dünne planare Bauteile. Die 2D-Außenkontur bleibt erhalten. Standard: `1.0`. |
| `--max-triangles N` | Reduziert das Drucknetz auf höchstens diese Dreiecksanzahl. Standard: `0` (keine Reduktion). |
| `--workers N` | Anzahl paralleler Worker für die IFC-Tessellierung. Standard: verfügbare CPU-Kerne minus eins. |
| `--min-size MM` | Lässt Produkte aus, deren größte Ausdehnung kleiner als dieser Wert ist. Standard: `0`. |
| `--support-gap MM` | Maximaler Abstand, der bei der Standprüfung noch als Verbindung gilt. Standard: `0.5`. |
| `--keep-floating` | Behält schwebende Teile; dies ist jetzt das verlustarme Standardverhalten. |
| `--remove-floating` | Entfernt vermeintlich schwebende Teile anhand einer Bounding-Box-Prüfung. Kann auch gewollte IFC-Bauteile entfernen. |
| `--surface-thickness MM` | Dicke für offene planare Flächen im exakten STEP-Modus. Standard: `2.0`. |
| `--step-fuse` | Versucht alle exakten STEP-Körper boolesch zu verschmelzen. Kann bei großen Modellen sehr lange dauern. |
| `--plate-ratio RATIO` | Experimenteller Quaderersatz für plattenartige Geometrie. Standard: `0` (deaktiviert). |

Die wichtigsten Modusoptionen sind:

- ohne Modusoption: exaktes STEP,
- `--mesh-step`: vereinfachtes STEP,
- `--print-mode`: vereinigtes STL,
- `--print-mode --envelope`: ein voxelbasierter Hüllkörper als STL oder 3MF,
- `--print-mode --separate-objects`: Mehrkörper-3MF.

Im Mehrkörper-3MF bleiben die relativen X/Y/Z-Positionen der IFC-Produkte
erhalten. Sie werden als auswählbare Komponenten eines gemeinsamen
`IFC_Assembly`-Build-Objekts gespeichert. Dadurch behandelt Bambu Studio die
positionierten Teile als zusammengehöriges Modell statt als unabhängige,
schwebende Druckobjekte.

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
