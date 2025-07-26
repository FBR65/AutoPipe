# AutoPipe Installation und Setup-Anleitung

## Was wurde implementiert

Das AutoPipe-System ist jetzt vollständig implementiert mit:

### ✅ Core-Komponenten
- **Pipeline Manager** (`autopipe/core/pipeline.py`) - Orchestriert die gesamte Pipeline
- **Konfigurationsmanagement** (`autopipe/core/config_manager.py`) - Zentrale Konfiguration
- **CLI Interface** (`autopipe/cli.py`) - Vollständige Kommandozeilen-Schnittstelle

### ✅ Module
- **Datensatz-Verarbeitung** (`autopipe/data/processor.py`) - Automatische Datenformatierung
- **Finetuning** (`autopipe/finetune/unsloth_trainer.py`) - Unsloth-Integration mit vLLM-Kompatibilität
- **Quantisierung** (`autopipe/quantize/awq_quantizer.py`) - AWQ/GPTQ-Support
- **Logging & Utils** (`autopipe/utils/logging.py`) - Fortschritts-Tracking und Systemmonitoring

### ✅ CLI-Befehle
- `create-config` - Erstellt Standard-Konfigurationen
- `run` - Führt komplette Pipeline aus
- `finetune` - Nur Finetuning
- `quantize` - Nur Quantisierung
- `validate` - Konfigurationsvalidierung
- `info` - Systeminformationen

## Installation

### 1. Virtual Environment aktivieren
```powershell
cd "c:\Users\frank\Documents\py_projects\dev\AutoPipe"
.venv\Scripts\activate
```

### 2. Dependencies installieren
```powershell
# Basis-Installation (bereits erledigt)
uv pip install torch transformers datasets accelerate peft trl pandas numpy pyyaml psutil

# Zusätzlich für Quantisierung (optional):
uv pip install autoawq auto-gptq

# Zusätzlich für Unsloth (optional):
uv pip install "unsloth[conda] @ git+https://github.com/unslothai/unsloth.git"
```

### 3. Installation testen
```powershell
python -m autopipe --help
python -m autopipe info
```

## Schnellstart

### 1. Konfiguration erstellen
```powershell
python -m autopipe create-config --output my_config.yaml --model "microsoft/DialoGPT-small"
```

### 2. Konfiguration anpassen
- `train_data_path` setzen oder `hf_dataset_name` verwenden
- Parameter nach Bedarf anpassen

### 3. Validieren
```powershell
python -m autopipe validate --config my_config.yaml
```

### 4. Pipeline ausführen
```powershell
python -m autopipe run --config my_config.yaml
```

## Verfügbare Beispiele

### Konfigurationsdateien
- `configs/example_config.yaml` - Vollständige Pipeline
- `configs/finetune_only.yaml` - Nur Finetuning
- `configs/quantize_only.yaml` - Nur Quantisierung
- `configs/production.yaml` - Produktionseinstellungen

### Datensätze
- `examples/sample_dataset.json` - Beispiel-Trainingsdaten
- `examples/run_example.py` - Python-API Beispiel

## Systemarchitektur

```
AutoPipe Pipeline:
1. Datensatz-Vorbereitung → 2. Finetuning (Unsloth) → 3. Quantisierung (AWQ/GPTQ)
                                                    ↓
                                           vLLM-kompatibles Modell
```

### vLLM-Kompatibilität
- **Finetuning**: `load_in_4bit = False` (kritisch!)
- **Output**: Merged 16-Bit/bfloat16 Modell
- **Quantisierung**: AWQ/GPTQ für 4-Bit Inferenz

## Nächste Schritte

### Sofort nutzbar
1. CLI-Befehle für alle Hauptfunktionen
2. Beispielkonfigurationen und -daten
3. Vollständige Validierung und Fehlerbehandlung

### Für Produktionseinsatz
1. **Unsloth installieren**:
   ```powershell
   uv pip install "unsloth[conda] @ git+https://github.com/unslothai/unsloth.git"
   ```

2. **Quantisierung-Support**:
   ```powershell
   uv pip install autoawq auto-gptq
   ```

3. **GPU-Setup** für Training/Quantisierung

### Erweiterte Features (Future)
- Web-Interface mit Streamlit
- Multi-GPU-Support
- Docker-Container
- Automatische Hyperparameter-Optimierung

## Support und Dokumentation

- **README.md** - Vollständige Dokumentation
- **Beispielskripte** in `examples/`
- **CLI-Hilfe**: `python -m autopipe [command] --help`
- **Systeminformationen**: `python -m autopipe info`

Das System ist jetzt vollständig funktionsfähig und bereit für den Einsatz!
