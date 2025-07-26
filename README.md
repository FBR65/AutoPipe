# AutoPipe - Automatisierte LLM-Pipeline für vLLM

## Überblick

AutoPipe ist ein automatisiertes System für das End-to-End Finetuning, die Quantisierung und Bereitstellung von Large Language Models (LLMs) mit starkem Fokus auf vLLM-Kompatibilität.

Das System bietet eine vollständig automatisierte Pipeline, die:

1. **Datensätze automatisch vorbereitet** (aus Rohdaten oder Hugging Face)
2. **Finetuning mit Unsloth** durchführt (`load_in_4bit = False` für vLLM-Kompatibilität)
3. **AWQ/GPTQ-Quantisierung** für effiziente Inferenz
4. **vLLM-kompatible Modelle** ausgibt

## Hauptmerkmale

- ✅ **Vollautomatisiert**: Komplette Pipeline von Daten bis zum fertigen Modell
- ✅ **vLLM-kompatibel**: Spezielle Konfiguration für optimale vLLM-Unterstützung
- ✅ **Unsloth-Integration**: Effizientes Finetuning ohne 4-Bit-Quantisierung
- ✅ **AWQ/GPTQ-Quantisierung**: 4-Bit-Quantisierung für Produktionsumgebungen
- ✅ **CLI und Python-API**: Flexible Nutzung über Kommandozeile oder Code
- ✅ **Konfigurierbar**: YAML/JSON-basierte Konfiguration
- ✅ **Monitoring**: Detailliertes Logging und Progress-Tracking

## Installation

### Basis-Installation

```powershell
# Python-Umgebung aktivieren
.venv\Scripts\activate

# AutoPipe installieren (aus dem Projektverzeichnis)
uv pip install -e .
```

### Erweiterte Installation

```powershell
# Mit Quantisierung-Support
uv pip install -e ".[quantization]"

# Mit Unsloth-Support
uv pip install -e ".[unsloth]"

# Vollständige Installation
uv pip install -e ".[all]"
```

### Manuelle Installation von Spezial-Paketen

```powershell
# Unsloth (empfohlen via conda)
uv pip install "unsloth[conda] @ git+https://github.com/unslothai/unsloth.git"

# AutoAWQ für Quantisierung
uv pip install autoawq

# AutoGPTQ für alternative Quantisierung
uv pip install auto-gptq
```

## Schnellstart

### 1. Standard-Konfiguration erstellen

```powershell
python -m autopipe create-config --output config.yaml --model "microsoft/DialoGPT-medium"
```

### 2. Konfiguration anpassen

Bearbeiten Sie `config.yaml` nach Ihren Anforderungen:

```yaml
model:
  base_model_name: "microsoft/DialoGPT-medium"
  model_max_length: 2048
  load_in_4bit: false  # Wichtig für vLLM!
  dtype: "bfloat16"

data:
  train_data_path: "./data/training_data.json"
  # oder
  hf_dataset_name: "OpenAssistant/oasst1"
  dataset_split: "train"
  validation_split: 0.1
  max_samples: 1000

finetune:
  output_dir: "./models/finetuned"
  num_train_epochs: 3
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  lora_r: 16
  lora_alpha: 32

quantize:
  quantization_method: "awq"
  output_dir: "./models/quantized"
  calibration_dataset_size: 512

run_finetuning: true
run_quantization: true
```

### 3. Pipeline ausführen

```powershell
python -m autopipe run --config config.yaml
```

## CLI-Befehle

### Vollständige Pipeline

```powershell
# Pipeline aus Konfiguration ausführen
python -m autopipe run --config config.yaml --save-results results.json
```

### Nur Finetuning

```powershell
# Mit lokalen Daten
python -m autopipe finetune --model "microsoft/DialoGPT-medium" --data "./data/training.json" --output-dir "./models/finetuned" --epochs 3

# Mit Hugging Face Dataset
python -m autopipe finetune --model "microsoft/DialoGPT-medium" --hf-dataset "OpenAssistant/oasst1" --output-dir "./models/finetuned"
```

### Nur Quantisierung

```powershell
# AWQ-Quantisierung
python -m autopipe quantize --model-path "./models/finetuned" --method awq --output-dir "./models/quantized"

# GPTQ-Quantisierung mit benutzerdefinierten Kalibrierungsdaten
python -m autopipe quantize --model-path "./models/finetuned" --method gptq --calibration-data "./data/calibration.json"
```

### Hilfsfunktionen

```powershell
# Konfiguration validieren
python -m autopipe validate --config config.yaml

# Systeminformationen anzeigen
python -m autopipe info
```

## Datenformate

### Instruction-Tuning Format

```json
[
  {
    "instruction": "Erkläre die Relativitätstheorie",
    "response": "Die Relativitätstheorie von Einstein..."
  },
  {
    "instruction": "Was ist Machine Learning?",
    "input": "Bitte einfach erklären",
    "response": "Machine Learning ist..."
  }
]
```

### Text-Format (wird automatisch formatiert)

```json
[
  {
    "text": "### Instruction:\nErkläre die Relativitätstheorie\n\n### Response:\nDie Relativitätstheorie..."
  }
]
```

## Python-API

```python
from autopipe import Pipeline, ConfigManager

# Konfiguration erstellen
config_manager = ConfigManager()
config = config_manager.create_default_config()

# Anpassungen
config.model.base_model_name = "microsoft/DialoGPT-medium"
config.data.hf_dataset_name = "OpenAssistant/oasst1"

# Pipeline ausführen
pipeline = Pipeline(config)
results = pipeline.run()

print(f"Finetunetes Modell: {results['finetuning']['model_path']}")
print(f"Quantisiertes Modell: {results['quantization']['quantized_model_path']}")
```

## vLLM-Integration

Das System ist speziell für vLLM optimiert:

### 1. Finetuning-Kompatibilität

- `load_in_4bit = False` während des Trainings
- Merged Model Export in 16-Bit/bfloat16
- Kompatible LoRA-Konfiguration

### 2. Quantisierte Modelle mit vLLM laden

```python
from vllm import LLM

# AWQ-quantisiertes Modell
llm = LLM(
    model="./models/quantized",
    quantization="awq",
    dtype="auto"
)

# Inferenz
outputs = llm.generate(["Erkläre Machine Learning"], sampling_params=SamplingParams(max_tokens=100))
```

## Verzeichnisstruktur

```
autopipe/
├── core/               # Kern-Pipeline und Konfiguration
│   ├── pipeline.py     # Hauptpipeline-Manager
│   └── config_manager.py # Konfigurationsverwaltung
├── data/               # Datensatz-Verarbeitung
│   └── processor.py    # Dataset-Loader und -Formatter
├── finetune/           # Finetuning mit Unsloth
│   └── unsloth_trainer.py
├── quantize/           # AWQ/GPTQ-Quantisierung
│   └── awq_quantizer.py
├── utils/              # Hilfsfunktionen
│   └── logging.py      # Logging und Monitoring
├── cli.py              # Command Line Interface
└── __main__.py         # CLI Entry Point
```

## Konfigurationsoptionen

### Modell-Konfiguration

- `base_model_name`: Hugging Face Modellname oder lokaler Pfad
- `model_max_length`: Maximale Sequenzlänge
- `load_in_4bit`: **Immer `false` für vLLM-Kompatibilität**
- `dtype`: Datentyp (`"bfloat16"` oder `"float16"`)

### Finetuning-Konfiguration

- `num_train_epochs`: Anzahl Trainingsepochen
- `per_device_train_batch_size`: Batch-Größe pro GPU
- `gradient_accumulation_steps`: Gradient-Akkumulation
- `learning_rate`: Lernrate
- `lora_r`, `lora_alpha`, `lora_dropout`: LoRA-Parameter

### Quantisierungs-Konfiguration

- `quantization_method`: `"awq"` oder `"gptq"`
- `calibration_dataset_size`: Größe des Kalibrierungsdatensatzes
- `use_training_data_for_calibration`: Training-Daten für Kalibrierung nutzen

## GPU-Anforderungen

### Mindestanforderungen

- **Finetuning**: 8-16 GB VRAM (abhängig von Modellgröße)
- **Quantisierung**: 4-8 GB VRAM
- **CUDA-kompatible GPU** (RTX 3080/4080 oder besser empfohlen)

### Optimierung

- Batch-Größe reduzieren bei wenig VRAM
- Gradient-Checkpointing aktiviert (automatisch)
- Mixed Precision Training (bfloat16/float16)

## Fehlerbehebung

### Häufige Probleme

1. **Unsloth Import-Fehler**
   ```powershell
   uv pip install "unsloth[conda] @ git+https://github.com/unslothai/unsloth.git"
   ```

2. **AutoAWQ/GPTQ Installation**
   ```powershell
   uv pip install autoawq auto-gptq
   ```

3. **CUDA-Probleme**
   - PyTorch-CUDA-Version prüfen: `python -c "import torch; print(torch.version.cuda)"`
   - Entsprechende PyTorch-Version installieren

4. **Speicher-Probleme**
   - Batch-Größe reduzieren
   - `max_samples` in der Konfiguration setzen

### Debug-Logging

```powershell
python -m autopipe run --config config.yaml --log-level DEBUG
```

## Roadmap

- [ ] **Web-Interface** mit Streamlit/Gradio
- [ ] **Docker-Container** für einfache Bereitstellung
- [ ] **Multi-GPU-Training** Support
- [ ] **Weitere Quantisierungsformate** (GGUF, etc.)
- [ ] **Automatische Hyperparameter-Optimierung**
- [ ] **Model-Evaluation-Pipeline**

## Lizenz

GNU Affero General Public License v3.0 (AGPL-3.0)

## Beitrag

Beiträge sind willkommen! Bitte erstellen Sie Issues oder Pull Requests auf GitHub.

## Support

Bei Fragen oder Problemen erstellen Sie bitte ein GitHub Issue mit:
- Systemkonfiguration (`python -m autopipe info`)
- Fehlermeldungen und Logs
- Verwendete Konfiguration
