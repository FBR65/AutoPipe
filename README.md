# AutoPipe - Automatisierte LLM-Pipeline mit universeller Dataset-Unterstützung

## Überblick

AutoPipe ist eine moderne, vollständig automatisierte Pipeline für Large Language Model (LLM) Finetuning und Quantisierung mit besonderem Fokus auf **universelle Dataset-Kompatibilität** und **vLLM-Integration**.

**Kern-Features:**
- 🚀 **Universelle Dataset-Transformation**: Automatische Erkennung und Konvertierung beliebiger Dataset-Strukturen
- ⚡ **Moderne ML-Stack**: PyTorch 2.7.1, TRL 0.19.1, vLLM LLM-Compressor 0.6.0
- 🎯 **Ein-Befehl-Pipeline**: `python -m autopipe run --config config.yaml`
- 🛠️ **Windows-optimiert**: Vollständig getestet auf Windows mit CUDA

## Hauptmerkmale

- ✅ **Universelle Dataset-Unterstützung**: Funktioniert mit beliebigen Hugging Face Datasets automatisch
- ✅ **Moderne TRL-Integration**: Windows-kompatibles Fine-tuning mit TRL 0.19.1
- ✅ **vLLM LLM-Compressor**: Moderne AWQ-Quantisierung (AutoAWQ-Nachfolger)
- ✅ **Automatische Format-Erkennung**: 6+ verschiedene Dataset-Strukturen automatisch erkannt
- ✅ **CLI-First Design**: Einfache Konfiguration über YAML-Dateien
- ✅ **Robuste Fehlerbehandlung**: Umfassendes Logging und Debugging
- ✅ **Production-Ready**: Getestet mit Qwen2.5, OpenLegalData und anderen

## Installation

### Schnell-Installation (Empfohlen)

```powershell
# 1. Python venv aktivieren
.venv\Scripts\activate

# 2. Moderne ML-Stack installieren
uv pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 torchaudio==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
uv pip install transformers==4.54.0 datasets==3.6.0 accelerate==1.9.0
uv pip install peft==0.14.0 trl==0.19.1
uv pip install llmcompressor==0.6.0 numpy==1.26.4
uv pip install pandas pyyaml psutil hf-xet

# 3. AutoPipe installieren
uv pip install -e .
```

### System-Anforderungen

- **Python**: 3.10+
- **GPU**: CUDA 11.8+ kompatible GPU (RTX 4060/4080+ empfohlen)
- **VRAM**: Minimum 8GB (für 0.5B-7B Modelle)
- **Betriebssystem**: Windows 10/11 (vollständig getestet)

## Schnellstart

### 1. Beispiel-Konfiguration erstellen

AutoPipe enthält bereits eine vollständige `config.yaml` für Qwen2.5-0.5B + OpenLegalData:

```yaml
# config.yaml - Bereits funktionsbereit!
model:
  base_model_name: "Qwen/Qwen2.5-0.5B"
  model_max_length: 2048
  load_in_4bit: false
  dtype: "float16"
  trust_remote_code: true

data:
  hf_dataset_name: "harshildarji/openlegaldata"
  dataset_split: "main"
  validation_split: 0.1
  max_samples: 2000

finetune:
  output_dir: "./models/qwen2.5-0.5b-legal-finetuned"
  num_train_epochs: 3
  learning_rate: 0.00005
  lora_r: 32
  lora_alpha: 64

quantize:
  quantization_method: "llm-compressor-awq"
  output_dir: "./models/qwen2.5-0.5b-legal-awq"

run_finetuning: true
run_quantization: true
```

### 2. Pipeline starten

```powershell
python -m autopipe run --config config.yaml
```

**Das war's!** AutoPipe erkennt automatisch die Dataset-Struktur und startet das Training.

## Universelle Dataset-Unterstützung

AutoPipe's **Killer-Feature** ist die automatische Erkennung und Transformation beliebiger Dataset-Formate:

### Automatisch unterstützte Formate

1. **Text-Felder**: `text`, `content`, `message`
2. **Instruction-Response**: `instruction` + `response` 
3. **Question-Answer**: `question` + `answer`
4. **Input-Output**: `input` + `output`
5. **OpenLegalData**: `tatbestand`, `gründe`, `entscheidungsgründe`
6. **Automatische Erkennung**: Beliebige Text-Felder

### Beispiel-Datasets (alle automatisch unterstützt)

```yaml
# OpenLegalData (Deutsches Recht)
data:
  hf_dataset_name: "harshildarji/openlegaldata"
  dataset_split: "main"

# OpenAssistant (Instruction-Response)
data:
  hf_dataset_name: "OpenAssistant/oasst1"
  dataset_split: "train"

# Beliebiges Custom Dataset
data:
  hf_dataset_name: "your-username/your-dataset"
  dataset_split: "train"
```

**Einfach Dataset-Namen ändern - AutoPipe erkennt das Format automatisch!**

## Technische Details

### Moderne ML-Stack

- **PyTorch 2.7.1**: Neueste Version mit RMSNorm-Unterstützung für Qwen2.5
- **TRL 0.19.1**: Windows-kompatibles Fine-tuning ohne Unsloth-Abhängigkeit
- **vLLM LLM-Compressor 0.6.0**: Nachfolger von AutoAWQ für moderne Quantisierung
- **Transformers 4.54.0**: Aktuelle HuggingFace Transformers
- **NumPy 1.26.4**: Stabile Version (2.x bricht LLM-Compressor!)

### Architektur

```text
AutoPipe Pipeline:
├── Dataset Loader → Universelle Format-Erkennung
├── Data Processor → Automatische Text-Transformation  
├── Fine-Tuner → TRL SFTTrainer mit LoRA
├── Quantizer → vLLM LLM-Compressor AWQ
└── Export → vLLM-kompatible Modelle
```

### Unterstützte Modelle

- **Qwen2.5** (0.5B - 72B): Kompatibel
- **Llama 3/3.1** (alle Größen): Kompatibel  
- **Mistral** (7B+): Unterstützt
- **Gemma** (2B+): Funktional
- **Beliebige HuggingFace-Modelle**: Meist kompatibel

## Python-API

```python
from autopipe import Pipeline, ConfigManager

# Standard-Konfiguration laden
config = ConfigManager.load_config("config.yaml")

# Pipeline erstellen und ausführen
pipeline = Pipeline(config)
results = pipeline.run()

print(f"✅ Modell trainiert: {results.finetuning.model_path}")
print(f"✅ AWQ quantisiert: {results.quantization.quantized_path}")
```

## vLLM-Integration

Fertige Modelle direkt in vLLM laden:

```python
from vllm import LLM, SamplingParams

# AWQ-quantisiertes Modell laden
llm = LLM(
    model="./models/qwen2.5-0.5b-legal-awq",
    quantization="awq",
    dtype="auto"
)

# Inferenz
prompts = ["Analysiere diesen Rechtsfall: ..."]
outputs = llm.generate(prompts, SamplingParams(max_tokens=512))
```

## Fehlerbehebung

### Häufige Probleme

1. **CUDA-Speicher-Fehler**
   - `max_samples` in config.yaml reduzieren
   - `per_device_train_batch_size` verkleinern

2. **Dataset-Format nicht erkannt**
   - AutoPipe zeigt verfügbare Felder im Log
   - Manuell `text_column` in config.yaml setzen

3. **Mixed Precision Probleme**
   - AutoPipe verwendet Float32 für Stabilität
   - Bei Problemen `dtype: "float32"` setzen

### Debug-Logging

```powershell
python -m autopipe run --config config.yaml --log-level DEBUG
```

## Lizenz

GNU Affero General Public License v3.0 (AGPL-3.0)