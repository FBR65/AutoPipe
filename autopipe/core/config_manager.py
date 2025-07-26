"""
Configuration Manager für AutoPipe
==================================

Zentrale Verwaltung aller Konfigurationsparameter für die Pipeline.
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Konfiguration für Modell-Parameter."""

    base_model_name: str
    model_max_length: int = 2048
    load_in_4bit: bool = False
    dtype: str = "bfloat16"  # "float16" oder "bfloat16"
    trust_remote_code: bool = False  # Für spezielle Modelle wie Qwen


@dataclass
class FinetuneConfig:
    """Konfiguration für Finetuning-Parameter."""

    output_dir: str
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 10
    warmup_ratio: float = 0.1
    learning_rate: float = 2e-4
    fp16: bool = False
    bf16: bool = True
    logging_steps: int = 1
    logging_strategy: str = "steps"
    optim: str = "adamw_8bit"
    weight_decay: float = 0.01
    lr_scheduler_type: str = "linear"
    seed: int = 42

    # Evaluation
    evaluation_strategy: str = "no"
    eval_steps: int = 100
    save_strategy: str = "steps"
    save_steps: int = 200
    save_total_limit: int = 3

    # Memory optimization
    gradient_checkpointing: bool = True
    dataloader_pin_memory: bool = True
    remove_unused_columns: bool = False
    report_to: list = None

    # LoRA-spezifische Parameter
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: list = None


@dataclass
class DataConfig:
    """Konfiguration für Datensatz-Parameter."""

    train_data_path: Optional[str] = None
    hf_dataset_name: Optional[str] = None
    dataset_split: str = "train"
    validation_split: float = 0.1
    max_samples: Optional[int] = None
    text_column: str = "text"
    max_length: int = 2048
    truncation: bool = True
    padding: str = "max_length"
    instruction_template: str = (
        "### Instruction:\n{instruction}\n\n### Response:\n{response}"
    )


@dataclass
class QuantizeConfig:
    """Konfiguration für Quantisierung."""

    quantization_method: str = "awq"  # "awq" oder "gptq"
    output_dir: str = ""
    calibration_dataset_size: int = 512
    calibration_sequence_length: int = 2048
    use_training_data_for_calibration: bool = True
    calibration_dataset_name: str = "wikitext"
    calibration_split: str = "test"
    w_bit: int = 4
    q_group_size: int = 128
    zero_point: bool = True
    batch_size: int = 1
    device_map: str = "auto"


@dataclass
class PipelineConfig:
    """Hauptkonfiguration für die gesamte Pipeline."""

    model: ModelConfig
    finetune: FinetuneConfig
    data: DataConfig
    quantize: QuantizeConfig

    # Pipeline-Steuerung
    run_finetuning: bool = True
    run_quantization: bool = True
    cleanup_intermediate: bool = False

    # Pfade
    workspace_dir: str = "./workspace"
    models_dir: str = "./models"
    datasets_dir: str = "./datasets"

    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = None

    # Optional sections (können None sein)
    legal_training: Optional[dict] = None
    hardware: Optional[dict] = None


class ConfigManager:
    """Manager für Konfigurationsdateien und -parameter."""

    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """
        Initialisiert den ConfigManager.

        Args:
            config_path: Pfad zur Konfigurationsdatei
        """
        self.config_path = Path(config_path) if config_path else None
        self.config: Optional[PipelineConfig] = None

    def load_config(self, config_path: Union[str, Path]) -> PipelineConfig:
        """
        Lädt Konfiguration aus einer YAML- oder JSON-Datei.

        Args:
            config_path: Pfad zur Konfigurationsdatei

        Returns:
            PipelineConfig-Objekt
        """
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(
                f"Konfigurationsdatei nicht gefunden: {config_path}"
            )

        with open(config_path, "r", encoding="utf-8") as f:
            if config_path.suffix.lower() in [".yaml", ".yml"]:
                data = yaml.safe_load(f)
            elif config_path.suffix.lower() == ".json":
                data = json.load(f)
            else:
                raise ValueError(
                    f"Nicht unterstütztes Konfigurationsformat: {config_path.suffix}"
                )

        # Konvertiere zu PipelineConfig
        self.config = self._dict_to_config(data)
        self.config_path = config_path

        logger.info(f"Konfiguration geladen von: {config_path}")
        return self.config

    def save_config(
        self, config: PipelineConfig, output_path: Union[str, Path]
    ) -> None:
        """
        Speichert Konfiguration in eine Datei.

        Args:
            config: PipelineConfig-Objekt
            output_path: Ausgabepfad
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = asdict(config)

        with open(output_path, "w", encoding="utf-8") as f:
            if output_path.suffix.lower() in [".yaml", ".yml"]:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
            elif output_path.suffix.lower() == ".json":
                json.dump(data, f, indent=2, ensure_ascii=False)
            else:
                raise ValueError(f"Nicht unterstütztes Format: {output_path.suffix}")

        logger.info(f"Konfiguration gespeichert: {output_path}")

    def create_default_config(self) -> PipelineConfig:
        """
        Erstellt eine Standard-Konfiguration.

        Returns:
            Standard-PipelineConfig
        """
        model_config = ModelConfig(base_model_name="microsoft/DialoGPT-medium")

        finetune_config = FinetuneConfig(
            output_dir="./models/finetuned",
            lora_target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        )

        data_config = DataConfig()

        quantize_config = QuantizeConfig(output_dir="./models/quantized")

        self.config = PipelineConfig(
            model=model_config,
            finetune=finetune_config,
            data=data_config,
            quantize=quantize_config,
        )

        return self.config

    def _dict_to_config(self, data: Dict[str, Any]) -> PipelineConfig:
        """
        Konvertiert Dictionary zu PipelineConfig.

        Args:
            data: Konfigurationsdaten als Dictionary

        Returns:
            PipelineConfig-Objekt
        """
        model_config = ModelConfig(**data.get("model", {}))

        finetune_data = data.get("finetune", {})
        finetune_config = FinetuneConfig(**finetune_data)

        data_config = DataConfig(**data.get("data", {}))
        quantize_config = QuantizeConfig(**data.get("quantize", {}))

        # Entferne verschachtelte Konfigurationen für Pipeline-Level
        pipeline_data = {
            k: v
            for k, v in data.items()
            if k not in ["model", "finetune", "data", "quantize"]
        }

        return PipelineConfig(
            model=model_config,
            finetune=finetune_config,
            data=data_config,
            quantize=quantize_config,
            **pipeline_data,
        )

    def update_config(self, **kwargs) -> None:
        """
        Aktualisiert die aktuelle Konfiguration.

        Args:
            **kwargs: Zu aktualisierende Parameter
        """
        if not self.config:
            raise ValueError("Keine Konfiguration geladen")

        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                logger.warning(f"Unbekannter Konfigurationsparameter: {key}")

    def get_config(self) -> PipelineConfig:
        """
        Gibt die aktuelle Konfiguration zurück.

        Returns:
            Aktuelle PipelineConfig
        """
        if not self.config:
            raise ValueError("Keine Konfiguration geladen")
        return self.config

    def validate_config(self, config: Optional[PipelineConfig] = None) -> bool:
        """
        Validiert die Konfiguration.

        Args:
            config: Zu validierende Konfiguration (Standard: aktuelle)

        Returns:
            True wenn gültig
        """
        config = config or self.config
        if not config:
            raise ValueError("Keine Konfiguration zum Validieren")

        # Basis-Validierungen
        if not config.model.base_model_name:
            raise ValueError("base_model_name ist erforderlich")

        if config.run_finetuning and not config.finetune.output_dir:
            raise ValueError("output_dir für Finetuning ist erforderlich")

        if config.run_quantization and not config.quantize.output_dir:
            raise ValueError("output_dir für Quantisierung ist erforderlich")

        # Datenquelle-Validierung
        if not config.data.train_data_path and not config.data.hf_dataset_name:
            raise ValueError(
                "Entweder train_data_path oder hf_dataset_name muss angegeben werden"
            )

        return True
