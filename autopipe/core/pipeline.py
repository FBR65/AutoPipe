"""
Core Pipeline Manager für AutoPipe
==================================

Zentrale Orchestrierung der gesamten LLM-Pipeline von Finetuning bis Quantisierung.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional

from datasets import Dataset

from .config_manager import PipelineConfig, ConfigManager
from ..data.processor import DatasetProcessor, DatasetValidator
from ..finetune.unsloth_trainer import run_finetuning
from ..quantize.awq_quantizer import run_quantization
from ..utils.logging import setup_logging, log_system_info

logger = logging.getLogger(__name__)


class Pipeline:
    """Hauptklasse für die AutoPipe-Pipeline."""

    def __init__(self, config: PipelineConfig):
        """
        Initialisiert die Pipeline.

        Args:
            config: Pipeline-Konfiguration
        """
        self.config = config
        self.results = {}
        self.start_time = None

        # Erstelle Arbeitsverzeichnisse
        self._setup_directories()

        # Komponenten initialisieren
        self.dataset_processor = DatasetProcessor(
            instruction_template=config.data.instruction_template
        )
        self.dataset_validator = DatasetValidator()

    def _setup_directories(self) -> None:
        """Erstellt notwendige Verzeichnisse."""
        dirs_to_create = [
            self.config.workspace_dir,
            self.config.models_dir,
            self.config.datasets_dir,
            self.config.finetune.output_dir,
            self.config.quantize.output_dir,
        ]

        for dir_path in dirs_to_create:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

    def run(self) -> Dict[str, Any]:
        """
        Führt die gesamte Pipeline aus.

        Returns:
            Dictionary mit Ergebnissen aller Schritte
        """
        self.start_time = time.time()
        logger.info("=== AutoPipe Pipeline gestartet ===")
        log_system_info(logger)

        try:
            # 1. Datensatz vorbereiten
            logger.info("Schritt 1: Datensatz-Vorbereitung")
            train_dataset, validation_dataset = self._prepare_datasets()

            # 2. Finetuning (optional)
            if self.config.run_finetuning:
                logger.info("Schritt 2: Finetuning")
                finetuning_results = self._run_finetuning(
                    train_dataset, validation_dataset
                )
                self.results["finetuning"] = finetuning_results
                model_path = finetuning_results["model_path"]
            else:
                logger.info("Schritt 2: Finetuning übersprungen")
                model_path = self.config.model.base_model_name

            # 3. Quantisierung (optional)
            if self.config.run_quantization:
                logger.info("Schritt 3: Quantisierung")
                quantization_results = self._run_quantization(model_path, train_dataset)
                self.results["quantization"] = quantization_results
            else:
                logger.info("Schritt 3: Quantisierung übersprungen")

            # Pipeline-Zusammenfassung
            self._finalize_pipeline()

            return self.results

        except Exception as e:
            logger.error(f"Pipeline-Fehler: {e}")
            raise

    def _prepare_datasets(self) -> tuple[Dataset, Optional[Dataset]]:
        """
        Bereitet Trainings- und Validierungsdatensätze vor.

        Returns:
            Tuple (train_dataset, validation_dataset)
        """
        # Datensatz laden
        if self.config.data.train_data_path:
            logger.info(f"Lade Datensatz aus Datei: {self.config.data.train_data_path}")
            dataset = self.dataset_processor.load_from_file(
                self.config.data.train_data_path
            )
        elif self.config.data.hf_dataset_name:
            logger.info(
                f"Lade Datensatz von Hugging Face: {self.config.data.hf_dataset_name}"
            )
            dataset = self.dataset_processor.load_from_huggingface(
                self.config.data.hf_dataset_name, split=self.config.data.dataset_split
            )
        else:
            raise ValueError("Keine Datenquelle konfiguriert")

        # Formatierung für Instruction-Tuning
        if "text" not in dataset.column_names:
            if (
                "instruction" in dataset.column_names
                and "response" in dataset.column_names
            ):
                logger.info("Formatiere Dataset für Instruction-Tuning")
                dataset = self.dataset_processor.format_instruction_dataset(dataset)
            else:
                raise ValueError(
                    "Dataset muss 'text' oder 'instruction'/'response' Spalten haben"
                )

        # Begrenze Anzahl Samples falls konfiguriert
        if self.config.data.max_samples and len(dataset) > self.config.data.max_samples:
            logger.info(f"Begrenze Dataset auf {self.config.data.max_samples} Samples")
            dataset = dataset.select(range(self.config.data.max_samples))

        # Validierung
        validation_report = self.dataset_validator.validate_dataset(dataset)
        self.dataset_validator.print_report(validation_report)

        if not validation_report["valid"]:
            raise ValueError("Dataset-Validierung fehlgeschlagen")

        # Train/Validation Split
        if self.config.data.validation_split > 0:
            train_dataset, validation_dataset = self.dataset_processor.split_dataset(
                dataset, self.config.data.validation_split
            )
        else:
            train_dataset = dataset
            validation_dataset = None

        self.results["data_preparation"] = {
            "train_size": len(train_dataset),
            "validation_size": len(validation_dataset) if validation_dataset else 0,
            "validation_report": validation_report,
        }

        return train_dataset, validation_dataset

    def _run_finetuning(
        self, train_dataset: Dataset, validation_dataset: Optional[Dataset]
    ) -> Dict[str, Any]:
        """
        Führt das Finetuning durch.

        Args:
            train_dataset: Trainings-Dataset
            validation_dataset: Validierungs-Dataset

        Returns:
            Finetuning-Ergebnisse
        """
        logger.info("Starte Finetuning mit Unsloth")

        results = run_finetuning(
            model_config=self.config.model,
            finetune_config=self.config.finetune,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
        )

        logger.info(
            f"Finetuning abgeschlossen. Modell gespeichert: {results['model_path']}"
        )
        return results

    def _run_quantization(
        self, model_path: str, train_dataset: Dataset
    ) -> Dict[str, Any]:
        """
        Führt die Quantisierung durch.

        Args:
            model_path: Pfad zum zu quantisierenden Modell
            train_dataset: Trainings-Dataset für Kalibrierung

        Returns:
            Quantisierungs-Ergebnisse
        """
        logger.info("Starte Quantisierung")

        # Kalibrierungsdatensatz erstellen
        if self.config.quantize.use_training_data_for_calibration:
            calibration_dataset = self.dataset_processor.create_calibration_dataset(
                train_dataset, size=self.config.quantize.calibration_dataset_size
            )
        else:
            calibration_dataset = self.dataset_processor.create_calibration_dataset(
                None,
                size=self.config.quantize.calibration_dataset_size,
                fallback_dataset=self.config.quantize.calibration_dataset_name,
                fallback_split=self.config.quantize.calibration_split,
            )

        results = run_quantization(
            quantize_config=self.config.quantize,
            model_path=model_path,
            calibration_dataset=calibration_dataset,
        )

        logger.info(
            f"Quantisierung abgeschlossen. Modell gespeichert: {results['quantized_model_path']}"
        )
        return results

    def _finalize_pipeline(self) -> None:
        """Schließt die Pipeline ab und erstellt Zusammenfassung."""
        end_time = time.time()
        duration = end_time - self.start_time

        self.results["pipeline_summary"] = {
            "start_time": self.start_time,
            "end_time": end_time,
            "duration_seconds": duration,
            "duration_formatted": f"{duration / 60:.1f} Minuten",
            "finetuning_enabled": self.config.run_finetuning,
            "quantization_enabled": self.config.run_quantization,
        }

        # Aufräumen falls konfiguriert
        if self.config.cleanup_intermediate:
            self._cleanup_intermediate_files()

        logger.info("=== Pipeline-Zusammenfassung ===")
        logger.info(f"Gesamtdauer: {duration / 60:.1f} Minuten")

        if "finetuning" in self.results:
            logger.info(
                f"Finetunetes Modell: {self.results['finetuning']['model_path']}"
            )

        if "quantization" in self.results:
            logger.info(
                f"Quantisiertes Modell: {self.results['quantization']['quantized_model_path']}"
            )

        logger.info("=== AutoPipe Pipeline abgeschlossen ===")

    def _cleanup_intermediate_files(self) -> None:
        """Räumt temporäre Dateien auf."""
        logger.info("Räume temporäre Dateien auf...")
        # Implementierung für Cleanup falls notwendig

    def save_results(self, output_path: str) -> None:
        """
        Speichert Pipeline-Ergebnisse in eine Datei.

        Args:
            output_path: Ausgabepfad für Ergebnisse
        """
        import json
        from pathlib import Path

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"Pipeline-Ergebnisse gespeichert: {output_path}")


def create_pipeline_from_config(config_path: str) -> Pipeline:
    """
    Erstellt Pipeline aus Konfigurationsdatei.

    Args:
        config_path: Pfad zur Konfigurationsdatei

    Returns:
        Pipeline-Instanz
    """
    config_manager = ConfigManager()
    config = config_manager.load_config(config_path)
    config_manager.validate_config(config)

    return Pipeline(config)


def run_pipeline_from_config(
    config_path: str, log_level: str = "INFO"
) -> Dict[str, Any]:
    """
    Führt komplette Pipeline aus Konfigurationsdatei aus.

    Args:
        config_path: Pfad zur Konfigurationsdatei
        log_level: Logging-Level

    Returns:
        Pipeline-Ergebnisse
    """
    # Logging einrichten
    setup_logging(level=log_level)

    # Pipeline erstellen und ausführen
    pipeline = create_pipeline_from_config(config_path)
    return pipeline.run()
