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
        self.results: Dict[str, Any] = {}

        # Logging setup
        setup_logging(config.log_level)
        log_system_info(logger)

    def _create_directories(self) -> None:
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
            logger.debug(f"Verzeichnis erstellt/existiert: {dir_path}")

    def run(self) -> Dict[str, Any]:
        """
        Führt die gesamte Pipeline aus.

        Returns:
            Ergebnisse der Pipeline-Ausführung
        """
        start_time = time.time()
        logger.info("Pipeline gestartet")

        try:
            # Verzeichnisse erstellen
            self._create_directories()

            # Daten verarbeiten
            train_dataset, validation_dataset = self._prepare_data()

            # Finetuning (falls aktiviert)
            if self.config.run_finetuning:
                finetuning_results = self._run_finetuning(
                    train_dataset, validation_dataset
                )
                self.results["finetuning"] = finetuning_results
            else:
                logger.info("Finetuning übersprungen (run_finetuning=False)")
                self.results["finetuning"] = {"skipped": True}

            # Quantisierung (falls aktiviert)
            if self.config.run_quantization:
                model_path = (
                    self.results["finetuning"]["model_path"]
                    if self.config.run_finetuning
                    else self.config.model.base_model_name
                )
                quantization_results = self._run_quantization(model_path, train_dataset)
                self.results["quantization"] = quantization_results
            else:
                logger.info("Quantisierung übersprungen (run_quantization=False)")
                self.results["quantization"] = {"skipped": True}

            # Pipeline-Zusammenfassung
            end_time = time.time()
            duration = end_time - start_time

            self.results["pipeline"] = {
                "status": "completed",
                "duration_seconds": duration,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

            logger.info(f"Pipeline erfolgreich abgeschlossen in {duration:.2f}s")
            return self.results

        except Exception as e:
            logger.error(f"Pipeline-Fehler: {str(e)}", exc_info=True)
            self.results["pipeline"] = {
                "status": "failed",
                "error": str(e),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            raise

    def _prepare_data(self) -> tuple[Dataset, Optional[Dataset]]:
        """
        Bereitet die Datensätze vor.

        Returns:
            Training- und Validationsdatensätze
        """
        logger.info("Datensatz-Vorbereitung gestartet")

        processor = DatasetProcessor(
            instruction_template=self.config.data.instruction_template
        )
        validator = DatasetValidator()

        # Daten laden basierend auf Konfiguration
        if self.config.data.hf_dataset_name:
            # Hugging Face Dataset
            logger.info(
                f"Lade Hugging Face Dataset: {self.config.data.hf_dataset_name}"
            )
            dataset = processor.load_from_huggingface(
                dataset_name=self.config.data.hf_dataset_name,
                split=self.config.data.dataset_split,
            )

            # Max samples anwenden nach dem Laden
            if (
                self.config.data.max_samples
                and len(dataset) > self.config.data.max_samples
            ):
                logger.info(
                    f"Begrenze Dataset auf {self.config.data.max_samples} Beispiele"
                )
                import random

                indices = random.sample(
                    range(len(dataset)), self.config.data.max_samples
                )
                dataset = dataset.select(indices)
        elif self.config.data.train_data_path:
            # Lokale Datei
            logger.info(f"Lade lokale Datei: {self.config.data.train_data_path}")
            dataset = processor.load_from_file(self.config.data.train_data_path)
        else:
            raise ValueError("Weder hf_dataset_name noch train_data_path angegeben")

        # Automatische Dataset-Transformation für SFTTrainer
        if self.config.data.hf_dataset_name:
            logger.info("Transformiere Dataset zu SFTTrainer-kompatiblem Format")
            dataset = self._transform_to_text_format(
                dataset
            )  # Dataset aufteilen in Training/Validation
        if self.config.data.validation_split > 0:
            train_dataset, validation_dataset = processor.split_dataset(
                dataset, validation_split=self.config.data.validation_split
            )
        else:
            train_dataset = dataset
            validation_dataset = None

        # Daten validieren
        validator.validate_dataset(train_dataset)
        if validation_dataset:
            validator.validate_dataset(validation_dataset)

        logger.info(
            f"Datensätze vorbereitet: {len(train_dataset)} Training, "
            f"{len(validation_dataset) if validation_dataset else 0} Validation"
        )

        return train_dataset, validation_dataset

    def _transform_to_text_format(self, dataset):
        """
        Generische Dataset-Transformation zu text-Format für SFTTrainer.
        Erkennt automatisch verschiedene Dataset-Strukturen.

        Args:
            dataset: Beliebiges Dataset

        Returns:
            Dataset mit text-Feldern
        """

        def transform_example(example):
            """Transformiert ein Dataset-Beispiel zu text-Format"""

            # Fall 1: Dataset hat bereits 'text' Feld
            if "text" in example and example["text"]:
                return {"text": str(example["text"])}

            # Fall 2: Instruction-Response Format
            if "instruction" in example and "response" in example:
                instruction = str(example["instruction"]).strip()
                response = str(example["response"]).strip()
                if instruction and response:
                    formatted_text = (
                        f"<|im_start|>user\n{instruction}<|im_end|>\n"
                        f"<|im_start|>assistant\n{response}<|im_end|>"
                    )
                    return {"text": formatted_text}

            # Fall 3: Question-Answer Format
            if "question" in example and "answer" in example:
                question = str(example["question"]).strip()
                answer = str(example["answer"]).strip()
                if question and answer:
                    formatted_text = (
                        f"<|im_start|>user\n{question}<|im_end|>\n"
                        f"<|im_start|>assistant\n{answer}<|im_end|>"
                    )
                    return {"text": formatted_text}

            # Fall 4: Input-Output Format
            if "input" in example and "output" in example:
                input_text = str(example["input"]).strip()
                output_text = str(example["output"]).strip()
                if input_text and output_text:
                    formatted_text = (
                        f"<|im_start|>user\n{input_text}<|im_end|>\n"
                        f"<|im_start|>assistant\n{output_text}<|im_end|>"
                    )
                    return {"text": formatted_text}

            # Fall 5: OpenLegalData-spezifisch (tatbestand, gründe, entscheidungsgründe)
            if any(
                field in example
                for field in ["tatbestand", "gründe", "entscheidungsgründe"]
            ):
                legal_texts = []

                for field_name, field_label in [
                    ("tatbestand", "Tatbestand"),
                    ("gründe", "Gründe"),
                    ("entscheidungsgründe", "Entscheidungsgründe"),
                ]:
                    if field_name in example and example[field_name]:
                        field_text = (
                            " ".join(example[field_name])
                            if isinstance(example[field_name], list)
                            else str(example[field_name])
                        )
                        if field_text.strip():
                            legal_texts.append(f"{field_label}: {field_text.strip()}")

                if legal_texts:
                    combined_text = " ".join(legal_texts)
                    if len(combined_text) > 100:
                        sentences = combined_text.split(". ")
                        if len(sentences) >= 4:
                            mid_point = len(sentences) // 2
                            instruction = ". ".join(sentences[:mid_point]) + "."
                            response = ". ".join(sentences[mid_point:])

                            formatted_text = (
                                f"<|im_start|>user\nAnalysieren Sie diesen Rechtsfall: {instruction}<|im_end|>\n"
                                f"<|im_start|>assistant\n{response}<|im_end|>"
                            )
                            return {"text": formatted_text}
                        else:
                            formatted_text = (
                                f"<|im_start|>user\nErklären Sie diesen Rechtsfall:<|im_end|>\n"
                                f"<|im_start|>assistant\n{combined_text}<|im_end|>"
                            )
                            return {"text": formatted_text}

            # Fall 6: Automatische Erkennung von Text-Feldern
            text_fields = []
            for key, value in example.items():
                if isinstance(value, (str, list)) and value:
                    # Prüfe auf typische Text-Feld-Namen
                    if any(
                        word in key.lower()
                        for word in [
                            "text",
                            "content",
                            "document",
                            "description",
                            "message",
                            "comment",
                            "article",
                            "paragraph",
                        ]
                    ):
                        text_content = (
                            " ".join(value) if isinstance(value, list) else str(value)
                        )
                        if len(text_content.strip()) > 20:
                            text_fields.append((key, text_content.strip()))

            # Verwende die ersten beiden Text-Felder als Instruction-Response
            if len(text_fields) >= 2:
                instruction = text_fields[0][1]
                response = text_fields[1][1]
                formatted_text = (
                    f"<|im_start|>user\n{instruction}<|im_end|>\n"
                    f"<|im_start|>assistant\n{response}<|im_end|>"
                )
                return {"text": formatted_text}
            elif len(text_fields) == 1:
                # Ein Text-Feld: Teile in Instruction/Response
                text_content = text_fields[0][1]
                if len(text_content) > 100:
                    sentences = text_content.split(". ")
                    if len(sentences) >= 2:
                        mid_point = len(sentences) // 2
                        instruction = ". ".join(sentences[:mid_point]) + "."
                        response = ". ".join(sentences[mid_point:])

                        formatted_text = (
                            f"<|im_start|>user\nFortsetzen Sie: {instruction}<|im_end|>\n"
                            f"<|im_start|>assistant\n{response}<|im_end|>"
                        )
                        return {"text": formatted_text}

            # Fallback: Verwende alle String-Werte
            all_text = []
            for value in example.values():
                if isinstance(value, str) and len(value.strip()) > 10:
                    all_text.append(value.strip())
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, str) and len(item.strip()) > 10:
                            all_text.append(item.strip())

            if all_text:
                combined_text = " ".join(all_text[:3])  # Maximal 3 Felder
                if len(combined_text) > 50:
                    return {"text": combined_text}

            # Letzter Fallback: leerer Text
            return {"text": ""}

        # Transformiere das Dataset
        logger.info("Analysiere Dataset-Struktur und transformiere zu text-Format...")
        transformed_dataset = dataset.map(transform_example)

        # Filtere leere Texte
        transformed_dataset = transformed_dataset.filter(lambda x: len(x["text"]) > 50)

        logger.info(
            f"Dataset transformiert: {len(transformed_dataset)} gültige Text-Samples"
        )
        return transformed_dataset

    def _run_finetuning(
        self, train_dataset: Dataset, validation_dataset: Optional[Dataset]
    ) -> Dict[str, Any]:
        """
        Führt das Finetuning durch.

        Args:
            train_dataset: Training-Datensatz
            validation_dataset: Validation-Datensatz (optional)

        Returns:
            Finetuning-Ergebnisse
        """
        logger.info("Starte Finetuning mit TRL (Windows-kompatibel)")

        # TRL-basiertes Finetuning verwenden
        from ..finetune import AutoPipeFineTuner

        finetuner = AutoPipeFineTuner(
            model_name=self.config.model.base_model_name,
            output_dir=self.config.finetune.output_dir,
            quantization=self.config.model.load_in_4bit,  # Korrigiert: load_in_4bit direkt verwenden
        )

        # Dataset aus harshildarji/openlegaldata verwenden falls konfiguriert
        if (
            hasattr(self.config.data, "hf_dataset_name")
            and self.config.data.hf_dataset_name == "harshildarji/openlegaldata"
        ):
            logger.info("Verwende bereits geladenes OpenLegalData Dataset...")
            dataset = train_dataset  # Bereits korrekt geladen und verarbeitet
        else:
            dataset = train_dataset

        # Finetuning ausführen
        finetuner.finetune(
            dataset=dataset,
            epochs=self.config.finetune.num_train_epochs,
            learning_rate=self.config.finetune.learning_rate,
            max_seq_length=self.config.model.model_max_length,
        )

        # Ergebnisse
        model_path = Path(self.config.finetune.output_dir) / "final_model"
        results = {
            "model_path": str(model_path),
            "training_completed": True,
            "framework": "TRL",
            "epochs_completed": self.config.finetune.num_train_epochs,
        }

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
            train_dataset: Training-Datensatz für Kalibrierung

        Returns:
            Quantisierungs-Ergebnisse
        """
        logger.info(f"Starte Quantisierung: {self.config.quantize.quantization_method}")

        results = run_quantization(
            model_path=model_path,
            quantize_config=self.config.quantize,
            calibration_dataset=train_dataset,
        )

        logger.info(
            f"Quantisierung abgeschlossen. Modell gespeichert: {results['quantized_model_path']}"
        )
        return results


def create_pipeline_from_config(config_path: str) -> Pipeline:
    """
    Erstellt eine Pipeline aus einer Konfigurationsdatei.

    Args:
        config_path: Pfad zur Konfigurationsdatei

    Returns:
        Initialisierte Pipeline
    """
    config_manager = ConfigManager()
    config = config_manager.load_config(config_path)
    return Pipeline(config)


def run_pipeline_from_config(config_path: str) -> Dict[str, Any]:
    """
    Führt eine Pipeline aus einer Konfigurationsdatei aus.

    Args:
        config_path: Pfad zur Konfigurationsdatei

    Returns:
        Pipeline-Ergebnisse
    """
    pipeline = create_pipeline_from_config(config_path)
    return pipeline.run()
