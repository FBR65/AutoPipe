"""
Datensatz-Vorbereitung und -Verwaltung für AutoPipe
==================================================

Automatisierte Erstellung und Formatierung von Datensätzen für Finetuning.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple
import pandas as pd
from datasets import Dataset, load_dataset, DatasetDict
import random

logger = logging.getLogger(__name__)


class DatasetProcessor:
    """Verarbeitet und formatiert Datensätze für das Finetuning."""

    def __init__(
        self,
        instruction_template: str = "### Instruction:\n{instruction}\n\n### Response:\n{response}",
    ):
        """
        Initialisiert den DatasetProcessor.

        Args:
            instruction_template: Template für die Formatierung von Instruction-Response-Paaren
        """
        self.instruction_template = instruction_template

    def load_from_file(
        self, file_path: Union[str, Path], format: str = "auto"
    ) -> Dataset:
        """
        Lädt Datensatz aus einer Datei.

        Args:
            file_path: Pfad zur Datensatz-Datei
            format: Dateiformat ("auto", "json", "jsonl", "csv", "txt")

        Returns:
            Hugging Face Dataset
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Datensatz-Datei nicht gefunden: {file_path}")

        if format == "auto":
            format = file_path.suffix.lower().lstrip(".")

        logger.info(f"Lade Datensatz aus {file_path} (Format: {format})")

        if format == "json":
            data = self._load_json(file_path)
        elif format == "jsonl":
            data = self._load_jsonl(file_path)
        elif format == "csv":
            data = self._load_csv(file_path)
        elif format == "txt":
            data = self._load_txt(file_path)
        else:
            raise ValueError(f"Nicht unterstütztes Format: {format}")

        return Dataset.from_list(data)

    def load_from_huggingface(
        self, dataset_name: str, split: str = "train", **kwargs
    ) -> Dataset:
        """
        Lädt Datensatz von Hugging Face Hub.

        Args:
            dataset_name: Name des HF-Datensatzes
            split: Datensatz-Split
            **kwargs: Zusätzliche Parameter für load_dataset

        Returns:
            Hugging Face Dataset
        """
        logger.info(f"Lade Datensatz von Hugging Face: {dataset_name} (Split: {split})")

        dataset = load_dataset(dataset_name, split=split, **kwargs)

        if isinstance(dataset, DatasetDict):
            raise ValueError(
                "Mehrere Splits gefunden. Bitte spezifischen Split angeben."
            )

        return dataset

    def format_instruction_dataset(
        self,
        dataset: Dataset,
        instruction_column: str = "instruction",
        response_column: str = "response",
        input_column: Optional[str] = None,
    ) -> Dataset:
        """
        Formatiert Dataset für Instruction-Tuning.

        Args:
            dataset: Eingabe-Dataset
            instruction_column: Name der Instruction-Spalte
            response_column: Name der Response-Spalte
            input_column: Name der optionalen Input-Spalte

        Returns:
            Formatierter Dataset
        """
        logger.info("Formatiere Dataset für Instruction-Tuning")

        def format_example(example):
            instruction = example[instruction_column]
            response = example[response_column]

            # Füge Input hinzu, falls vorhanden
            if input_column and input_column in example and example[input_column]:
                instruction = f"{instruction}\n\nInput: {example[input_column]}"

            formatted_text = self.instruction_template.format(
                instruction=instruction, response=response
            )

            return {"text": formatted_text}

        formatted_dataset = dataset.map(
            format_example, remove_columns=dataset.column_names
        )

        logger.info(f"Dataset formatiert: {len(formatted_dataset)} Beispiele")
        return formatted_dataset

    def create_calibration_dataset(
        self,
        training_dataset: Dataset,
        size: int = 512,
        fallback_dataset: str = "wikitext",
        fallback_split: str = "test",
    ) -> Dataset:
        """
        Erstellt Kalibrierungsdatensatz für Quantisierung.

        Args:
            training_dataset: Trainings-Dataset (wird bevorzugt)
            size: Größe des Kalibrierungsdatensatzes
            fallback_dataset: Fallback-Dataset von Hugging Face
            fallback_split: Fallback-Split

        Returns:
            Kalibrierungsdatensatz
        """
        logger.info(f"Erstelle Kalibrierungsdatensatz (Größe: {size})")

        # Versuche zuerst, Untermenge des Trainings-Datasets zu verwenden
        if training_dataset and len(training_dataset) >= size:
            logger.info("Verwende Untermenge des Trainings-Datasets für Kalibrierung")
            indices = random.sample(range(len(training_dataset)), size)
            calibration_dataset = training_dataset.select(indices)
        else:
            # Fallback auf Standard-Dataset
            logger.info(f"Verwende Fallback-Dataset: {fallback_dataset}")
            try:
                fallback = load_dataset(fallback_dataset, split=fallback_split)
                if len(fallback) >= size:
                    indices = random.sample(range(len(fallback)), size)
                    calibration_dataset = fallback.select(indices)
                else:
                    calibration_dataset = fallback
            except Exception as e:
                logger.error(f"Fehler beim Laden des Fallback-Datasets: {e}")
                raise

        logger.info(
            f"Kalibrierungsdatensatz erstellt: {len(calibration_dataset)} Beispiele"
        )
        return calibration_dataset

    def split_dataset(
        self, dataset: Dataset, validation_split: float = 0.1
    ) -> Tuple[Dataset, Dataset]:
        """
        Teilt Dataset in Training und Validierung auf.

        Args:
            dataset: Eingabe-Dataset
            validation_split: Anteil für Validierung (0.0 - 1.0)

        Returns:
            Tuple (train_dataset, validation_dataset)
        """
        if validation_split <= 0 or validation_split >= 1:
            raise ValueError("validation_split muss zwischen 0 und 1 liegen")

        logger.info(f"Teile Dataset auf: {validation_split * 100:.1f}% für Validierung")

        dataset_dict = dataset.train_test_split(
            test_size=validation_split, shuffle=True
        )
        train_dataset = dataset_dict["train"]
        val_dataset = dataset_dict["test"]

        logger.info(
            f"Training: {len(train_dataset)} Beispiele, Validierung: {len(val_dataset)} Beispiele"
        )

        return train_dataset, val_dataset

    def save_dataset(
        self, dataset: Dataset, output_path: Union[str, Path], format: str = "json"
    ) -> None:
        """
        Speichert Dataset in eine Datei.

        Args:
            dataset: Zu speichernder Dataset
            output_path: Ausgabepfad
            format: Ausgabeformat ("json", "jsonl", "csv")
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Speichere Dataset nach {output_path} (Format: {format})")

        if format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(dataset.to_list(), f, indent=2, ensure_ascii=False)
        elif format == "jsonl":
            with open(output_path, "w", encoding="utf-8") as f:
                for example in dataset:
                    f.write(json.dumps(example, ensure_ascii=False) + "\n")
        elif format == "csv":
            df = pd.DataFrame(dataset.to_list())
            df.to_csv(output_path, index=False, encoding="utf-8")
        else:
            raise ValueError(f"Nicht unterstütztes Format: {format}")

    def _load_json(self, file_path: Path) -> List[Dict[str, Any]]:
        """Lädt JSON-Datei."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            return [data]
        elif isinstance(data, list):
            return data
        else:
            raise ValueError("JSON muss Dictionary oder Liste von Dictionaries sein")

    def _load_jsonl(self, file_path: Path) -> List[Dict[str, Any]]:
        """Lädt JSONL-Datei."""
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data

    def _load_csv(self, file_path: Path) -> List[Dict[str, Any]]:
        """Lädt CSV-Datei."""
        df = pd.read_csv(file_path, encoding="utf-8")
        return df.to_dict(orient="records")

    def _load_txt(self, file_path: Path) -> List[Dict[str, Any]]:
        """
        Lädt TXT-Datei.
        Jede Zeile wird als separate Instruction behandelt.
        """
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if line:
                    data.append(
                        {
                            "instruction": line,
                            "response": f"Response für Instruction {i + 1}",  # Placeholder
                            "text": line,
                        }
                    )
        return data


class DatasetValidator:
    """Validiert Datensätze vor dem Training."""

    def __init__(self):
        self.required_columns = {"text"}
        self.recommended_columns = {"instruction", "response"}

    def validate_dataset(self, dataset: Dataset) -> Dict[str, Any]:
        """
        Validiert einen Dataset.

        Args:
            dataset: Zu validierender Dataset

        Returns:
            Validierungsreport
        """
        report = {"valid": True, "warnings": [], "errors": [], "stats": {}}

        # Größe prüfen
        dataset_size = len(dataset)
        report["stats"]["size"] = dataset_size

        if dataset_size == 0:
            report["errors"].append("Dataset ist leer")
            report["valid"] = False
        elif dataset_size < 10:
            report["warnings"].append(f"Dataset sehr klein: {dataset_size} Beispiele")

        # Spalten prüfen
        columns = set(dataset.column_names)
        report["stats"]["columns"] = list(columns)

        missing_required = self.required_columns - columns
        if missing_required:
            report["errors"].append(
                f"Fehlende erforderliche Spalten: {missing_required}"
            )
            report["valid"] = False

        missing_recommended = self.recommended_columns - columns
        if missing_recommended:
            report["warnings"].append(
                f"Fehlende empfohlene Spalten: {missing_recommended}"
            )

        # Text-Längen prüfen
        if "text" in columns:
            text_lengths = [len(example["text"]) for example in dataset]
            report["stats"]["text_length_stats"] = {
                "min": min(text_lengths),
                "max": max(text_lengths),
                "mean": sum(text_lengths) / len(text_lengths),
            }

            # Warnung bei sehr kurzen oder langen Texten
            if min(text_lengths) < 10:
                report["warnings"].append("Sehr kurze Texte gefunden")
            if max(text_lengths) > 4096:
                report["warnings"].append("Sehr lange Texte gefunden (>4096 Zeichen)")

        # Duplikate prüfen
        if "text" in columns:
            texts = [example["text"] for example in dataset]
            unique_texts = set(texts)
            duplicates = len(texts) - len(unique_texts)
            report["stats"]["duplicates"] = duplicates

            if duplicates > 0:
                report["warnings"].append(f"{duplicates} Duplikate gefunden")

        return report

    def print_report(self, report: Dict[str, Any]) -> None:
        """
        Druckt Validierungsreport.

        Args:
            report: Validierungsreport
        """
        print("\n=== Dataset-Validierung ===")
        print(f"Status: {'✓ Gültig' if report['valid'] else '✗ Ungültig'}")

        print("\nStatistiken:")
        for key, value in report["stats"].items():
            print(f"  {key}: {value}")

        if report["warnings"]:
            print("\nWarnungen:")
            for warning in report["warnings"]:
                print(f"  ⚠ {warning}")

        if report["errors"]:
            print("\nFehler:")
            for error in report["errors"]:
                print(f"  ✗ {error}")

        print("========================\n")
