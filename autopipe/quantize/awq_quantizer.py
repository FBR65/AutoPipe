"""
Quantisierung-Modul für AutoPipe
===============================

Automatisierte AWQ/GPTQ-Quantisierung für vLLM-Kompatibilität.
"""

import logging
import torch
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import asdict

from datasets import Dataset
from transformers import AutoTokenizer

from ..core.config_manager import QuantizeConfig
from ..utils.logging import ProgressTracker, log_gpu_memory

logger = logging.getLogger(__name__)


class AWQQuantizer:
    """Quantisierung mit AutoAWQ."""

    def __init__(self, quantize_config: QuantizeConfig):
        """
        Initialisiert den AWQ-Quantizer.

        Args:
            quantize_config: Quantisierungs-Konfiguration
        """
        self.config = quantize_config
        self.model = None
        self.tokenizer = None

        # AutoAWQ Import (wird beim ersten Gebrauch importiert)
        self._autoawq_imported = False
        self._AWQConfig = None
        self._AutoAWQForCausalLM = None

    def _import_autoawq(self):
        """Importiert AutoAWQ lazy."""
        if not self._autoawq_imported:
            try:
                from awq import AutoAWQForCausalLM
                from awq.models.auto import AWQConfig

                self._AutoAWQForCausalLM = AutoAWQForCausalLM
                self._AWQConfig = AWQConfig
                self._autoawq_imported = True
                logger.info("AutoAWQ erfolgreich importiert")
            except ImportError as e:
                logger.error(f"AutoAWQ konnte nicht importiert werden: {e}")
                logger.error("Installieren Sie AutoAWQ mit: pip install autoawq")
                raise

    def load_model(self, model_path: str) -> None:
        """
        Lädt das zu quantisierende Modell.

        Args:
            model_path: Pfad zum finetuneten Modell
        """
        self._import_autoawq()

        logger.info(f"Lade Modell für Quantisierung: {model_path}")
        log_gpu_memory(logger)

        # Tokenizer laden
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # Modell für AWQ laden
        self.model = self._AutoAWQForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
        )

        logger.info("Modell für Quantisierung geladen")
        log_gpu_memory(logger)

    def prepare_calibration_data(self, calibration_dataset: Dataset) -> List[str]:
        """
        Bereitet Kalibrierungsdaten vor.

        Args:
            calibration_dataset: Kalibrierungs-Dataset

        Returns:
            Liste von Text-Strings für Kalibrierung
        """
        logger.info(
            f"Bereite Kalibrierungsdaten vor: {len(calibration_dataset)} Beispiele"
        )

        # Begrenzte Anzahl für Kalibrierung
        size = min(len(calibration_dataset), self.config.calibration_dataset_size)

        calibration_texts = []
        for i in range(size):
            example = calibration_dataset[i]

            # Versuche verschiedene Text-Felder
            text = None
            for field in ["text", "input", "prompt", "instruction"]:
                if field in example and example[field]:
                    text = example[field]
                    break

            if text:
                # Begrenzen auf vernünftige Länge
                if len(text) > 2048:
                    text = text[:2048]
                calibration_texts.append(text)

        logger.info(f"Kalibrierungsdaten vorbereitet: {len(calibration_texts)} Texte")
        return calibration_texts

    def quantize_model(self, calibration_dataset: Dataset) -> None:
        """
        Führt AWQ-Quantisierung durch.

        Args:
            calibration_dataset: Kalibrierungs-Dataset
        """
        if self.model is None:
            raise ValueError("Modell muss zuerst geladen werden")

        logger.info("Starte AWQ-Quantisierung")
        log_gpu_memory(logger)

        # Kalibrierungsdaten vorbereiten
        calibration_texts = self.prepare_calibration_data(calibration_dataset)

        # AWQ-Konfiguration
        quant_config = self._AWQConfig(
            zero_point=True, q_group_size=128, w_bit=4, version="GEMM"
        )

        # Quantisierung durchführen
        progress = ProgressTracker(len(calibration_texts), "AWQ-Quantisierung", logger)

        try:
            self.model.quantize(
                self.tokenizer, quant_config=quant_config, calib_data=calibration_texts
            )
            progress.finish("AWQ-Quantisierung abgeschlossen")

        except Exception as e:
            logger.error(f"Fehler bei AWQ-Quantisierung: {e}")
            raise

        log_gpu_memory(logger)

    def save_quantized_model(self, output_path: Optional[str] = None) -> str:
        """
        Speichert das quantisierte Modell.

        Args:
            output_path: Ausgabepfad (Standard: config.output_dir)

        Returns:
            Pfad zum gespeicherten Modell
        """
        if self.model is None:
            raise ValueError("Modell muss zuerst quantisiert werden")

        if output_path is None:
            output_path = self.config.output_dir

        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Speichere quantisiertes Modell nach {output_path}")

        # Modell und Tokenizer speichern
        self.model.save_quantized(str(output_path))
        self.tokenizer.save_pretrained(str(output_path))

        logger.info(f"Quantisiertes Modell gespeichert: {output_path}")
        return str(output_path)

    def cleanup(self) -> None:
        """Räumt GPU-Speicher auf."""
        if self.model is not None:
            del self.model
            self.model = None

        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("GPU-Speicher aufgeräumt")


class GPTQQuantizer:
    """Alternative GPTQ-Quantisierung."""

    def __init__(self, quantize_config: QuantizeConfig):
        """
        Initialisiert den GPTQ-Quantizer.

        Args:
            quantize_config: Quantisierungs-Konfiguration
        """
        self.config = quantize_config
        self.model = None
        self.tokenizer = None

        # AutoGPTQ Import (wird beim ersten Gebrauch importiert)
        self._autogptq_imported = False
        self._AutoGPTQForCausalLM = None
        self._BaseQuantizeConfig = None

    def _import_autogptq(self):
        """Importiert AutoGPTQ lazy."""
        if not self._autogptq_imported:
            try:
                from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

                self._AutoGPTQForCausalLM = AutoGPTQForCausalLM
                self._BaseQuantizeConfig = BaseQuantizeConfig
                self._autogptq_imported = True
                logger.info("AutoGPTQ erfolgreich importiert")
            except ImportError as e:
                logger.error(f"AutoGPTQ konnte nicht importiert werden: {e}")
                logger.error("Installieren Sie AutoGPTQ mit: pip install auto-gptq")
                raise

    def load_model(self, model_path: str) -> None:
        """
        Lädt das zu quantisierende Modell.

        Args:
            model_path: Pfad zum finetuneten Modell
        """
        self._import_autogptq()

        logger.info(f"Lade Modell für GPTQ-Quantisierung: {model_path}")
        log_gpu_memory(logger)

        # Tokenizer laden
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # GPTQ-Konfiguration
        quantize_config = self._BaseQuantizeConfig(
            bits=4,
            group_size=128,
            damp_percent=0.1,
            desc_act=False,
        )

        # Modell für GPTQ laden
        self.model = self._AutoGPTQForCausalLM.from_pretrained(
            model_path,
            quantize_config=quantize_config,
            device_map="auto",
            torch_dtype=torch.float16,
        )

        logger.info("Modell für GPTQ-Quantisierung geladen")
        log_gpu_memory(logger)

    def quantize_model(self, calibration_dataset: Dataset) -> None:
        """
        Führt GPTQ-Quantisierung durch.

        Args:
            calibration_dataset: Kalibrierungs-Dataset
        """
        if self.model is None:
            raise ValueError("Modell muss zuerst geladen werden")

        logger.info("Starte GPTQ-Quantisierung")

        # Kalibrierungsdaten vorbereiten
        calibration_texts = []
        size = min(len(calibration_dataset), self.config.calibration_dataset_size)

        for i in range(size):
            example = calibration_dataset[i]
            text = example.get("text", "")
            if text and len(text) > 10:
                calibration_texts.append(text)

        # GPTQ-Quantisierung
        try:
            self.model.quantize(calibration_texts)
            logger.info("GPTQ-Quantisierung abgeschlossen")
        except Exception as e:
            logger.error(f"Fehler bei GPTQ-Quantisierung: {e}")
            raise

    def save_quantized_model(self, output_path: Optional[str] = None) -> str:
        """
        Speichert das quantisierte Modell.

        Args:
            output_path: Ausgabepfad

        Returns:
            Pfad zum gespeicherten Modell
        """
        if output_path is None:
            output_path = self.config.output_dir

        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Speichere GPTQ-quantisiertes Modell nach {output_path}")

        self.model.save_quantized(str(output_path))
        self.tokenizer.save_pretrained(str(output_path))

        logger.info(f"GPTQ-Modell gespeichert: {output_path}")
        return str(output_path)

    def cleanup(self) -> None:
        """Räumt GPU-Speicher auf."""
        if self.model is not None:
            del self.model
            self.model = None

        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_quantization(
    quantize_config: QuantizeConfig, model_path: str, calibration_dataset: Dataset
) -> Dict[str, Any]:
    """
    Führt komplette Quantisierung durch.

    Args:
        quantize_config: Quantisierungs-Konfiguration
        model_path: Pfad zum finetuneten Modell
        calibration_dataset: Kalibrierungs-Dataset

    Returns:
        Dictionary mit Ergebnissen
    """
    # Wähle Quantisierungs-Methode
    if quantize_config.quantization_method.lower() == "awq":
        quantizer = AWQQuantizer(quantize_config)
    elif quantize_config.quantization_method.lower() == "gptq":
        quantizer = GPTQQuantizer(quantize_config)
    else:
        raise ValueError(
            f"Unbekannte Quantisierungs-Methode: {quantize_config.quantization_method}"
        )

    try:
        # Modell laden
        quantizer.load_model(model_path)

        # Quantisierung durchführen
        quantizer.quantize_model(calibration_dataset)

        # Quantisiertes Modell speichern
        output_path = quantizer.save_quantized_model()

        results = {
            "quantized_model_path": output_path,
            "quantization_method": quantize_config.quantization_method,
            "calibration_size": len(calibration_dataset),
            "config": asdict(quantize_config),
        }

        logger.info("Quantisierung erfolgreich abgeschlossen")
        return results

    except Exception as e:
        logger.error(f"Fehler bei Quantisierung: {e}")
        raise
    finally:
        # Cleanup
        quantizer.cleanup()
