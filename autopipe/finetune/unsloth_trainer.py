"""
Finetuning-Modul mit Unsloth für AutoPipe
=========================================

Automatisiertes Finetuning von LLMs mit Unsloth (load_in_4bit = False).
"""

import logging
import torch
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from dataclasses import asdict

from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer

from ..core.config_manager import ModelConfig, FinetuneConfig
from ..utils.logging import ProgressTracker, log_gpu_memory

logger = logging.getLogger(__name__)


class UnslothFinetune:
    """Finetuning-Manager mit Unsloth."""

    def __init__(self, model_config: ModelConfig, finetune_config: FinetuneConfig):
        """
        Initialisiert den Finetuning-Manager.

        Args:
            model_config: Modell-Konfiguration
            finetune_config: Finetuning-Konfiguration
        """
        self.model_config = model_config
        self.finetune_config = finetune_config
        self.model = None
        self.tokenizer = None

        # Unsloth Import (wird beim ersten Gebrauch importiert)
        self._unsloth_imported = False
        self._FastLanguageModel = None

    def _import_unsloth(self):
        """Importiert Unsloth lazy."""
        if not self._unsloth_imported:
            try:
                from unsloth import FastLanguageModel

                self._FastLanguageModel = FastLanguageModel
                self._unsloth_imported = True
                logger.info("Unsloth erfolgreich importiert")
            except ImportError as e:
                logger.error(f"Unsloth konnte nicht importiert werden: {e}")
                logger.error("Installieren Sie Unsloth mit: pip install unsloth[conda]")
                raise

    def load_model(self) -> Tuple[Any, Any]:
        """
        Lädt Modell und Tokenizer mit Unsloth.

        Returns:
            Tuple (model, tokenizer)
        """
        self._import_unsloth()

        logger.info(f"Lade Modell: {self.model_config.base_model_name}")
        log_gpu_memory(logger)

        # Bestimme dtype
        dtype = None
        if self.model_config.dtype == "bfloat16":
            if torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
                logger.info("Verwende bfloat16 dtype")
            else:
                dtype = torch.float16
                logger.warning("bfloat16 nicht unterstützt, verwende float16")
        elif self.model_config.dtype == "float16":
            dtype = torch.float16
            logger.info("Verwende float16 dtype")

        # Lade Modell mit Unsloth (WICHTIG: load_in_4bit = False)
        self.model, self.tokenizer = self._FastLanguageModel.from_pretrained(
            model_name=self.model_config.base_model_name,
            max_seq_length=self.model_config.model_max_length,
            dtype=dtype,
            load_in_4bit=False,  # Kritisch für vLLM-Kompatibilität!
        )

        logger.info("Modell und Tokenizer geladen")
        log_gpu_memory(logger)

        return self.model, self.tokenizer

    def setup_peft_model(self) -> Any:
        """
        Richtet LoRA-Adapter für das Modell ein.

        Returns:
            PEFT-Modell
        """
        if self.model is None:
            raise ValueError("Modell muss zuerst geladen werden")

        logger.info("Richte LoRA-Adapter ein")

        # Standard LoRA-Target-Module falls nicht angegeben
        target_modules = self.finetune_config.lora_target_modules
        if target_modules is None:
            target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]

        self.model = self._FastLanguageModel.get_peft_model(
            self.model,
            r=self.finetune_config.lora_r,
            target_modules=target_modules,
            lora_alpha=self.finetune_config.lora_alpha,
            lora_dropout=self.finetune_config.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",  # Unsloth-spezifisch
            random_state=self.finetune_config.seed,
        )

        logger.info(
            f"LoRA-Adapter konfiguriert: r={self.finetune_config.lora_r}, "
            f"alpha={self.finetune_config.lora_alpha}, "
            f"dropout={self.finetune_config.lora_dropout}"
        )

        return self.model

    def prepare_training_arguments(self) -> TrainingArguments:
        """
        Bereitet TrainingArguments vor.

        Returns:
            TrainingArguments-Objekt
        """
        # Output-Verzeichnis erstellen
        output_dir = Path(self.finetune_config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        training_args = TrainingArguments(
            per_device_train_batch_size=self.finetune_config.per_device_train_batch_size,
            gradient_accumulation_steps=self.finetune_config.gradient_accumulation_steps,
            warmup_steps=self.finetune_config.warmup_steps,
            num_train_epochs=self.finetune_config.num_train_epochs,
            learning_rate=self.finetune_config.learning_rate,
            fp16=self.finetune_config.fp16,
            bf16=self.finetune_config.bf16,
            logging_steps=self.finetune_config.logging_steps,
            optim=self.finetune_config.optim,
            weight_decay=self.finetune_config.weight_decay,
            lr_scheduler_type=self.finetune_config.lr_scheduler_type,
            seed=self.finetune_config.seed,
            output_dir=str(output_dir),
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="loss",
            greater_is_better=False,
            report_to=[],  # Keine externe Reporting-Tools
            remove_unused_columns=False,
        )

        logger.info("TrainingArguments konfiguriert")
        return training_args

    def run_training(
        self, train_dataset: Dataset, validation_dataset: Optional[Dataset] = None
    ) -> Dict[str, Any]:
        """
        Führt das Finetuning durch.

        Args:
            train_dataset: Trainings-Dataset
            validation_dataset: Optionaler Validierungs-Dataset

        Returns:
            Training-Statistiken
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Modell und Tokenizer müssen zuerst geladen werden")

        logger.info("Starte Finetuning")
        log_gpu_memory(logger)

        # Training Arguments
        training_args = self.prepare_training_arguments()

        # SFT Trainer konfigurieren
        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            dataset_text_field="text",
            max_seq_length=self.model_config.model_max_length,
            dataset_num_proc=2,
            packing=False,  # Für bessere Kompatibilität
            args=training_args,
        )

        # Training starten
        logger.info(f"Training-Dataset Größe: {len(train_dataset)}")
        if validation_dataset:
            logger.info(f"Validierungs-Dataset Größe: {len(validation_dataset)}")

        # Progress Tracking
        total_steps = (
            trainer.state.max_steps
            if trainer.state.max_steps > 0
            else len(trainer.get_train_dataloader()) * training_args.num_train_epochs
        )
        progress = ProgressTracker(int(total_steps), "Finetuning", logger)

        # Training ausführen
        trainer_output = trainer.train()

        progress.finish()
        log_gpu_memory(logger)

        # Training-Statistiken
        stats = {
            "training_loss": trainer_output.training_loss,
            "global_step": trainer_output.global_step,
            "total_steps": total_steps,
        }

        if validation_dataset:
            eval_results = trainer.evaluate()
            stats.update(
                {
                    "eval_loss": eval_results.get("eval_loss"),
                    "eval_runtime": eval_results.get("eval_runtime"),
                }
            )

        logger.info(f"Training abgeschlossen: {stats}")

        return stats

    def save_model(
        self, output_path: Optional[str] = None, save_method: str = "merged"
    ) -> str:
        """
        Speichert das finetunete Modell.

        Args:
            output_path: Ausgabepfad (Standard: finetune_config.output_dir)
            save_method: Speicher-Methode ("merged", "lora_only")

        Returns:
            Pfad zum gespeicherten Modell
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Modell und Tokenizer müssen zuerst geladen werden")

        if output_path is None:
            output_path = self.finetune_config.output_dir

        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Speichere Modell nach {output_path} (Methode: {save_method})")

        if save_method == "merged":
            # Merge LoRA-Weights mit Base-Model
            merged_model = self._FastLanguageModel.get_peft_model(
                self.model,
                r=self.finetune_config.lora_r,
                target_modules=self.finetune_config.lora_target_modules
                or ["q_proj", "v_proj"],
                lora_alpha=self.finetune_config.lora_alpha,
                lora_dropout=0,  # Kein Dropout für Inferenz
                bias="none",
                use_gradient_checkpointing=False,
                random_state=self.finetune_config.seed,
            )

            # Speichere merged model
            merged_model.save_pretrained_merged(
                str(output_path),
                self.tokenizer,
                save_method="merged_16bit",  # Wichtig für vLLM!
            )

        elif save_method == "lora_only":
            # Nur LoRA-Adapter speichern
            self.model.save_pretrained(str(output_path))
            self.tokenizer.save_pretrained(str(output_path))

        else:
            raise ValueError(f"Unbekannte save_method: {save_method}")

        logger.info(f"Modell gespeichert: {output_path}")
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


def run_finetuning(
    model_config: ModelConfig,
    finetune_config: FinetuneConfig,
    train_dataset: Dataset,
    validation_dataset: Optional[Dataset] = None,
) -> Dict[str, Any]:
    """
    Führt komplettes Finetuning durch.

    Args:
        model_config: Modell-Konfiguration
        finetune_config: Finetuning-Konfiguration
        train_dataset: Trainings-Dataset
        validation_dataset: Optionaler Validierungs-Dataset

    Returns:
        Dictionary mit Ergebnissen
    """
    finetuner = UnslothFinetune(model_config, finetune_config)

    try:
        # Modell laden
        model, tokenizer = finetuner.load_model()

        # LoRA einrichten
        finetuner.setup_peft_model()

        # Training durchführen
        training_stats = finetuner.run_training(train_dataset, validation_dataset)

        # Modell speichern
        model_path = finetuner.save_model(save_method="merged")

        results = {
            "model_path": model_path,
            "training_stats": training_stats,
            "config": {
                "model": asdict(model_config),
                "finetune": asdict(finetune_config),
            },
        }

        logger.info("Finetuning erfolgreich abgeschlossen")
        return results

    except Exception as e:
        logger.error(f"Fehler beim Finetuning: {e}")
        raise
    finally:
        # Cleanup
        finetuner.cleanup()
