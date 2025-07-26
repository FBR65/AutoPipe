#!/usr/bin/env python3
"""
AutoPipe Fine-tuning Module
Automatisierte TRL-basierte Fine-tuning Pipeline
"""

from typing import Optional, Dict, List, Union
from pathlib import Path
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)
from trl import SFTTrainer
from datasets import Dataset, load_dataset
import json
import logging

logger = logging.getLogger(__name__)


class AutoPipeFineTuner:
    """
    AutoPipe Fine-tuning Class für automatisierte LLM-Anpassung
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        output_dir: str = "./autopipe_finetune",
        quantization: bool = True,
    ):
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.quantization = quantization
        self.model = None
        self.tokenizer = None
        self.trainer = None

    def setup_model(self) -> None:
        """Automatisches Model Setup mit optimalen Einstellungen"""

        logger.info(f"🔄 AutoPipe lädt Modell: {self.model_name}")

        # Automatische Quantisierung für VRAM-Effizienz
        if self.quantization and torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float32,  # Float32 für Stabilität
            )
            logger.info("✅ 4-bit Quantisierung aktiviert")
        else:
            bnb_config = None

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float32,  # Vollständig Float32 für Stabilität
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right",
        )

        # Automatische Pad Token Konfiguration
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("✅ AutoPipe Model Setup abgeschlossen")

    def create_dataset_from_conversations(
        self, conversations: List[Dict[str, str]]
    ) -> Dataset:
        """
        Automatische Dataset-Erstellung aus Konversationen

        Args:
            conversations: Liste von {"instruction": "...", "response": "..."}
        """

        formatted_data = []
        for item in conversations:
            # Automatische Chat-Formatierung
            formatted_text = (
                f"<|im_start|>user\n{item['instruction']}<|im_end|>\n"
                f"<|im_start|>assistant\n{item['response']}<|im_end|>"
            )
            formatted_data.append({"text": formatted_text})

        dataset = Dataset.from_list(formatted_data)
        logger.info(f"✅ AutoPipe Dataset mit {len(dataset)} Beispielen erstellt")

        return dataset

    def load_openlegaldata_dataset(
        self, max_samples: int = 1000, language_filter: str = "de"
    ) -> Dataset:
        """
        Automatisches Laden des OpenLegalData Datasets für deutsches Legal Fine-tuning

        Args:
            max_samples: Maximale Anzahl Samples (für Demo/Testing)
            language_filter: Sprachfilter (standardmäßig Deutsch)
        """

        logger.info("📚 AutoPipe lädt OpenLegalData Dataset...")

        try:
            from datasets import load_dataset

            # OpenLegalData Dataset laden
            dataset = load_dataset("harshildarji/openlegaldata", split="train")

            # Filter für deutsche Texte (falls verfügbar)
            if language_filter and hasattr(dataset, "filter"):
                logger.info(f"🔍 Filtere Dataset nach Sprache: {language_filter}")
                # Einfacher Filter - kann je nach Dataset-Struktur angepasst werden
                dataset = dataset.filter(
                    lambda x: language_filter.lower() in str(x).lower()
                )

            # Begrenze Samples für Demo
            if max_samples and len(dataset) > max_samples:
                dataset = dataset.select(range(max_samples))
                logger.info(f"📊 Dataset auf {max_samples} Samples begrenzt")

            # Dataset in AutoPipe Format konvertieren
            formatted_data = []

            for item in dataset:
                # OpenLegalData-spezifische Feldverarbeitung
                if isinstance(item, dict):
                    # OpenLegalData hat Felder: tatbestand, gründe, entscheidungsgründe
                    legal_texts = []

                    # Sammle relevante Textfelder
                    if "tatbestand" in item and item["tatbestand"]:
                        tatbestand_text = (
                            " ".join(item["tatbestand"])
                            if isinstance(item["tatbestand"], list)
                            else str(item["tatbestand"])
                        )
                        if tatbestand_text.strip():
                            legal_texts.append(f"Tatbestand: {tatbestand_text.strip()}")

                    if "gründe" in item and item["gründe"]:
                        gruende_text = (
                            " ".join(item["gründe"])
                            if isinstance(item["gründe"], list)
                            else str(item["gründe"])
                        )
                        if gruende_text.strip():
                            legal_texts.append(f"Gründe: {gruende_text.strip()}")

                    if "entscheidungsgründe" in item and item["entscheidungsgründe"]:
                        entscheidung_text = (
                            " ".join(item["entscheidungsgründe"])
                            if isinstance(item["entscheidungsgründe"], list)
                            else str(item["entscheidungsgründe"])
                        )
                        if entscheidung_text.strip():
                            legal_texts.append(
                                f"Entscheidungsgründe: {entscheidung_text.strip()}"
                            )

                    # Kombiniere zu einem Text-Sample für SFTTrainer
                    if legal_texts:
                        combined_text = " ".join(legal_texts)

                        # Erstelle ein Instruction-Response Paar für Legal Fine-tuning
                        if len(combined_text) > 100:  # Nur substanzielle Texte
                            # Teile in Instruction und Response für Legal Training
                            sentences = combined_text.split(". ")
                            if len(sentences) >= 4:
                                mid_point = len(sentences) // 2
                                instruction = ". ".join(sentences[:mid_point]) + "."
                                response = ". ".join(sentences[mid_point:])

                                formatted_text = (
                                    f"<|im_start|>user\nAnalysieren Sie diesen Rechtsfall und führen Sie die Argumentation fort: {instruction}<|im_end|>\n"
                                    f"<|im_start|>assistant\n{response}<|im_end|>"
                                )
                                formatted_data.append({"text": formatted_text})
                            else:
                                # Kurzer Text als vollständiges Sample
                                formatted_text = (
                                    f"<|im_start|>user\nErklären Sie diesen Rechtsfall:<|im_end|>\n"
                                    f"<|im_start|>assistant\n{combined_text}<|im_end|>"
                                )
                                formatted_data.append({"text": formatted_text})

            if not formatted_data:
                logger.warning(
                    "⚠️  Keine passenden Daten gefunden, verwende Fallback-Dataset"
                )
                return self._create_legal_fallback_dataset()

            final_dataset = Dataset.from_list(formatted_data)
            logger.info(
                f"✅ OpenLegalData Dataset mit {len(final_dataset)} deutschen Legal-Samples erstellt"
            )

            return final_dataset

        except Exception as e:
            logger.error(f"❌ Fehler beim Laden von OpenLegalData: {e}")
            logger.info("🔄 Verwende deutsches Legal-Fallback-Dataset")
            return self._create_legal_fallback_dataset()

    def _create_legal_fallback_dataset(self) -> Dataset:
        """Fallback deutsches Legal Dataset falls OpenLegalData nicht verfügbar"""

        legal_conversations = [
            {
                "instruction": "Was ist ein Vertrag im deutschen Recht?",
                "response": "Ein Vertrag ist eine rechtliche Vereinbarung zwischen zwei oder mehr Parteien, die gegenseitige Rechte und Pflichten begründet. Nach deutschem Recht entsteht ein Vertrag durch übereinstimmende Willenserklärungen (Angebot und Annahme) und ist grundsätzlich bindend.",
            },
            {
                "instruction": "Erklären Sie das Konzept der Geschäftsfähigkeit.",
                "response": "Geschäftsfähigkeit ist die Fähigkeit, Rechtsgeschäfte selbständig und wirksam vorzunehmen. In Deutschland sind Personen ab 18 Jahren voll geschäftsfähig. Minderjährige zwischen 7-18 Jahren sind beschränkt geschäftsfähig und benötigen meist die Zustimmung ihrer gesetzlichen Vertreter.",
            },
            {
                "instruction": "Was versteht man unter Haftung im Zivilrecht?",
                "response": "Haftung bezeichnet die rechtliche Verpflichtung, für einen entstandenen Schaden einzustehen. Im deutschen Zivilrecht unterscheidet man zwischen Verschuldenshaftung (bei Vorsatz oder Fahrlässigkeit) und Gefährdungshaftung (verschuldensunabhängig bei besonderen Risiken).",
            },
            {
                "instruction": "Erläutern Sie den Begriff der Verjährung.",
                "response": "Verjährung ist der Verlust der Durchsetzbarkeit von Ansprüchen nach Ablauf bestimmter Fristen. Die regelmäßige Verjährungsfrist beträgt in Deutschland drei Jahre und beginnt mit Schluss des Jahres, in dem der Anspruch entstanden ist und der Gläubiger Kenntnis erlangt hat.",
            },
            {
                "instruction": "Was ist eine Willenserklärung?",
                "response": "Eine Willenserklärung ist eine Äußerung, mit der eine Person ihren Willen kundtut, eine bestimmte Rechtsfolge herbeizuführen. Sie besteht aus einem inneren Willen (Wille) und dessen Äußerung (Erklärung). Willenserklärungen sind Grundlage für Rechtsgeschäfte wie Verträge.",
            },
        ]

        return self.create_dataset_from_conversations(legal_conversations)

    def load_dataset_from_file(self, file_path: Union[str, Path]) -> Dataset:
        """
        Automatisches Laden von Datasets aus JSON-Dateien

        Args:
            file_path: Pfad zur JSON-Datei mit Konversationen
        """

        with open(file_path, "r", encoding="utf-8") as f:
            conversations = json.load(f)

        return self.create_dataset_from_conversations(conversations)
        """
        Automatisches Laden von Datasets aus JSON-Dateien

        Args:
            file_path: Pfad zur JSON-Datei mit Konversationen
        """

        with open(file_path, "r", encoding="utf-8") as f:
            conversations = json.load(f)

        return self.create_dataset_from_conversations(conversations)

    def auto_configure_training(
        self,
        epochs: int = 3,
        learning_rate: float = 2e-4,
        batch_size: Optional[int] = None,
    ) -> TrainingArguments:
        """
        Automatische Training-Konfiguration basierend auf Hardware
        """

        # Automatische Batch Size basierend auf GPU Memory
        if batch_size is None:
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                if gpu_memory < 12:  # RTX 4060/3070 etc.
                    batch_size = 1
                    gradient_accumulation = 4
                elif gpu_memory < 24:  # RTX 4080/4090 etc.
                    batch_size = 2
                    gradient_accumulation = 2
                else:  # A100/H100 etc.
                    batch_size = 4
                    gradient_accumulation = 1
            else:
                batch_size = 1
                gradient_accumulation = 8
        else:
            gradient_accumulation = 4

        logger.info(
            f"✅ AutoPipe Auto-Config: Batch Size {batch_size}, Grad Acc {gradient_accumulation}"
        )

        return TrainingArguments(
            output_dir=str(self.output_dir),
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation,
            num_train_epochs=epochs,
            learning_rate=learning_rate,
            fp16=False,  # Mixed Precision deaktiviert wegen AMP-Problemen
            bf16=False,  # Explizit bf16 deaktivieren wegen AMP-Problem
            logging_steps=10,
            save_steps=100,
            save_total_limit=2,
            remove_unused_columns=False,
            push_to_hub=False,
            report_to=None,
            warmup_steps=10,
            lr_scheduler_type="cosine",
            gradient_checkpointing=True,
            dataloader_pin_memory=False,  # Windows compatibility
        )

    def finetune(
        self,
        dataset: Dataset,
        epochs: int = 3,
        learning_rate: float = 2e-4,
        max_seq_length: int = 512,
    ) -> None:
        """
        AutoPipe Hauptfunktion: Automatisches Fine-tuning

        Args:
            dataset: Training Dataset
            epochs: Anzahl Training Epochen
            learning_rate: Learning Rate
            max_seq_length: Maximale Sequenz Länge
        """

        if self.model is None or self.tokenizer is None:
            self.setup_model()

        # Automatische Training Konfiguration
        training_args = self.auto_configure_training(epochs, learning_rate)

        # AutoPipe SFT Trainer Setup - TRL 0.19.1 minimale API
        logger.info("🚀 AutoPipe startet Fine-tuning...")

        self.trainer = SFTTrainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
        )

        # Training starten
        logger.info("⚡ AutoPipe Training gestartet...")
        self.trainer.train()

        # Automatisches Speichern
        final_model_path = self.output_dir / "final_model"
        self.trainer.save_model(str(final_model_path))

        logger.info(
            f"✅ AutoPipe Fine-tuning abgeschlossen! Modell gespeichert in: {final_model_path}"
        )

    def quick_german_legal_finetune(self) -> None:
        """
        AutoPipe Schnell-Funktion: Deutsches Legal Fine-tuning mit OpenLegalData
        """

        logger.info(
            "⚖️ AutoPipe startet deutsches Legal Fine-tuning mit OpenLegalData..."
        )

        # OpenLegalData Dataset laden
        dataset = self.load_openlegaldata_dataset(
            max_samples=500
        )  # Kleinere Menge für Demo

        # Fine-tuning durchführen
        self.finetune(dataset, epochs=2)  # Weniger Epochen für Demo

        logger.info("🎉 AutoPipe deutsches Legal Fine-tuning abgeschlossen!")

    def quick_german_finetune(self) -> None:
        """
        AutoPipe Schnell-Funktion: Deutsches Fine-tuning mit Standard-Dataset
        """

        # Standard deutsche Konversationen
        german_conversations = [
            {
                "instruction": "Erkläre mir, was künstliche Intelligenz ist.",
                "response": "Künstliche Intelligenz (KI) ist ein Bereich der Informatik, der sich damit beschäftigt, Maschinen zu entwickeln, die Aufgaben ausführen können, die normalerweise menschliche Intelligenz erfordern. Dazu gehören Lernen, Problemlösung, Mustererkennung und Sprachverständnis.",
            },
            {
                "instruction": "Was sind die Vorteile von erneuerbaren Energien?",
                "response": "Erneuerbare Energien bieten viele Vorteile: Sie sind umweltfreundlich, da sie keine schädlichen Emissionen produzieren. Sie sind nachhaltig und unerschöpflich. Langfristig sind sie kostengünstiger und schaffen lokale Arbeitsplätze. Außerdem reduzieren sie die Abhängigkeit von fossilen Brennstoffen.",
            },
            {
                "instruction": "Wie funktioniert maschinelles Lernen?",
                "response": "Maschinelles Lernen ist ein Teilbereich der KI, bei dem Algorithmen aus Daten lernen, ohne explizit programmiert zu werden. Der Computer analysiert große Datenmengen, erkennt Muster und kann dann Vorhersagen oder Entscheidungen für neue, unbekannte Daten treffen.",
            },
            {
                "instruction": "Erkläre mir die Grundlagen der Programmierung.",
                "response": "Programmierung ist das Schreiben von Anweisungen für Computer. Grundkonzepte sind: Variablen (speichern Daten), Funktionen (wiederverwertbare Codeblöcke), Schleifen (wiederholte Ausführung), Bedingungen (Entscheidungslogik) und Datenstrukturen (Organisation von Daten). Python ist eine anfängerfreundliche Programmiersprache.",
            },
        ]

        logger.info("🇩🇪 AutoPipe startet deutsches Fine-tuning...")

        # Dataset erstellen
        dataset = self.create_dataset_from_conversations(german_conversations)

        # Fine-tuning durchführen
        self.finetune(dataset, epochs=2)  # Weniger Epochen für Demo

        logger.info("🎉 AutoPipe deutsches Fine-tuning abgeschlossen!")


def main():
    """AutoPipe CLI für schnelles Fine-tuning"""

    import argparse

    parser = argparse.ArgumentParser(description="AutoPipe Fine-tuning")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Modell Name")
    parser.add_argument("--dataset", help="JSON Dataset Datei")
    parser.add_argument(
        "--german", action="store_true", help="Deutsches Standard Fine-tuning"
    )
    parser.add_argument(
        "--legal",
        action="store_true",
        help="Deutsches Legal Fine-tuning mit OpenLegalData",
    )
    parser.add_argument(
        "--output", default="./autopipe_finetune", help="Output Verzeichnis"
    )

    args = parser.parse_args()

    # Logging setup
    logging.basicConfig(level=logging.INFO)

    print("🚀 AutoPipe Fine-tuning gestartet!\n")

    # GPU Check
    if torch.cuda.is_available():
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"✅ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB\n"
        )
    else:
        print("⚠️  CUDA nicht verfügbar - Training läuft auf CPU\n")

    # AutoPipe Fine-tuner initialisieren
    finetuner = AutoPipeFineTuner(model_name=args.model, output_dir=args.output)

    if args.german:
        # Deutsches Quick-Training
        finetuner.quick_german_finetune()
    elif args.legal:
        # Deutsches Legal Training mit OpenLegalData
        finetuner.quick_german_legal_finetune()
    elif args.dataset:
        # Custom Dataset
        dataset = finetuner.load_dataset_from_file(args.dataset)
        finetuner.finetune(dataset)
    else:
        print("❌ Bitte --german, --legal oder --dataset angeben")
        print("💡 --legal nutzt das harshildarji/openlegaldata Dataset")
        return

    print("\n🎉 AutoPipe Fine-tuning erfolgreich abgeschlossen!")
    print(f"📁 Modell gespeichert in: {args.output}/final_model")


if __name__ == "__main__":
    main()
