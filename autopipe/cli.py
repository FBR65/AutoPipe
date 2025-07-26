"""
Command Line Interface für AutoPipe
===================================

CLI für die Steuerung der automatisierten LLM-Pipeline.
"""

import argparse
import sys
from pathlib import Path

from .core.pipeline import (
    run_pipeline_from_config,
    create_pipeline_from_config,
    Pipeline,
)
from .core.config_manager import ConfigManager
from .utils.logging import setup_logging


def create_config_command(args) -> None:
    """
    Erstellt eine Standard-Konfigurationsdatei.

    Args:
        args: CLI-Argumente
    """
    config_manager = ConfigManager()
    config = config_manager.create_default_config()

    # Überschreibe mit CLI-Parametern
    if args.model:
        config.model.base_model_name = args.model
    if args.output_dir:
        config.finetune.output_dir = args.output_dir

    config_manager.save_config(config, args.output)
    print(f"Standard-Konfiguration erstellt: {args.output}")


def run_pipeline_command(args) -> None:
    """
    Führt die Pipeline aus einer Konfigurationsdatei aus.

    Args:
        args: CLI-Argumente
    """
    if not Path(args.config).exists():
        print(f"Fehler: Konfigurationsdatei nicht gefunden: {args.config}")
        sys.exit(1)

    try:
        # Logging setup vor Pipeline-Ausführung
        setup_logging(level=args.log_level)

        results = run_pipeline_from_config(config_path=args.config)

        if args.save_results:
            pipeline = create_pipeline_from_config(args.config)
            pipeline.results = results
            pipeline.save_results(args.save_results)

        print("\n=== Pipeline erfolgreich abgeschlossen ===")

    except Exception as e:
        print(f"Fehler bei Pipeline-Ausführung: {e}")
        sys.exit(1)


def finetune_command(args) -> None:
    """
    Führt nur das Finetuning aus.

    Args:
        args: CLI-Argumente
    """
    # Erstelle temporäre Konfiguration
    config_manager = ConfigManager()
    config = config_manager.create_default_config()

    # CLI-Parameter übernehmen
    if args.model:
        config.model.base_model_name = args.model
    if args.data:
        config.data.train_data_path = args.data
    if args.hf_dataset:
        config.data.hf_dataset_name = args.hf_dataset
    if args.output_dir:
        config.finetune.output_dir = args.output_dir
    if args.epochs:
        config.finetune.num_train_epochs = args.epochs
    if args.batch_size:
        config.finetune.per_device_train_batch_size = args.batch_size

    # Nur Finetuning aktivieren
    config.run_finetuning = True
    config.run_quantization = False

    # Pipeline ausführen
    pipeline = Pipeline(config)
    setup_logging(level=args.log_level)

    try:
        results = pipeline.run()
        print(
            f"\nFinetuning abgeschlossen. Modell gespeichert: {results['finetuning']['model_path']}"
        )

    except Exception as e:
        print(f"Fehler beim Finetuning: {e}")
        sys.exit(1)


def quantize_command(args) -> None:
    """
    Führt nur die Quantisierung aus.

    Args:
        args: CLI-Argumente
    """
    from .data.processor import DatasetProcessor
    from .quantize.awq_quantizer import run_quantization
    from .core.config_manager import QuantizeConfig

    # Konfiguration erstellen
    quantize_config = QuantizeConfig(
        quantization_method=args.method,
        output_dir=args.output_dir,
        calibration_dataset_size=args.calibration_size,
    )

    # Kalibrierungsdatensatz vorbereiten
    processor = DatasetProcessor()
    if args.calibration_data:
        calibration_dataset = processor.load_from_file(args.calibration_data)
    else:
        calibration_dataset = processor.create_calibration_dataset(
            None, size=args.calibration_size, fallback_dataset=args.calibration_dataset
        )

    setup_logging(level=args.log_level)

    try:
        results = run_quantization(
            quantize_config=quantize_config,
            model_path=args.model_path,
            calibration_dataset=calibration_dataset,
        )

        print(
            f"\nQuantisierung abgeschlossen. Modell gespeichert: {results['quantized_model_path']}"
        )

    except Exception as e:
        print(f"Fehler bei Quantisierung: {e}")
        sys.exit(1)


def validate_config_command(args) -> None:
    """
    Validiert eine Konfigurationsdatei.

    Args:
        args: CLI-Argumente
    """
    config_manager = ConfigManager()

    try:
        config = config_manager.load_config(args.config)
        config_manager.validate_config(config)
        print(f"✓ Konfiguration ist gültig: {args.config}")

    except Exception as e:
        print(f"✗ Konfigurationsfehler: {e}")
        sys.exit(1)


def info_command(args) -> None:
    """
    Zeigt Systeminformationen an.

    Args:
        args: CLI-Argumente
    """
    from .utils.logging import get_system_info

    info = get_system_info()
    print("\n=== System-Informationen ===")
    for key, value in info.items():
        print(f"{key}: {value}")
    print("========================\n")


def main():
    """Hauptfunktion für die CLI."""
    parser = argparse.ArgumentParser(
        description="AutoPipe - Automatisierte LLM-Pipeline für vLLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Beispiele:
  # Standard-Konfiguration erstellen
  python -m autopipe create-config --output config.yaml
  
  # Pipeline aus Konfiguration ausführen
  python -m autopipe run --config config.yaml
  
  # Nur Finetuning durchführen
  python -m autopipe finetune --model microsoft/DialoGPT-medium --data dataset.json
  
  # Nur Quantisierung durchführen
  python -m autopipe quantize --model-path ./models/finetuned --method awq
        """,
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging-Level (Standard: INFO)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Verfügbare Befehle")

    # Create-Config Befehl
    create_parser = subparsers.add_parser(
        "create-config", help="Erstellt eine Standard-Konfigurationsdatei"
    )
    create_parser.add_argument(
        "--output", "-o", required=True, help="Ausgabepfad für Konfigurationsdatei"
    )
    create_parser.add_argument(
        "--model", help="Basis-Modellname (Standard: microsoft/DialoGPT-medium)"
    )
    create_parser.add_argument("--output-dir", help="Output-Verzeichnis für Modelle")

    # Run Befehl
    run_parser = subparsers.add_parser(
        "run", help="Führt komplette Pipeline aus Konfigurationsdatei aus"
    )
    run_parser.add_argument(
        "--config", "-c", required=True, help="Pfad zur Konfigurationsdatei"
    )
    run_parser.add_argument("--save-results", help="Speichert Ergebnisse in JSON-Datei")

    # Finetune Befehl
    finetune_parser = subparsers.add_parser(
        "finetune", help="Führt nur Finetuning durch"
    )
    finetune_parser.add_argument(
        "--model", required=True, help="Basis-Modellname oder Pfad"
    )
    finetune_parser.add_argument("--data", help="Pfad zu Trainingsdaten")
    finetune_parser.add_argument("--hf-dataset", help="Hugging Face Dataset-Name")
    finetune_parser.add_argument(
        "--output-dir",
        default="./models/finetuned",
        help="Output-Verzeichnis (Standard: ./models/finetuned)",
    )
    finetune_parser.add_argument("--epochs", type=int, help="Anzahl Epochen")
    finetune_parser.add_argument(
        "--batch-size", type=int, help="Batch-Größe pro Device"
    )

    # Quantize Befehl
    quantize_parser = subparsers.add_parser(
        "quantize", help="Führt nur Quantisierung durch"
    )
    quantize_parser.add_argument(
        "--model-path", required=True, help="Pfad zum zu quantisierenden Modell"
    )
    quantize_parser.add_argument(
        "--method",
        choices=["awq", "gptq"],
        default="awq",
        help="Quantisierungs-Methode (Standard: awq)",
    )
    quantize_parser.add_argument(
        "--output-dir",
        default="./models/quantized",
        help="Output-Verzeichnis (Standard: ./models/quantized)",
    )
    quantize_parser.add_argument(
        "--calibration-data", help="Pfad zu Kalibrierungsdaten"
    )
    quantize_parser.add_argument(
        "--calibration-dataset",
        default="wikitext",
        help="Fallback-Kalibrierungsdatensatz (Standard: wikitext)",
    )
    quantize_parser.add_argument(
        "--calibration-size",
        type=int,
        default=512,
        help="Größe des Kalibrierungsdatensatzes (Standard: 512)",
    )

    # Validate Befehl
    validate_parser = subparsers.add_parser(
        "validate", help="Validiert Konfigurationsdatei"
    )
    validate_parser.add_argument(
        "--config", "-c", required=True, help="Pfad zur Konfigurationsdatei"
    )

    # Info Befehl
    subparsers.add_parser("info", help="Zeigt Systeminformationen")

    # Parsing und Command-Routing
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Import für Pipeline falls benötigt
    pass  # Import bereits am Anfang der Datei

    # Befehl ausführen
    command_functions = {
        "create-config": create_config_command,
        "run": run_pipeline_command,
        "finetune": finetune_command,
        "quantize": quantize_command,
        "validate": validate_config_command,
        "info": info_command,
    }

    command_functions[args.command](args)


if __name__ == "__main__":
    main()
