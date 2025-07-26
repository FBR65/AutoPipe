#!/usr/bin/env python3
"""
Beispiel-Skript für AutoPipe
===========================

Zeigt die Verwendung der Python-API von AutoPipe.
"""

import sys

# AutoPipe importieren
from autopipe import Pipeline, ConfigManager
from autopipe.utils.logging import setup_logging


def main():
    """Hauptfunktion für das Beispiel."""
    # Logging einrichten
    setup_logging(level="INFO")

    print("=== AutoPipe Beispiel ===")

    # 1. Konfiguration erstellen
    print("\n1. Erstelle Konfiguration...")
    config_manager = ConfigManager()
    config = config_manager.create_default_config()

    # Anpassungen für das Beispiel
    config.model.base_model_name = (
        "microsoft/DialoGPT-small"  # Kleineres Modell für Test
    )
    config.model.model_max_length = 512

    # Beispiel-Dataset verwenden
    config.data.train_data_path = "./examples/sample_dataset.json"
    config.data.validation_split = 0.2
    config.data.max_samples = 5  # Nur wenige Samples für Test

    # Outputs
    config.finetune.output_dir = "./test_models/finetuned"
    config.quantize.output_dir = "./test_models/quantized"

    # Schnellere Einstellungen für Test
    config.finetune.num_train_epochs = 1
    config.finetune.per_device_train_batch_size = 1
    config.finetune.warmup_steps = 1
    config.finetune.logging_steps = 1

    # Kleinere Kalibrierung
    config.quantize.calibration_dataset_size = 10

    print(f"Konfiguration erstellt für Modell: {config.model.base_model_name}")

    # 2. Konfiguration validieren
    print("\n2. Validiere Konfiguration...")
    try:
        config_manager.validate_config(config)
        print("✓ Konfiguration ist gültig")
    except Exception as e:
        print(f"✗ Konfigurationsfehler: {e}")
        return 1

    # 3. Pipeline erstellen und ausführen
    print("\n3. Starte Pipeline...")
    pipeline = Pipeline(config)

    try:
        results = pipeline.run()

        print("\n=== Pipeline Ergebnisse ===")
        if "finetuning" in results:
            print(f"Finetunetes Modell: {results['finetuning']['model_path']}")

        if "quantization" in results:
            print(
                f"Quantisiertes Modell: {results['quantization']['quantized_model_path']}"
            )

        duration = results.get("pipeline_summary", {}).get(
            "duration_formatted", "Unbekannt"
        )
        print(f"Gesamtdauer: {duration}")

        # Ergebnisse speichern
        results_file = "./test_results.json"
        pipeline.save_results(results_file)
        print(f"Ergebnisse gespeichert: {results_file}")

        print("\n✓ Pipeline erfolgreich abgeschlossen!")
        return 0

    except Exception as e:
        print(f"\n✗ Pipeline-Fehler: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
