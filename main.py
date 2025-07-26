#!/usr/bin/env python3
"""
AutoPipe - Automatisierte LLM-Pipeline für vLLM
===============================================

Haupteingangsschript für AutoPipe.
Für CLI-Verwendung, siehe: python -m autopipe --help
"""


def main():
    """Hauptfunktion - weiterleitung an CLI."""
    print("AutoPipe - Automatisierte LLM-Pipeline für vLLM")
    print("Für Hilfe verwenden Sie: python -m autopipe --help")
    print("Oder für direkte CLI: python -m autopipe [command] [options]")

    # Beispielaufrufe anzeigen
    print("\nBeispielaufrufe:")
    print("  python -m autopipe create-config --output config.yaml")
    print("  python -m autopipe run --config config.yaml")
    print("  python -m autopipe info")


if __name__ == "__main__":
    main()
