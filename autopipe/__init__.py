"""
AutoPipe: Automatisierte LLM-Pipeline für vLLM
===============================================

Ein automatisiertes System für Finetuning, Quantisierung und Bereitstellung von LLMs
mit Fokus auf vLLM-Kompatibilität.

Core-Module:
- finetune: Automatisiertes Finetuning mit Unsloth
- quantize: AWQ-Quantisierung für vLLM-Kompatibilität
- data: Datensatz-Vorbereitung und -Verwaltung
- config: Konfigurationsmanagement
- utils: Hilfsfunktionen und Logging
"""

__version__ = "0.1.0"
__author__ = "AutoPipe Development Team"

from .core.pipeline import Pipeline
from .core.config_manager import ConfigManager

__all__ = ["Pipeline", "ConfigManager"]
