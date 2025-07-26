"""
Logging und Utility-Funktionen für AutoPipe
==========================================

Zentrale Logging-Konfiguration und häufig verwendete Hilfsfunktionen.
"""

import logging
import sys
import json
from pathlib import Path
from typing import Optional, Union, Any, Dict
from datetime import datetime
import psutil
import torch


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Union[str, Path]] = None,
    log_format: Optional[str] = None,
) -> logging.Logger:
    """
    Richtet das Logging-System ein.

    Args:
        level: Logging-Level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optionaler Pfad zur Log-Datei
        log_format: Optionales Format für Log-Nachrichten

    Returns:
        Konfigurierter Logger
    """
    if log_format is None:
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Root-Logger konfigurieren
    logging.basicConfig(
        level=getattr(logging, level.upper()), format=log_format, handlers=[]
    )

    logger = logging.getLogger("autopipe")
    logger.handlers.clear()

    # Console-Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_formatter = logging.Formatter(log_format)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # File-Handler (optional)
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(getattr(logging, level.upper()))
        file_formatter = logging.Formatter(log_format)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger


def get_system_info() -> Dict[str, Any]:
    """
    Sammelt Systeminformationen.

    Returns:
        Dictionary mit Systeminformationen
    """
    info = {
        "python_version": sys.version,
        "platform": sys.platform,
        "cpu_count": psutil.cpu_count(),
        "memory_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "memory_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
    }

    # GPU-Informationen (falls verfügbar)
    if torch.cuda.is_available():
        info.update(
            {
                "cuda_available": True,
                "cuda_version": torch.version.cuda,
                "gpu_count": torch.cuda.device_count(),
                "gpu_names": [
                    torch.cuda.get_device_name(i)
                    for i in range(torch.cuda.device_count())
                ],
                "gpu_memory_gb": [
                    round(
                        torch.cuda.get_device_properties(i).total_memory / (1024**3), 2
                    )
                    for i in range(torch.cuda.device_count())
                ],
            }
        )
    else:
        info["cuda_available"] = False

    return info


def log_system_info(logger: logging.Logger) -> None:
    """
    Loggt Systeminformationen.

    Args:
        logger: Logger-Instanz
    """
    info = get_system_info()
    logger.info("=== System-Informationen ===")
    for key, value in info.items():
        logger.info(f"{key}: {value}")
    logger.info("========================")


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Stellt sicher, dass ein Verzeichnis existiert.

    Args:
        path: Verzeichnispfad

    Returns:
        Path-Objekt
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(file_path: Union[str, Path]) -> Any:
    """
    Lädt JSON-Datei.

    Args:
        file_path: Pfad zur JSON-Datei

    Returns:
        Geladene Daten
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, file_path: Union[str, Path]) -> None:
    """
    Speichert Daten als JSON-Datei.

    Args:
        data: Zu speichernde Daten
        file_path: Ausgabepfad
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def format_bytes(bytes_value: int) -> str:
    """
    Formatiert Bytes in lesbare Form.

    Args:
        bytes_value: Anzahl Bytes

    Returns:
        Formatierter String
    """
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_value < 1024.0:
            return f"{bytes_value:.1f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.1f} PB"


def format_time(seconds: float) -> str:
    """
    Formatiert Zeit in lesbare Form.

    Args:
        seconds: Anzahl Sekunden

    Returns:
        Formatierter String
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


class ProgressTracker:
    """Einfacher Progress-Tracker für lange Operationen."""

    def __init__(
        self,
        total_steps: int,
        description: str = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Initialisiert den Progress-Tracker.

        Args:
            total_steps: Gesamtanzahl Schritte
            description: Beschreibung der Operation
            logger: Logger-Instanz
        """
        self.total_steps = total_steps
        self.current_step = 0
        self.description = description
        self.logger = logger or logging.getLogger(__name__)
        self.start_time = datetime.now()

    def step(self, increment: int = 1, message: str = "") -> None:
        """
        Fortschritt um einen oder mehrere Schritte erhöhen.

        Args:
            increment: Anzahl Schritte
            message: Optionale Nachricht
        """
        self.current_step += increment
        progress_pct = (self.current_step / self.total_steps) * 100

        elapsed = (datetime.now() - self.start_time).total_seconds()
        if self.current_step > 0:
            eta = (elapsed / self.current_step) * (self.total_steps - self.current_step)
            eta_str = format_time(eta)
        else:
            eta_str = "unbekannt"

        log_msg = f"{self.description} [{self.current_step}/{self.total_steps}] ({progress_pct:.1f}%) - ETA: {eta_str}"
        if message:
            log_msg += f" - {message}"

        self.logger.info(log_msg)

    def finish(self, message: str = "Abgeschlossen") -> None:
        """
        Markiert die Operation als abgeschlossen.

        Args:
            message: Abschlussnachricht
        """
        elapsed = (datetime.now() - self.start_time).total_seconds()
        self.logger.info(f"{self.description} {message} in {format_time(elapsed)}")


def check_gpu_memory() -> Dict[str, float]:
    """
    Überprüft GPU-Speicherverbrauch.

    Returns:
        Dictionary mit Speicherinformationen pro GPU
    """
    if not torch.cuda.is_available():
        return {}

    memory_info = {}
    for i in range(torch.cuda.device_count()):
        torch.cuda.set_device(i)
        allocated = torch.cuda.memory_allocated(i) / (1024**3)  # GB
        cached = torch.cuda.memory_reserved(i) / (1024**3)  # GB
        total = torch.cuda.get_device_properties(i).total_memory / (1024**3)  # GB

        memory_info[f"gpu_{i}"] = {
            "allocated_gb": round(allocated, 2),
            "cached_gb": round(cached, 2),
            "total_gb": round(total, 2),
            "free_gb": round(total - cached, 2),
        }

    return memory_info


def log_gpu_memory(logger: logging.Logger) -> None:
    """
    Loggt GPU-Speicherverbrauch.

    Args:
        logger: Logger-Instanz
    """
    memory_info = check_gpu_memory()
    if memory_info:
        logger.info("=== GPU-Speicher ===")
        for gpu, info in memory_info.items():
            logger.info(
                f"{gpu}: {info['allocated_gb']:.2f}GB verwendet / {info['total_gb']:.2f}GB gesamt"
            )
        logger.info("==================")
    else:
        logger.info("Keine GPU verfügbar")
