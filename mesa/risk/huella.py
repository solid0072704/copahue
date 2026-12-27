"""Huella SHA-256 de mesa/risk/. El motor de órdenes la verifica al partir."""
import hashlib
from pathlib import Path

AQUI = Path(__file__).resolve().parent
SELLO = AQUI.parent / "risk.sha256"


def huella(carpeta=AQUI):
    suma = hashlib.sha256()
    for ruta in sorted(carpeta.rglob("*")):
        if ruta.is_file() and "__pycache__" not in ruta.parts:
            contenido = ruta.read_bytes()
            suma.update(f"{ruta.relative_to(carpeta).as_posix()}:{len(contenido)}:".encode() + contenido)
    return suma.hexdigest()


def intacta(carpeta=AQUI, sello=SELLO):
    """Falso si algo cambió o si nunca se selló."""
    return sello.exists() and sello.read_text(encoding="utf-8").strip() == huella(carpeta)
