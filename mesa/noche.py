"""python -m mesa.noche: la corrida diaria completa, después del cierre de las 00:00 UTC.

Precios, tamaño, reparto, motor en papel, auditoría e informe. Demora menos de un minuto.
No aprueba reglas, no sube el dinero de ninguna y no usa claves.
"""
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def paso(nombre, *opciones):
    r = subprocess.run([sys.executable, "-m", f"mesa.{nombre}", *opciones], cwd=RAIZ, capture_output=True,
                       text=True)
    print(f"[{'bien' if r.returncode == 0 else 'revisar'}] {nombre}", flush=True)
    if r.returncode:
        print((r.stderr or r.stdout)[-1500:])
    return r.returncode


def main():
    hoy = datetime.now(timezone.utc).date().isoformat()
    codigos = [paso("data", "--solo-precios")]
    informe = RAIZ / "mesa" / "reports" / "data.md"
    if f"Generado: {hoy}" in informe.read_text(encoding="utf-8") and codigos[0] in (0, 1):
        codigos += [paso("regime"), paso("alloc")]
    else:
        print("Sin precios de hoy: no se rehace el reparto y las posiciones quedan como están.")
    codigos += [paso("engine"), paso("audit")]
    informe = RAIZ / "mesa" / "reports" / "brief.md"
    texto = informe.read_text(encoding="utf-8") if informe.exists() else ""
    print(texto if f"Fecha: {hoy}" in texto else "No se generó el informe de hoy.")
    return max(codigos)


if __name__ == "__main__":
    sys.exit(main())
