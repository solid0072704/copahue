"""python -m mesa.regime: escribe mesa/reports/regime.csv y regime.html."""
import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .calcular import calcular
from .grafico import crear

MESA = Path(__file__).parent.parent
REPORTES = MESA / "reports"
COLUMNAS = ["fecha", "moneda", "volatilidad_pct", "tamano_pct", "etiqueta", "precio_aprobado", "vale_desde"]


def main():
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    activos = json.loads((MESA / "data" / "config.json").read_text(encoding="utf-8"))["activos"]
    ayer = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    series, retiradas, codigo = {}, set(), 0
    for activo in activos:
        moneda = activo["moneda"]
        with open(MESA / "data" / "clean" / f"precio_{moneda}.csv", newline="", encoding="utf-8") as archivo:
            cierres = {f["fecha"]: float(f["cierre"]) for f in csv.DictReader(archivo)}
        series[moneda] = calcular(cierres, config, activo["baja"] or ayer)
        retiradas.update([moneda] if activo["baja"] else [])

    REPORTES.mkdir(parents=True, exist_ok=True)
    with open(REPORTES / "regime.csv", "w", newline="", encoding="utf-8") as archivo:
        salida = csv.writer(archivo, lineterminator="\n")
        salida.writerow(COLUMNAS)
        for fecha, moneda, f in sorted((f["fecha"], m, f) for m, filas in series.items() for f in filas):
            salida.writerow([fecha, moneda, f"{f['volatilidad'] * 100:.2f}", f"{f['tamano'] * 100:.2f}",
                             f["etiqueta"], f["precio_aprobado"], f["vale_desde"]])
    crear({m: series[m] for m in ("BTC", "ETH")}, config, REPORTES / "regime.html")

    for moneda, filas in series.items():
        if moneda in retiradas:
            continue
        hoy, antes = filas[-1], filas[-2]
        print(f"{hoy['fecha']} {moneda}: {hoy['etiqueta']}, volatilidad {hoy['volatilidad']:.1%}, "
              f"tamaño {hoy['tamano']:.1%} (el día anterior {antes['tamano']:.1%})")
        if not hoy["precio_aprobado"]:
            codigo = 1
            print(f"  ATENCIÓN: el precio de {moneda} no está aprobado; se repite el tamaño anterior.")
        if hoy["etiqueta"] == "agitado" != antes["etiqueta"]:
            print(f"  AVISO: {moneda} pasó a agitado.")
    return codigo


if __name__ == "__main__":
    sys.exit(main())
