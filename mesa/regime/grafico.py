"""Gráfico de los últimos 12 meses en un HTML que se abre solo, sin internet."""
import json
from pathlib import Path

PLANTILLA = Path(__file__).with_name("grafico.html")


def crear(series, config, destino):
    """`series`: {moneda: filas de calcular()}."""
    datos = {m: [[f["fecha"], round(f["volatilidad"] * 100, 1), round(f["tamano"] * 100, 1),
                  f["etiqueta"], f["precio_aprobado"]] for f in filas[-365:]]
             for m, filas in series.items()}
    html = PLANTILLA.read_text(encoding="utf-8")
    html = html.replace("/*DATOS*/null", json.dumps(datos, ensure_ascii=False))
    html = html.replace("/*CONFIG*/null", json.dumps(config))
    Path(destino).write_text(html, encoding="utf-8")
