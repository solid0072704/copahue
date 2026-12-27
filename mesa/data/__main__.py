"""Data Agent: python -m mesa.data [--sin-descargar] [--solo-precios]

--solo-precios omite el funding, que es lo lento: segundos en vez de unos 40 minutos.

Descarga, revisa cada fila y escribe mesa/reports/data.md.
Termina con código 1 si el último día cerrado de alguna moneda no quedó aprobado.
"""
import json
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import recolectar, verificar
from .recolectar import COLUMNAS_FUNDING, COLUMNAS_PRECIO, escribir, leer, sello

CARPETA = Path(__file__).parent
INFORME = CARPETA.parent / "reports" / "data.md"
COMPARACION = ["segunda_fuente", "segundo_cierre", "diferencia_pct", "puntaje_atipico"]


def prueba_precio_falso(config):
    """Mete un 150 falso tras 99, 100, 100, 101 y 102, y confirma que se bloquea."""
    cierres = [99, 100, 100, 101, 102, 150]
    filas = [{"fecha": f"2025-01-0{i}", "apertura": c, "maximo": c, "minimo": c, "cierre": c,
              "operaciones": 1, "cierre_utc": f"2025-01-0{i + 1}T00:00:00Z", "fuente": "prueba",
              "descargado_utc": "2025-02-01T00:00:00Z"} for i, c in enumerate(cierres, 1)]
    segunda = {"coingecko": [{"fecha": f["fecha"], "cierre": min(f["cierre"], 102)} for f in filas]}
    limpias, bloqueadas = verificar.verificar_precios(filas, segunda, config, "2025-01-06")
    return len(limpias) == 5 and [f["cierre"] for f in bloqueadas] == [150]


def generalizar(motivo):
    """Junta en un solo motivo los textos que solo cambian en el número."""
    if "atípico" in motivo:
        return "precio atípico sin confirmar"
    if "difieren" in motivo:
        return "las fuentes difieren más de 0,5%"
    return motivo.split(":")[0]


def main():
    config = json.loads((CARPETA / "config.json").read_text(encoding="utf-8"))
    ahora = datetime.now(timezone.utc)
    hasta = (ahora.date() - timedelta(days=1)).isoformat()
    avisos, tabla, detalle, faltan = [], [], [], []
    con_funding = "--solo-precios" not in sys.argv
    if not con_funding:
        avisos.append("Corrida de solo precios: el funding no se actualizó ni se revisó.")

    for activo in config["activos"]:
        moneda = activo["moneda"]
        if "--sin-descargar" not in sys.argv:
            avisos += recolectar.recolectar(activo, CARPETA, ahora, con_funding)
        crudo = CARPETA / "crudo"
        filas = leer(crudo / f"precio_{moneda}.csv")
        segundas = {f: leer(crudo / f"{f}_{moneda}.csv") for f in verificar.PRIORIDAD}
        precios, malos = verificar.verificar_precios(filas, segundas, config, hasta, activo["baja"])

        escribir(CARPETA / "clean" / f"precio_{moneda}.csv",
                 COLUMNAS_PRECIO + COMPARACION + ["atipico_confirmado", "con_operaciones"], precios)
        escribir(CARPETA / "blocked" / f"precio_{moneda}.csv",
                 COLUMNAS_PRECIO + COMPARACION + ["revision", "motivo"], malos)
        revisados = [("Precio", precios, malos)]
        if con_funding:
            funding, malos_f = verificar.verificar_funding(
                leer(crudo / f"funding_{moneda}.csv"), min(hasta, activo["baja"] or hasta))
            escribir(CARPETA / "clean" / f"funding_{moneda}.csv",
                     ["fecha", "funding_dia", "pagos", "fuente", "segunda_fuente"], funding)
            escribir(CARPETA / "blocked" / f"funding_{moneda}.csv",
                     COLUMNAS_FUNDING + ["revision", "motivo"], malos_f)
            revisados.append(("Funding", funding, malos_f))

        for nombre, buenas, malas in revisados:
            rango = f"{buenas[0]['fecha']} a {buenas[-1]['fecha']}" if buenas else "nada aprobado"
            tabla.append(f"| {moneda} | {nombre} | {len(buenas) + len(malas)} | {len(buenas)} "
                         f"| {len(malas)} | {rango} |")
            for (rev, motivo), n in sorted(Counter(
                    (f["revision"], generalizar(f["motivo"])) for f in malas).items()):
                detalle.append(f"| {moneda} | {nombre} | {rev} | {motivo} | {n} |")
            if not activo["baja"] and (not buenas or buenas[-1]["fecha"] != hasta):
                faltan.append(f"{nombre.lower()} de {moneda}")
        confirmados = sum(f["atipico_confirmado"] for f in precios)
        propios = [f["fecha"] for f in precios if f["con_operaciones"]]
        avisos.append(f"{moneda}: {confirmados} cierres atípicos aprobados porque la segunda "
                      "fuente los confirmó.")
        if propios and propios[0] != precios[0]["fecha"]:
            avisos.append(f"{moneda}: antes del {propios[0]} Hyperliquid no tenía operaciones "
                          "propias; esos precios son de referencia y su volumen es 0 "
                          "(`con_operaciones` = 0).")

    falso = prueba_precio_falso(config)
    estado = ("Listo: el último día cerrado quedó aprobado en todas las monedas." if not faltan
              else f"ATENCIÓN: sin dato aprobado del {hasta} para {', '.join(faltan)}. "
                   "Nadie puede usar ese día.")
    lineas = [
        "# Data Agent: resumen diario", "",
        f"Generado: {sello(ahora)}. Último día cerrado: {hasta}.", "", f"**{estado}**", "",
        f"Prueba del precio falso de 150: **{'bloqueado' if falso else 'NO SE BLOQUEÓ'}**.", "",
        "## Filas revisadas", "",
        "| Moneda | Dato | Revisadas | Aprobadas | Bloqueadas | Período aprobado |",
        "|---|---|---:|---:|---:|---|", *tabla, "",
        "En funding, cada fila aprobada es un día completo.", "",
        "## Motivos de bloqueo", "",
        "| Moneda | Dato | Revisión | Motivo | Filas |", "|---|---|---:|---|---:|",
        *(detalle or ["| - | - | - | nada bloqueado | 0 |"]), "",
        "## Avisos", "", *(f"- {a}" for a in avisos),
        "- La segunda fuente confirma solo el cierre, no el máximo, el mínimo ni el volumen.",
        "- El funding no tiene segunda fuente (`segunda_fuente` = ninguna).", ""]
    INFORME.parent.mkdir(parents=True, exist_ok=True)
    INFORME.write_text("\n".join(lineas), encoding="utf-8")
    print("\n".join(lineas))
    return 0 if falso and not faltan else 1


if __name__ == "__main__":
    sys.exit(main())
