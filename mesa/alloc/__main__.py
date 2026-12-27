"""python -m mesa.alloc            calcula el reparto; las bajas se aplican solas
python -m mesa.alloc --aprobar  además aplica las alzas (solo con el OK de la persona dueña)

Lee winners.csv y regime.csv. Escribe mesa/reports/allocation.csv, el plan que lee el
motor de órdenes, y allocation.md, la explicación.
"""
import csv
import hashlib
import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ..lab import __main__ as lab
from ..lab.motor import medir
from .repartir import aplicar_aprobacion, media, repartir, riesgo_conjunto

REPORTES = lab.MESA / "reports"
PLAN = REPORTES / "allocation.csv"
COLUMNAS = ["fecha", "regla", "version", "parte_aprobada_pct", "tamano_regime_pct", "parte_final_pct",
            "propuesta_pct"]
EFECTIVO = "EFECTIVO"


def tamanos(filas, hoy):
    """Tamaño vigente por moneda. Una fila vencida o sin precio aprobado vale 0."""
    ultimas = {}
    for f in filas:
        if f["vale_desde"] <= hoy:
            ultimas[f["moneda"]] = f
    return {m: float(f["tamano_pct"]) / 100 if f["vale_desde"] == hoy and f["precio_aprobado"] == "1"
            else 0.0 for m, f in ultimas.items()}


def cargar_reglas(ganadoras):
    """{(regla, versión): módulo}, solo si el archivo es exactamente el que aprobó el Judge."""
    modulos = {}
    for ruta in sorted((lab.LAB / "strategies").glob("[!_]*.py")):
        version = hashlib.sha256(ruta.read_bytes()).hexdigest()[:10]
        modulo = importlib.import_module(f"mesa.lab.strategies.{ruta.stem}")
        modulos[modulo.NOMBRE, version] = modulo
    return {(g["regla"], g["version"]): modulos.get((g["regla"], g["version"])) for g in ganadoras}


def pct(x):
    return f"{x * 100:.1f}%".replace(".", ",")


def planificar(ganadoras, modulos, datos, regimen, plan_previo, hoy, config, config_lab, aprobar):
    """Devuelve (filas del plan, texto de la explicación)."""
    series, resultados, avisos = {}, {}, []
    for g in ganadoras:
        clave = g["regla"], g["version"]
        if not modulos.get(clave):
            avisos.append(f"{clave[0]}: su archivo cambió después de que el Judge lo aprobó. Recibe 0%.")
            continue
        universo = lab.universo(modulos[clave], datos)
        resultados[clave] = lab.probar(modulos[clave].reglas(universo), g["desde"], g["hasta"], config_lab)
        series[clave] = resultados[clave].exceso
    partes, detalle = repartir(series, config) if series else ({}, None)
    aprobadas = {(f["regla"], f["version"]): float(f["parte_aprobada_pct"]) / 100
                 for f in plan_previo if f["regla"] != EFECTIVO}
    vigentes = dict(partes) if aprobar else aplicar_aprobacion(partes, aprobadas)

    vivos = tamanos(regimen, hoy)
    filas, lineas, finales = [], [], {}
    for clave in sorted(partes):
        monedas = [m for m in lab.universo(modulos[clave], datos).precios if m in vivos
                   and m not in config.get("retiradas", ())]
        tamano = media([vivos[m] for m in monedas]) if monedas else 0.0
        finales[clave] = vigentes[clave] * tamano
        filas.append([hoy, *clave, vigentes[clave], tamano, finales[clave], partes[clave]])
        d = detalle["reglas"][clave]
        junto = f"; comparte puesto con {', '.join(m[0] for m in d['grupo'])}" if d.get("grupo") else ""
        lineas.append(f"- **{clave[0]}**: {pct(finales[clave])}. Parte aprobada {pct(vigentes[clave])} "
                      f"(límite: {d['limite']}{junto}) por tamaño del Regime {pct(tamano)}.")
        if tamano == 0:
            avisos.append(f"{clave[0]}: el Regime no tiene un tamaño vigente para hoy. Recibe 0%.")
    libre = 1.0 - sum(finales.values())
    filas.append([hoy, EFECTIVO, "-", "", "", libre, ""])
    suben = [c for c in partes if partes[c] > vigentes[c] + 1e-6]

    texto = ["# Reparto del dinero", "", f"Fecha: {hoy}. En efectivo: **{pct(libre)}**.", ""]
    if not ganadoras:
        texto += ["`winners.csv` está vacío: el Judge no ha aprobado ninguna regla, así que todo "
                  "queda en efectivo.", ""]
    texto += lineas + [""] if lineas else []
    if suben:
        texto += ["## Espera tu OK", "", *(f"- {c[0]}: subir de {pct(vigentes[c])} a {pct(partes[c])}, "
                                           "antes del Regime." for c in sorted(suben)), ""]
    if series:
        vols, corr = detalle["vols"], detalle["correlaciones"]
        peor = sum(finales[c] * medir(resultados[c])["peor_caida"] for c in finales)
        texto += ["## Si todo cae junto", "",
                  f"- Movimiento anual esperado: {pct(riesgo_conjunto(finales, vols, corr))}.",
                  "- Movimiento anual si todas se mueven juntas: "
                  f"{pct(sum(finales[c] * vols[c] for c in finales))}.",
                  f"- Pérdida si todas repiten su peor caída a la vez: {pct(peor)} de la cuenta.", ""]
    if avisos:
        texto += ["## Avisos", "", *(f"- {a}" for a in avisos), ""]
    return filas, "\n".join(texto)


def main():
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    config_lab = json.loads((lab.LAB / "config.json").read_text(encoding="utf-8"))
    activos = json.loads((lab.MESA / "data" / "config.json").read_text(encoding="utf-8"))["activos"]
    hoy = datetime.now(timezone.utc).date().isoformat()
    config["retiradas"] = [a["moneda"] for a in activos if a["baja"] and a["baja"] < hoy]
    ganadoras = lab.leer(REPORTES / "winners.csv")
    datos = lab.cargar() if ganadoras else None
    filas, texto = planificar(ganadoras, cargar_reglas(ganadoras), datos,
                              lab.leer(REPORTES / "regime.csv"), lab.leer(PLAN) if PLAN.exists() else [],
                              hoy, config, config_lab, "--aprobar" in sys.argv)
    with open(PLAN, "w", newline="", encoding="utf-8") as archivo:
        salida = csv.writer(archivo, lineterminator="\n")
        salida.writerow(COLUMNAS)
        for fila in filas:
            salida.writerow([f"{x * 100:.4f}" if isinstance(x, float) else x for x in fila])
    (REPORTES / "allocation.md").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
