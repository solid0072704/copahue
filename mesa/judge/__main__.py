"""python -m mesa.judge            muestra los veredictos, sin escribir nada
python -m mesa.judge --guardar  los guarda (lo usa el Chief, no el Judge)

Escribe mesa/reports/veredictos.csv (uno por cada fila de trials.csv) y winners.csv.
"""
import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path

from ..data import verificar
from ..lab import __main__ as lab
from . import juzgar

MESA = Path(__file__).parent.parent
REPORTES = MESA / "reports"
GANADORAS = ["regla", "version", "desde", "hasta", "operaciones", "sharpe", "t", "marca", "archivo"]


def desde_crudo():
    """Vuelve a revisar los datos crudos, sin usar lo que dejó el Data Agent."""
    config = json.loads((MESA / "data" / "config.json").read_text(encoding="utf-8"))
    precios, contado, funding, inicio = {}, {}, {}, {}
    for activo in config["activos"]:
        m, crudo = activo["moneda"], MESA / "data" / "crudo"
        filas = lab.leer(crudo / f"precio_{m}.csv")
        hasta = max(f["fecha"] for f in filas)
        segundas = {f: lab.leer(crudo / f"{f}_{m}.csv") for f in verificar.PRIORIDAD}
        limpias, _ = verificar.verificar_precios(filas, segundas, config, hasta, activo["baja"])
        precios[m] = {f["fecha"]: {c: float(f[c]) for c in ("apertura", "maximo", "minimo", "cierre")}
                      for f in limpias}
        inicio[m] = min(f["fecha"] for f in limpias if f["con_operaciones"])
        contado[m] = {f["fecha"]: {"cierre": float(f["segundo_cierre"])} for f in limpias}
        pagos, _ = verificar.verificar_funding(lab.leer(crudo / f"funding_{m}.csv"),
                                               min(hasta, activo["baja"] or hasta))
        funding[m] = {f["fecha"]: float(f["funding_dia"]) for f in pagos}
    return lab.Datos(precios, contado, funding, inicio)


def main():
    config = json.loads((lab.LAB / "config.json").read_text(encoding="utf-8"))
    trials = lab.leer(lab.TRIALS)
    descartadas = juzgar.contar_descartadas((REPORTES / "ideas_descartadas.md").read_text(encoding="utf-8"))
    n = juzgar.contar_reglas(trials, descartadas)
    datos = desde_crudo()
    print(f"Reglas probadas: {n}. Marca: t de {juzgar.marca(n):.2f} o más.\n")

    modulos = {}
    for ruta in sorted((lab.LAB / "strategies").glob("[!_]*.py")):
        modulo = importlib.import_module(f"mesa.lab.strategies.{ruta.stem}")
        modulos[modulo.NOMBRE, hashlib.sha256(ruta.read_bytes()).hexdigest()[:10]] = modulo, ruta

    # Se juzga la última corrida válida de cada versión; las demás filas heredan el veredicto.
    ultima = {(f["regla"], f["version"]): (linea, f) for linea, f in enumerate(trials, 2)
              if f["tipo"] == "revision" and not f["motor"].startswith("error")}
    veredictos, ganadoras = {}, []
    for clave in sorted({(f["regla"], f["version"]) for f in trials if f["version"] != "-"}):
        if clave not in modulos:
            veredictos[clave] = "RECHAZADA", "esa versión ya no existe y no se puede repetir"
        elif clave not in ultima:
            veredictos[clave] = "RECHAZADA", "no tiene una corrida de revisión válida"
        else:
            (modulo, ruta), (linea, fila) = modulos[clave], ultima[clave]
            veredicto, motivos, m = juzgar.juzgar(modulo, fila, lab.universo(modulo, datos), config, n)
            veredictos[clave] = veredicto, "; ".join(motivos) or "cumple los 7 criterios"
            print(f"{veredicto}: {clave[0]} (trials.csv, línea {linea}; {ruta.relative_to(MESA.parent)})")
            for motivo in motivos:
                print(f"  - {motivo}")
            if veredicto == "ACEPTADA":
                ganadoras.append(dict(zip(GANADORAS, [
                    *clave, fila["desde"], fila["hasta"], m["operaciones"], f"{m['sharpe']:.2f}",
                    f"{m['t']:.2f}", f"{juzgar.marca(n):.2f}", ruta.relative_to(MESA.parent)])))
    print(f"\nAceptadas: {len(ganadoras)} de {len(veredictos)}.")

    if "--guardar" in sys.argv:
        with open(REPORTES / "veredictos.csv", "w", newline="", encoding="utf-8") as archivo:
            salida = csv.writer(archivo, lineterminator="\n")
            salida.writerow(["linea_trials", "regla", "version", "tipo", "veredicto", "motivo"])
            for linea, f in enumerate(trials, 2):
                if f["motor"].startswith("error"):
                    final = "ANULADA", f["motor"]
                elif f["version"] == "-":
                    final = "REFERENCIA", "no es una regla"
                else:
                    final = veredictos[f["regla"], f["version"]]
                salida.writerow([linea, f["regla"], f["version"], f["tipo"], *final])
        with open(REPORTES / "winners.csv", "w", newline="", encoding="utf-8") as archivo:
            salida = csv.DictWriter(archivo, GANADORAS, lineterminator="\n")
            salida.writeheader()
            salida.writerows(ganadoras)
        print("Guardado en mesa/reports/veredictos.csv y winners.csv.")


if __name__ == "__main__":
    main()
