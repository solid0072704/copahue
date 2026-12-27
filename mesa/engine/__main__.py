"""python -m mesa.engine: una pasada del motor sobre la cuenta en papel.

Lee allocation.csv, pide permiso al Guard para cada orden y escribe en mesa/reports/:
fills.csv (cada ejecución), cuenta.csv (valor diario), cuenta_papel.json y ejecucion.md.
"""
import csv
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

from ..alloc.__main__ import cargar_reglas
from ..lab import __main__ as lab
from ..risk import guard, huella
from .mercado import Mercado
from .motor import Motor, fecha
from .papel import CuentaPapel
from .senales import objetivos

REPORTES = lab.MESA / "reports"


def leer(nombre):
    ruta = REPORTES / nombre
    return lab.leer(ruta) if ruta.exists() else []


def main():
    if not huella.intacta():
        print("PARADO: mesa/risk/ no coincide con su huella sellada. No se envió ninguna orden.")
        return 1
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    mercado = Mercado()
    hoy = fecha(mercado.ahora())
    ayer = (date.fromisoformat(hoy) - timedelta(days=1)).isoformat()

    ganadoras, plan = leer("winners.csv"), leer("allocation.csv")
    con_dinero = any(f["regla"] != "EFECTIVO" and float(f["parte_final_pct"]) > 0 for f in plan)
    metas, avisos, congelar = {}, [], False
    if con_dinero:
        metas, avisos, congelar = objetivos(plan, cargar_reglas(ganadoras),
                                  {(g["regla"], g["version"]): g["desde"] for g in ganadoras},
                                  lab.cargar(), hoy, ayer)
    historia = [{"fecha": f["fecha"], "valor": float(f["valor"]), "maximo": float(f["maximo"])}
                for f in leer("cuenta.csv")]
    vols = {f["moneda"]: float(f["volatilidad_pct"]) / 100 / math.sqrt(365) for f in leer("regime.csv")}
    motor = Motor(CuentaPapel(REPORTES / "cuenta_papel.json", mercado, config), mercado, config, historia,
                  vols, guard.KILL, guard.BITACORA)
    try:
        cuenta = motor.correr(metas, congelar)
    finally:
        motor.anotar_ejecuciones(REPORTES / "fills.csv")

    historia = [h for h in historia if h["fecha"] != hoy] + [
        {"fecha": hoy, "valor": cuenta.valor, "maximo": cuenta.maximo}]
    with open(REPORTES / "cuenta.csv", "w", newline="", encoding="utf-8") as archivo:
        salida = csv.writer(archivo, lineterminator="\n")
        salida.writerow(["fecha", "valor", "maximo"])
        salida.writerows([h["fecha"], f"{h['valor']:.6f}", f"{h['maximo']:.6f}"] for h in historia)
    notas = avisos + motor.notas or ["No había nada que comprar ni vender."]
    texto = "\n".join([
        "# Motor de órdenes", "", f"Fecha: {hoy}. Cuenta en papel: **US${cuenta.valor:.2f}** (dinero ficticio).",
        "", *(f"- {n}" for n in notas), "", f"Posiciones abiertas: {len(cuenta.posiciones)}.",
        *(f"- {p.moneda}: {'compra' if p.lado > 0 else 'corto'} de {p.cantidad:g} a {p.precio:g}, "
          f"stop en {p.stop}." for p in cuenta.posiciones), ""])
    (REPORTES / "ejecucion.md").write_text(texto, encoding="utf-8")
    print(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
