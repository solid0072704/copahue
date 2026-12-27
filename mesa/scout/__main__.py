"""python -m mesa.scout: mide las reglas del Scout y escribe mesa/reports/scout.csv."""
import csv
from pathlib import Path

from . import filtro

MESA = Path(__file__).parent.parent
SALIDA = MESA / "reports" / "scout.csv"
COLUMNAS = ["regla", "mercado", "desde", "hasta", "operaciones", "stops", "aciertos_pct",
            "bruto_pct", "costo_pct", "neto_pct", "error_estandar_pct", "veredicto"]


def leer(nombre):
    with open(MESA / "data" / "clean" / nombre, newline="", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def main():
    precios = {m: {f["fecha"]: {c: float(f[c]) for c in ("apertura", "maximo", "minimo", "cierre")}
                   for f in leer(f"precio_{m}.csv")} for m in ("BTC", "ETH")}
    pagos = {m: {f["fecha"]: float(f["funding_dia"]) for f in leer(f"funding_{m}.csv")}
             for m in ("BTC", "ETH")}
    fin_p = filtro.fin_practica(max(min(p) for p in precios.values()))
    fin_f = filtro.fin_practica(max(min(p) for p in pagos.values()))
    p = {m: filtro.recortar(s, fin_p) for m, s in precios.items()}
    f = {m: filtro.recortar(s, fin_f) for m, s in pagos.items()}

    casos = []
    for m in ("BTC", "ETH"):
        casos.append(("tendencia", m, min(p[m]), fin_p, filtro.tendencia(p[m])))
        casos.append(("funding", m, min(f[m]), fin_f, filtro.funding(f[m], precios[m])))
        casos.append(("momentum semanal", m, min(p[m]), fin_p, filtro.momentum_semanal(p[m])))
    casos.append(("pares", "ETH/BTC", min(p["BTC"]), fin_p, filtro.pares(p["ETH"], p["BTC"])))
    casos.append(("reversión", "ETH/BTC", min(p["BTC"]), fin_p, filtro.reversion(p["ETH"], p["BTC"])))

    grupos = {}
    for regla, _, desde, hasta, ops in casos:
        grupos.setdefault(regla, []).append((desde, hasta, ops))
    for regla, partes in grupos.items():
        if len(partes) > 1:  # el veredicto es por regla, no por moneda
            casos.append((regla, "TOTAL", partes[0][0], partes[0][1], sum((x[2] for x in partes), [])))

    def pct(x):
        return "" if x is None else f"{x * 100:.2f}"

    filas = []
    for regla, mercado, desde, hasta, ops in sorted(casos, key=lambda c: (c[0], c[1])):
        r = filtro.resumir(ops)
        parte = mercado in ("BTC", "ETH")
        filas.append(dict(zip(COLUMNAS, [
            regla, mercado, desde, hasta, r["operaciones"], sum(o.motivo == "stop" for o in ops),
            pct(r["aciertos"]), pct(r["bruto"]), pct(2 * filtro.COSTO_LADO), pct(r["neto"]),
            pct(r["error"]), "ver TOTAL" if parte else r["veredicto"]])))
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    with open(SALIDA, "w", newline="", encoding="utf-8") as archivo:
        salida = csv.DictWriter(archivo, COLUMNAS, lineterminator="\n")
        salida.writeheader()
        salida.writerows(filas)
    print(SALIDA.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
