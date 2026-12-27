"""Tester Agent: python -m mesa.lab

Prueba cada regla de mesa/lab/strategies/ y agrega una fila por corrida a
mesa/reports/trials.csv. Ese archivo solo crece: nunca se borra una prueba fallida.
"""
import calendar
import csv
import hashlib
import importlib
import json
from collections import namedtuple
from datetime import date, datetime, timezone
from pathlib import Path

from .cartera import ReglaCartera, correr_cartera
from .motor import Pierna, Regla, combinar, correr, medir, sumar

LAB = Path(__file__).parent
MESA = LAB.parent
TRIALS = MESA / "reports" / "trials.csv"
COLUMNAS = ["corrida_utc", "regla", "version", "tipo", "desde", "hasta", "dias", "operaciones",
            "retorno_anual_pct", "volatilidad_pct", "sharpe", "t", "peor_caida_pct", "efectivo_pct", "motor"]
# inicio: primer día con operaciones propias en el exchange, por moneda.
Datos = namedtuple("Datos", "precios contado funding inicio", defaults=({},))
ORIGINALES = ("BTC", "ETH")


def leer(ruta):
    with open(ruta, newline="", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def cargar(con_bloqueados=False):
    precios, contado, funding, inicio = {}, {}, {}, {}
    activos = json.loads((MESA / "data" / "config.json").read_text(encoding="utf-8"))["activos"]
    for moneda in (a["moneda"] for a in activos):
        filas = leer(MESA / "data" / "clean" / f"precio_{moneda}.csv")
        inicio[moneda] = min(f["fecha"] for f in filas if f["con_operaciones"] == "1")
        if con_bloqueados:  # solo para medir cuánto pesa su ausencia, nunca para aprobar
            filas += [f for f in leer(MESA / "data" / "blocked" / f"precio_{moneda}.csv")
                      if f["revision"] in ("3", "4") and f["segundo_cierre"]]
        filas.sort(key=lambda f: f["fecha"])
        precios[moneda] = {f["fecha"]: {c: float(f[c]) for c in ("apertura", "maximo", "minimo", "cierre")}
                           for f in filas}
        contado[moneda] = {f["fecha"]: {"cierre": float(f["segundo_cierre"])} for f in filas}
        funding[moneda] = {f["fecha"]: float(f["funding_dia"])
                           for f in leer(MESA / "data" / "clean" / f"funding_{moneda}.csv")}
    return Datos(precios, contado, funding, inicio)


def universo(modulo, datos):
    """Las primeras reglas usan BTC y ETH; las que dicen MONEDAS = "todas", el grupo completo."""
    if getattr(modulo, "MONEDAS", None) == "todas":
        return datos
    return Datos(*({m: s[m] for m in ORIGINALES if m in s} for s in datos))


def primer_dia(modulo, datos):
    series = datos.funding if modulo.DATO_LIMITANTE == "funding" else datos.precios
    return getattr(modulo, "PRIMERO", None) or max(min(s) for s in series.values())


def sumar_meses(dia, meses):
    d = date.fromisoformat(dia)
    total = d.month - 1 + meses
    anio, mes = d.year + total // 12, total % 12 + 1
    return d.replace(year=anio, month=mes, day=min(d.day, calendar.monthrange(anio, mes)[1])).isoformat()


def revisiones(primero, config):
    """Tramos de revisión: 24 meses de práctica, 5 días de separación, 6 de revisión, y avanzar.
    Terminan el día antes de la segunda revisión."""
    fin, tramos, i = sumar(config["segunda_revision_desde"], -1), [], 0
    while True:
        meses = config["meses_practica"] + i * config["meses_revision"]
        desde = sumar(sumar_meses(primero, meses), config["dias_separacion"])
        hasta = sumar(sumar(sumar_meses(primero, meses + config["meses_revision"]),
                            config["dias_separacion"]), -1)
        if desde > fin:
            return tramos
        tramos.append((desde, min(hasta, fin)))
        i += 1


def comprar_y_mantener(datos):
    """La moneda al contado: no paga funding."""
    return [Regla([Pierna(datos.precios[m], 1, 1, None)], lambda *_: 1, None, "apertura")
            for m in datos.precios]


def simular(regla, *argumentos):
    return (correr_cartera if isinstance(regla, ReglaCartera) else correr)(regla, *argumentos)


def probar(reglas, desde, hasta, config, **cambios):
    c = {**config, **cambios}
    return combinar([simular(r, desde, hasta, c["costo_por_lado"], c["efectivo_anual"]) for r in reglas])


def main():
    config = json.loads((LAB / "config.json").read_text(encoding="utf-8"))
    completos, con_bloqueados = cargar(), cargar(con_bloqueados=True)
    ahora = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ultimo = min(max(completos.precios[m]) for m in ORIGINALES)
    segunda = config["segunda_revision_desde"]
    motor = hashlib.sha256((LAB / "motor.py").read_bytes() + (LAB / "cartera.py").read_bytes()).hexdigest()[:10]
    filas = []

    def anotar(regla, version, tipo, desde, hasta, resultado, efectivo=config["efectivo_anual"]):
        m = medir(resultado)
        texto = lambda v, por=1: "" if v is None else f"{v * por:.2f}"
        filas.append(dict(zip(COLUMNAS, [
            ahora, regla, version, tipo, desde, hasta, m["dias"], m["operaciones"],
            texto(m["retorno_anual"], 100), texto(m["volatilidad"], 100), texto(m["sharpe"]),
            texto(m["t"]), texto(m["peor_caida"], 100), texto(efectivo, 100), motor])))

    for ruta in sorted((LAB / "strategies").glob("[!_]*.py")):
        modulo = importlib.import_module(f"mesa.lab.strategies.{ruta.stem}")
        version = hashlib.sha256(ruta.read_bytes()).hexdigest()[:10]
        datos, todos = universo(modulo, completos), universo(modulo, con_bloqueados)
        tramos = revisiones(primer_dia(modulo, datos), config)
        desde, hasta = tramos[0][0], tramos[-1][1]
        if hasattr(modulo, "PRIMERO"):
            # Contexto: antes del listado los precios son de referencia y no había funding.
            anotar(modulo.NOMBRE, version, "practica", modulo.PRIMERO,
                   sumar(sumar_meses(modulo.PRIMERO, config["meses_practica"]), -1),
                   probar(modulo.reglas(datos._replace(inicio={})), modulo.PRIMERO,
                          sumar(sumar_meses(modulo.PRIMERO, config["meses_practica"]), -1), config))
        # Los números de las reglas son fijos, así que los tramos seguidos se corren unidos.
        unido = probar(modulo.reglas(datos), desde, hasta, config)
        anotar(modulo.NOMBRE, version, "revision", desde, hasta, unido)
        for a, b in tramos:
            parte = unido._replace(
                retornos={d: r for d, r in unido.retornos.items() if a <= d <= b},
                exceso={d: r for d, r in unido.exceso.items() if a <= d <= b},
                operaciones=[o for o in unido.operaciones if a <= o.entrada <= b])
            anotar(modulo.NOMBRE, version, "tramo", a, b, parte)
        if segunda <= ultimo:
            anotar(modulo.NOMBRE, version, "segunda revision", segunda, ultimo,
                   probar(modulo.reglas(datos), segunda, ultimo, config))
        anotar(modulo.NOMBRE, version, "sensibilidad: con dias bloqueados", desde, hasta,
               probar(modulo.reglas(todos), desde, hasta, config))
        anotar(modulo.NOMBRE, version, "sensibilidad: efectivo 0%", desde, hasta,
               probar(modulo.reglas(datos), desde, hasta, config, efectivo_anual=0.0), 0.0)
        anotar("comprar y mantener", "-", f"referencia de {modulo.NOMBRE}", desde, hasta,
               probar(comprar_y_mantener(datos), desde, hasta, config))

    nuevo = not TRIALS.exists()
    TRIALS.parent.mkdir(parents=True, exist_ok=True)
    with open(TRIALS, "a", newline="", encoding="utf-8") as archivo:
        salida = csv.DictWriter(archivo, COLUMNAS, lineterminator="\n")
        if nuevo:
            salida.writeheader()
        salida.writerows(filas)
    for f in filas:
        print(f"{f['regla']:19}{f['tipo']:36}{f['desde']} {f['hasta']} op {f['operaciones']:>3} "
              f"anual {f['retorno_anual_pct']:>7}% vol {f['volatilidad_pct']:>6}% Sharpe {f['sharpe']:>6} "
              f"t {f['t']:>6} caída {f['peor_caida_pct']:>7}%")


if __name__ == "__main__":
    main()
