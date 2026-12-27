"""Guard: decide si una orden puede salir. Código simple, sin IA.

Toda orden pasa por `autorizar`. Si falla una revisión, falta un dato o hay un error,
la respuesta es no. Las cantidades son positivas; `lado` es 1 (compra) o -1 (venta).
"""
import csv
import json
import math
import time
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent
KILL = AQUI.parent / "KILL"
BITACORA = AQUI.parent / "reports" / "guard.csv"
MARGEN = 1e-9  # redondeo de decimales

Orden = namedtuple("Orden", "id moneda lado cantidad entrada stop")
Precio = namedtuple("Precio", "moneda valor momento")  # momento: segundos desde 1970, UTC
# Incluir también las órdenes ya enviadas que todavía no se ejecutan.
Posicion = namedtuple("Posicion", "moneda lado cantidad precio stop")
Cuenta = namedtuple("Cuenta", "valor maximo inicio_dia dia momento posiciones")
Decision = namedtuple("Decision", "aprobada motivos")


def cargar_limites():
    return json.loads((AQUI / "limites.json").read_text(encoding="utf-8"))


def positivo(*valores):
    return all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in valores)


def caida(cuenta):
    return 1 - cuenta.valor / max(cuenta.maximo, cuenta.valor)


def factor(baja, limites):
    """Con la cuenta en baja se arriesga menos: la mitad, un cuarto, nada."""
    for limite, parte in (("caida_parar", 0.0), ("caida_cuarto", .25), ("caida_mitad", .5)):
        if baja >= limites[limite] - MARGEN:
            return parte
    return 1.0


def riesgo(p):
    """Lo que se pierde si la posición llega a su stop. Sin stop válido, no hay límite."""
    if not positivo(p.stop):
        return math.inf
    return max(0.0, p.lado * (p.precio - p.stop)) * p.cantidad


def tamano(cuenta, entrada, stop, limites, decimales):
    """Cantidad que pierde justo el máximo al tocar el stop, redondeada hacia abajo."""
    dinero = cuenta.valor * limites["riesgo_por_operacion"] * factor(caida(cuenta), limites)
    return math.floor(dinero / abs(entrada - stop) * 10 ** decimales) / 10 ** decimales


def solo_reduce(orden, cuenta):
    contraria = sum(p.cantidad for p in cuenta.posiciones
                    if p.moneda == orden.moneda and p.lado == -orden.lado)
    return orden.cantidad <= contraria * (1 + MARGEN)


def revisar(orden, cuenta, precio, limites, hay_kill, ahora):
    """Lista de motivos para rechazar. Vacía: la orden puede salir."""
    if not (positivo(orden.cantidad, orden.entrada, precio.valor, precio.momento, cuenta.valor,
                     cuenta.maximo, cuenta.inicio_dia, cuenta.momento)
            and orden.lado in (1, -1) and precio.moneda == orden.moneda and orden.id
            and all(p.lado in (1, -1) and positivo(p.cantidad, p.precio) for p in cuenta.posiciones)):
        return ["datos: falta un dato o no es válido"]
    motivos = []

    # Estas dos valen para cualquier orden, también para cerrar.
    if hay_kill:
        motivos.append("1 KILL: existe el archivo de parada")
    for nombre, momento in (("el precio", precio.momento), ("la lectura de la cuenta", cuenta.momento)):
        if not -5 <= ahora - momento < limites["segundos_precio"]:
            motivos.append(f"7 precio viejo: {nombre} tiene {ahora - momento:.0f} segundos")
    if solo_reduce(orden, cuenta):
        return motivos

    # 3. Stop en el lado correcto: bajo el precio si compra, sobre el precio si vende.
    con_stop = positivo(orden.stop) and orden.lado * (orden.entrada - orden.stop) > 0 \
        and orden.lado * (precio.valor - orden.stop) > 0
    if not con_stop:
        motivos.append("3 stop: la orden no trae un stop válido")

    # 4 y 5. Pérdida del día y caída desde el máximo.
    if cuenta.dia != datetime.fromtimestamp(ahora, timezone.utc).date().isoformat():
        motivos.append("4 pérdida del día: el valor inicial es de otro día")
    del_dia = 1 - cuenta.valor / cuenta.inicio_dia
    if del_dia >= limites["perdida_diaria"] - MARGEN:
        motivos.append(f"4 pérdida del día: {del_dia:.2%}")
    baja = caida(cuenta)
    parte = factor(baja, limites)
    if parte == 0:
        motivos.append(f"5 caída desde el máximo: {baja:.2%}")

    # 2 y 6. Riesgo de esta moneda y riesgo de todo lo abierto.
    if con_stop:
        nuevo = orden.lado * (orden.entrada - orden.stop) * orden.cantidad
        moneda = nuevo + sum(riesgo(p) for p in cuenta.posiciones
                             if p.moneda == orden.moneda and p.lado == orden.lado)
        permitido = cuenta.valor * limites["riesgo_por_operacion"] * parte
        if parte and moneda > permitido * (1 + MARGEN):
            motivos.append(f"2 riesgo: perdería {moneda:.2f} al stop y el máximo es {permitido:.2f}")
        total = nuevo + sum(riesgo(p) for p in cuenta.posiciones)
        permitido = cuenta.valor * limites["riesgo_abierto_total"]
        if total > permitido * (1 + MARGEN):
            motivos.append(f"6 riesgo total: {total:.2f} y el máximo es {permitido:.2f}")

    # 8. Sin deuda: todo lo abierto cabe en la cuenta.
    expuesto = orden.cantidad * orden.entrada + sum(p.cantidad * p.precio for p in cuenta.posiciones)
    permitido = cuenta.valor * limites["exposicion_total"]
    if expuesto > permitido * (1 + MARGEN):
        motivos.append(f"8 deuda: posiciones por {expuesto:.2f} y el máximo es {permitido:.2f}")
    return motivos


def anotar(ruta, fila):
    nueva = not ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8") as archivo:
        salida = csv.writer(archivo, lineterminator="\n")
        if nueva:
            salida.writerow(["momento_utc", "orden", "moneda", "lado", "cantidad", "entrada", "stop",
                             "resultado", "motivos"])
        salida.writerow(fila)


def autorizar(orden, cuenta, precio, ahora=None, kill=KILL, bitacora=BITACORA):
    """La única puerta. Anota cada decisión; si no puede decidir o anotar, rechaza."""
    try:
        ahora = time.time() if ahora is None else ahora
        limites = cargar_limites()
        motivos = revisar(orden, cuenta, precio, limites, kill.exists(), ahora)
        # Tras una caída de 15% la mesa queda parada hasta que la persona dueña borre KILL.
        if any(m.startswith("5 ") for m in motivos) and not kill.exists():
            kill.write_text(f"Caída de {caida(cuenta):.2%} desde el máximo. "
                            "Solo la persona dueña borra este archivo.\n", encoding="utf-8")
        momento = datetime.fromtimestamp(ahora, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        anotar(bitacora, [momento, *orden, "RECHAZADA" if motivos else "APROBADA", "; ".join(motivos)])
        return Decision(not motivos, motivos)
    except Exception as error:  # ante cualquier falla, no se opera
        return Decision(False, [f"error: {type(error).__name__}: {error}"])
