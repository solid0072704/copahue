"""Regla 4 de ideas.md: brecha ETH/BTC contra sus 365 días previos.

Entra sobre 2 desviaciones, sale cuando la brecha se cierra, stop en 3,5.
Tras un stop, espera a que la brecha vuelva bajo 2.
"""
import math

from ..motor import Pierna, Regla, sumar

NOMBRE, DATO_LIMITANTE = "pares", "precio"
MINIMO_DIAS = 243  # dos tercios de la ventana: hay días bloqueados


def crear(a, b, pagos_a, pagos_b):
    comunes = sorted(set(a) & set(b))
    brecha = {d: math.log(a[d]["cierre"] / b[d]["cierre"]) for d in comunes}
    estado = {"espera": False}

    def decidir(dia, posicion, entrada):
        previos = [brecha[d] for d in (sumar(dia, -i) for i in range(1, 366)) if d in brecha]
        if sumar(dia, -365) < comunes[0] or len(previos) < MINIMO_DIAS:
            return None
        media = sum(previos) / len(previos)
        z = (brecha[dia] - media) / math.sqrt(sum((v - media) ** 2 for v in previos) / (len(previos) - 1))
        if abs(z) < 2:
            estado["espera"] = False
        if posicion:
            if abs(z) >= 3.5:
                estado["espera"] = True
                return 0
            return 0 if z * posicion >= 0 else None
        if 2 < abs(z) < 3.5 and not estado["espera"]:
            return -1 if z > 0 else 1
        return 0

    return Regla([Pierna(a, .5, 1, pagos_a), Pierna(b, .5, -1, pagos_b)], decidir, None, "apertura")


def reglas(datos):
    p, f = datos.precios, datos.funding
    return [crear(p["ETH"], p["BTC"], f["ETH"], f["BTC"])]
