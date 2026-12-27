"""Regla 2 de ideas.md: el domingo, comprar si subió en los últimos 7 días; si no, efectivo. Stop 10%."""
from datetime import date

from ..motor import Pierna, Regla, sumar

NOMBRE, DATO_LIMITANTE = "momentum semanal", "precio"


def crear(precios, pagos):
    def decidir(dia, posicion, entrada):
        antes = precios.get(sumar(dia, -7))
        if date.fromisoformat(dia).weekday() != 6 or not antes:
            return None
        return int(precios[dia]["cierre"] > antes["cierre"])
    return Regla([Pierna(precios, 1, 1, pagos)], decidir, 0.10, "apertura")


def reglas(datos):
    return [crear(datos.precios[m], datos.funding[m]) for m in datos.precios]
