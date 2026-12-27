"""Regla 3 de ideas.md: el último día del mes, comprar si subió en 365 días; vender en corto si bajó. Stop 20%."""
from ..motor import Pierna, Regla, sumar

NOMBRE, DATO_LIMITANTE = "tendencia", "precio"


def crear(precios, pagos):
    def decidir(dia, posicion, entrada):
        antes = precios.get(sumar(dia, -365))
        if sumar(dia, 1)[8:] != "01" or not antes:
            return None
        cierre = precios[dia]["cierre"]
        return (cierre > antes["cierre"]) - (cierre < antes["cierre"])
    return Regla([Pierna(precios, 1, 1, pagos)], decidir, 0.20, "apertura")


def reglas(datos):
    return [crear(datos.precios[m], datos.funding[m]) for m in datos.precios]
