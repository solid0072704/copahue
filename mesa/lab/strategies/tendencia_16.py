"""Regla 6: el último día del mes, comprar cada moneda que subió en 365 días y vender en corto la que bajó.

Un dieciseisavo del capital por moneda. Stop de 20% por moneda; después, esperar la revisión mensual.
"""
from ..cartera import ReglaCartera, listadas
from ..motor import sumar

NOMBRE, DATO_LIMITANTE, MONEDAS, PRIMERO = "tendencia 16", "precio", "todas", "2021-09-01"


def reglas(datos):
    parte = 1 / len(datos.precios)

    def decidir(dia, posiciones):
        if sumar(dia, 1)[8:] != "01":
            return None
        antes = sumar(dia, -365)
        return {m: parte if datos.precios[m][dia]["cierre"] > datos.precios[m][antes]["cierre"] else -parte
                for m in listadas(datos, dia) if antes in datos.precios[m]}
    return [ReglaCartera(datos, decidir, stop=.20)]
