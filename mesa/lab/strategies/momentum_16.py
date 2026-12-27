"""Regla 7: cada domingo, comprar las monedas que subieron en 7 días; las demás, en efectivo.

Un dieciseisavo del capital por moneda. Stop de 10% por moneda.
"""
from ..cartera import ReglaCartera, es_domingo, listadas
from ..motor import sumar

NOMBRE, DATO_LIMITANTE, MONEDAS, PRIMERO = "momentum semanal 16", "precio", "todas", "2021-09-01"


def reglas(datos):
    parte = 1 / len(datos.precios)

    def decidir(dia, posiciones):
        if not es_domingo(dia):
            return None
        antes = sumar(dia, -7)
        return {m: parte if datos.precios[m][dia]["cierre"] > datos.precios[m][antes]["cierre"] else 0.0
                for m in listadas(datos, dia) if antes in datos.precios[m]}
    return [ReglaCartera(datos, decidir, stop=.10)]
