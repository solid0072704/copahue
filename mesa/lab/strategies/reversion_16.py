"""Regla 9: cada domingo, comprar las 4 monedas que rindieron menos en 7 días y vender en corto las 4 que más.

Pesos iguales, 12,5% cada una. Stop: 5% de la canasta desde la última orden; después,
efectivo hasta el domingo siguiente.
"""
from ..cartera import ReglaCartera, es_domingo, listadas
from ..motor import sumar

NOMBRE, DATO_LIMITANTE, MONEDAS, PRIMERO = "reversion 16", "precio", "todas", "2021-09-01"
LADO = 4


def reglas(datos):
    def decidir(dia, posiciones):
        if not es_domingo(dia):
            return None
        antes = sumar(dia, -7)
        cambio = {m: datos.precios[m][dia]["cierre"] / datos.precios[m][antes]["cierre"] - 1
                  for m in listadas(datos, dia) if antes in datos.precios[m]}
        orden = dict.fromkeys(posiciones, 0.0)
        if len(cambio) >= 2 * LADO:
            fila = sorted(cambio, key=lambda m: (cambio[m], m))
            orden.update({m: .5 / LADO for m in fila[:LADO]})
            orden.update({m: -.5 / LADO for m in fila[-LADO:]})
        return orden
    return [ReglaCartera(datos, decidir, stop_canasta=.05, canasta=True)]
