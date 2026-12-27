"""Regla 5: cada domingo, comprar las 4 monedas de funding más bajo y vender en corto las 4 más altas.

Funding promedio de 30 días (27 o más con dato). Pesos iguales, 12,5% cada una. Stop: 5% de
la canasta desde la última orden; después, efectivo hasta el domingo siguiente.
"""
from ..cartera import ReglaCartera, es_domingo, listadas
from ..motor import sumar

NOMBRE, DATO_LIMITANTE, MONEDAS, PRIMERO = "carry relativo", "funding", "todas", "2023-09-01"
LADO = 4


def reglas(datos):
    def decidir(dia, posiciones):
        if not es_domingo(dia):
            return None
        promedio = {}
        for m in listadas(datos, dia):
            pagos = [x for x in (datos.funding[m].get(sumar(dia, -i)) for i in range(30)) if x is not None]
            if len(pagos) >= 27:
                promedio[m] = sum(pagos) / len(pagos)
        orden = dict.fromkeys(posiciones, 0.0)
        if len(promedio) >= 2 * LADO:
            fila = sorted(promedio, key=lambda m: (promedio[m], m))
            orden.update({m: .5 / LADO for m in fila[:LADO]})
            orden.update({m: -.5 / LADO for m in fila[-LADO:]})
        return orden
    return [ReglaCartera(datos, decidir, stop_canasta=.05, canasta=True)]
