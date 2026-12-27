"""Regla 1 de ideas.md: comprar la moneda y vender el futuro para cobrar el funding.

Entrada: funding de 30 días sobre 0,4% (los costos de ida y vuelta de ambas piernas).
Salida: funding de 7 días bajo 0. Stop: el precio subió 25% desde la entrada.
Se opera al cierre siguiente: la segunda fuente, que da el precio al contado, solo publica cierres.
"""
from ..motor import Pierna, Regla, sumar

NOMBRE, DATO_LIMITANTE = "funding", "funding"


def crear(datos, moneda):
    futuro, contado, pagos = datos.precios[moneda], datos.contado[moneda], datos.funding[moneda]

    def ultimos(dia, n):
        valores = [pagos.get(sumar(dia, -i)) for i in range(n)]
        return None if None in valores else sum(valores)

    def decidir(dia, posicion, entrada):
        if posicion:
            semana = ultimos(dia, 7)
            subio = futuro[dia]["maximo"] / futuro[entrada]["cierre"] - 1 >= 0.25
            return 0 if subio or (semana is not None and semana < 0) else None
        mes = ultimos(dia, 30)
        return int(mes is not None and mes > 0.004)

    return Regla([Pierna(contado, .5, 1, None), Pierna(futuro, .5, -1, pagos)], decidir, None, "cierre")


def reglas(datos):
    return [crear(datos, m) for m in datos.precios]
