"""Regla 8: los 5 pares de monedas que se movieron más juntas en los 365 días previos.

Se eligen al empezar y cada 1 de enero y 1 de julio: los de menor desviación de la brecha
(logaritmo de la relación de precios). Cada par usa un quinto del capital.
Entra sobre 2 desviaciones, sale cuando la brecha se cierra, stop en 3,5. Tras un stop,
espera a que la brecha vuelva bajo 2. Si el par sale de la selección, se cierra.
"""
import math
from itertools import combinations

from ..cartera import ReglaCartera, listadas
from ..motor import Operacion, sumar

NOMBRE, DATO_LIMITANTE, MONEDAS, PRIMERO = "pares 16", "precio", "todas", "2021-09-01"
PARES, MINIMO_DIAS = 5, 243  # dos tercios de la ventana: hay días bloqueados


def reglas(datos):
    logs = {m: {d: math.log(v["cierre"]) for d, v in p.items()} for m, p in datos.precios.items()}
    estado = {"semestre": None, "pares": {}}  # par -> [lado, día de entrada, en espera]
    registro = []

    def ventana(a, b, dia):
        x, y = logs[a], logs[b]
        brechas = [x[d] - y[d] for d in (sumar(dia, -i) for i in range(1, 366)) if d in x and d in y]
        if len(brechas) < MINIMO_DIAS:
            return None
        media = sum(brechas) / len(brechas)
        return media, math.sqrt(sum((v - media) ** 2 for v in brechas) / (len(brechas) - 1))

    def cerrar(par, dia, motivo):
        lado, entrada, _ = estado["pares"][par]
        registro.append(Operacion(entrada, dia, 0.0, motivo))
        estado["pares"][par] = [0, None, motivo == "stop"]

    def decidir(dia, posiciones):
        cambio, semestre = False, dia[:4] + ("a" if dia[5:7] < "07" else "b")
        if semestre != estado["semestre"]:
            medidas = {}
            for par in combinations(sorted(listadas(datos, dia)), 2):
                v = ventana(*par, dia)
                if v:
                    medidas[par] = v[1]
            if not medidas:
                return None
            elegidos = sorted(medidas, key=lambda p: (medidas[p], p))[:PARES]
            for par in list(estado["pares"]):
                if par not in elegidos:
                    if estado["pares"][par][0]:
                        cerrar(par, dia, "señal")
                        cambio = True
                    del estado["pares"][par]
            for par in elegidos:
                estado["pares"].setdefault(par, [0, None, False])
            estado["semestre"] = semestre

        for par, (lado, _, espera) in list(estado["pares"].items()):
            a, b = par
            v = ventana(a, b, dia) if dia in logs[a] and dia in logs[b] else None
            if not v:
                continue
            z = (logs[a][dia] - logs[b][dia] - v[0]) / v[1]
            if abs(z) < 2:
                estado["pares"][par][2] = espera = False
            if lado and (abs(z) >= 3.5 or z * lado >= 0):
                cerrar(par, dia, "stop" if abs(z) >= 3.5 else "señal")
                cambio = True
            elif not lado and 2 < abs(z) < 3.5 and not espera:
                estado["pares"][par][:2] = [-1 if z > 0 else 1, dia]
                cambio = True
        if not cambio:
            return None
        pesos = dict.fromkeys(posiciones, 0.0)
        for (a, b), (lado, _, _) in estado["pares"].items():
            if lado:
                pesos[a] = pesos.get(a, 0.0) + lado * .5 / PARES
                pesos[b] = pesos.get(b, 0.0) - lado * .5 / PARES
        return pesos
    return [ReglaCartera(datos, decidir, registro=registro)]
