"""Mide qué tan agitado está el mercado y fija el tamaño. No predice dirección.

varianza nueva = 0,94 x varianza anterior + 0,06 x (movimiento de hoy)^2   (RiskMetrics, 1996)
tamaño = volatilidad objetivo / volatilidad actual, con un máximo de 100%

Solo usa precios pasados: la fila de un día se calcula con su cierre y vale
para operar desde el día siguiente.
"""
import math
from datetime import date, timedelta

DIAS_ANIO = 365  # cripto opera todos los días


def tamano(volatilidad, objetivo):
    return 1.0 if volatilidad <= objetivo else objetivo / volatilidad


def etiqueta(volatilidad, config):
    # El redondeo evita que un 20% exacto caiga en "normal" por un decimal.
    v = round(volatilidad, 10)
    if v <= config["limite_calma"]:
        return "calma"
    return "agitado" if v >= config["limite_agitado"] else "normal"


def calcular(cierres, config, hasta=None):
    """`cierres`: {fecha: precio aprobado}. Devuelve una fila por día calendario.

    Un día bloqueado repite la volatilidad y el tamaño del día anterior. Cuando
    vuelve a haber precio, el movimiento acumulado se reparte en partes iguales
    entre los días del hueco, para que ese salto no se pierda."""
    fechas = sorted(cierres)
    if len(fechas) < 2:
        return []
    peso, partida = config["peso_pasado"], config["dias_partida"]
    varianza, iniciales, filas = None, [], []
    previa = fechas[0]
    dia, fin = date.fromisoformat(previa) + timedelta(days=1), date.fromisoformat(hasta or fechas[-1])
    while dia <= fin:
        fecha = dia.isoformat()
        aprobado = fecha in cierres
        if aprobado:
            n = (dia - date.fromisoformat(previa)).days
            cuadrado = math.log(cierres[fecha] / cierres[previa]) ** 2 / n
            for _ in range(n):
                if varianza is None:
                    iniciales.append(cuadrado)
                    if len(iniciales) == partida:
                        varianza = sum(iniciales) / partida
                else:
                    varianza = peso * varianza + (1 - peso) * cuadrado
            previa = fecha
        if varianza is not None:
            volatilidad = math.sqrt(varianza * DIAS_ANIO)
            filas.append({
                "fecha": fecha, "volatilidad": volatilidad,
                "tamano": tamano(volatilidad, config["volatilidad_objetivo"]),
                "etiqueta": etiqueta(volatilidad, config),
                "precio_aprobado": int(aprobado),
                "vale_desde": (dia + timedelta(days=1)).isoformat()})
        dia += timedelta(days=1)
    return filas
