"""Filtro de costos del Scout: ¿queda ganancia después de pagar 0,1% por lado?

Mide cada regla SOLO en los primeros 24 meses de sus datos. El Tester usa ese
tramo como práctica, así que sus períodos de revisión quedan sin mirar.
Los números de cada regla se fijaron antes de medir y no se ajustan al resultado.

La señal se calcula al cierre de un día y se opera a la apertura del siguiente
día aprobado. Los días bloqueados no se rellenan: si falta uno que la señal
necesita, no hay señal.
"""
import math
from collections import namedtuple
from datetime import date, timedelta
from statistics import mean, stdev

COSTO_LADO = 0.001
MESES_PRACTICA = 24
MINIMO_OPERACIONES = 30  # con menos, la medición no alcanza para descartar

Operacion = namedtuple("Operacion", "entrada salida bruto motivo")


def sumar(dia, n):
    return (date.fromisoformat(dia) + timedelta(days=n)).isoformat()


def fin_practica(primero):
    d = date.fromisoformat(primero)
    return sumar(d.replace(year=d.year + MESES_PRACTICA // 12).isoformat(), -1)


def recortar(serie, hasta):
    return {d: v for d, v in serie.items() if d <= hasta}


def retorno(precios, dia, dias_atras):
    """Cambio del cierre entre dos fechas exactas, o None si falta alguna."""
    antes = precios.get(sumar(dia, -dias_atras))
    return precios[dia]["cierre"] / antes["cierre"] - 1 if antes and dia in precios else None


def simular(piernas, decidir, stop=None):
    """Una posición a la vez. `piernas`: [(precios, peso)], pesos que suman 1.
    `decidir(dia, posicion)` se llama en cada cierre y devuelve la posición deseada
    (1, 0 o -1); None significa dejarla como está. `stop`: pérdida máxima.
    Con una pierna, el stop se toca dentro del día; con dos, se mira al cierre."""
    dias = sorted(set.intersection(*(set(p) for p, _ in piernas)))
    signos = (1,) if len(piernas) == 1 else (1, -1)
    operaciones, posicion, deseada, entrada = [], 0, 0, None

    def resultado(dia, campo):
        return sum(peso * signo * posicion * (precios[dia][campo] / precios[entrada]["apertura"] - 1)
                   for (precios, peso), signo in zip(piernas, signos))

    motivo = "señal"
    for dia in dias:
        if deseada != posicion:
            if posicion:
                operaciones.append(Operacion(entrada, dia, resultado(dia, "apertura"), motivo))
            posicion, entrada = deseada, dia if deseada else None
        if posicion and stop and len(piernas) == 1:
            peor = resultado(dia, "minimo" if posicion > 0 else "maximo")
            if peor <= -stop:
                # Si abrió más allá del stop, se paga ese peor precio.
                operaciones.append(Operacion(entrada, dia, min(-stop, resultado(dia, "apertura")), "stop"))
                posicion, entrada = 0, None
        motivo = "señal"
        orden = decidir(dia, posicion)
        deseada = posicion if orden is None else orden
        if posicion and stop and len(piernas) == 2 and resultado(dia, "cierre") <= -stop:
            deseada, motivo = 0, "stop"
    if posicion:
        operaciones.append(Operacion(entrada, dias[-1], resultado(dias[-1], "cierre"), "fin del período"))
    return operaciones


def tendencia(precios):
    """12 meses > 0: comprar; < 0: vender en corto. Se decide el último día del mes. Stop 20%."""
    def decidir(dia, _):
        if sumar(dia, 1)[8:] != "01":
            return None
        r = retorno(precios, dia, 365)
        return None if r is None else (r > 0) - (r < 0)
    return simular([(precios, 1)], decidir, stop=0.20)


def momentum_semanal(precios):
    """Última semana > 0: comprar; si no, efectivo. Se decide el domingo. Stop 10%."""
    def decidir(dia, _):
        if date.fromisoformat(dia).weekday() != 6:
            return None
        r = retorno(precios, dia, 7)
        return None if r is None else int(r > 0)
    return simular([(precios, 1)], decidir, stop=0.10)


def reversion(a, b):
    """Domingo: comprar la que rindió menos en la semana y vender la que rindió más, 7 días. Stop 5%."""
    # Cada semana es una operación nueva y paga costos, aunque se repita el lado.
    comunes = sorted(set(a) & set(b))
    operaciones = []
    for dia in comunes:
        ra, rb = retorno(a, dia, 7), retorno(b, dia, 7)
        if date.fromisoformat(dia).weekday() != 6 or ra is None or rb is None or ra == rb:
            continue
        lado, limite = (1 if ra < rb else -1), sumar(dia, 7)
        tramo = [{d: s[d] for d in comunes if dia <= d <= sumar(limite, 3)} for s in (a, b)]
        operaciones += simular([(tramo[0], .5), (tramo[1], .5)],
                               lambda d, p: lado if d == dia else (0 if d >= limite else None),
                               stop=0.05)[:1]
    return operaciones


def pares(a, b):
    """Brecha = log(ETH/BTC) contra sus 365 días previos. Entra sobre 2 desviaciones,
    sale cuando la brecha se cierra, stop en 3,5. Tras un stop espera a volver bajo 2."""
    comunes = sorted(set(a) & set(b))
    brecha = {d: math.log(a[d]["cierre"] / b[d]["cierre"]) for d in comunes}
    estado = {"espera": False}

    def decidir(dia, posicion):
        desde = sumar(dia, -365)
        previos = [v for d, v in brecha.items() if desde <= d < dia]
        if desde < comunes[0] or len(previos) < 243:  # dos tercios de la ventana: hay días bloqueados
            return None
        z = (brecha[dia] - mean(previos)) / stdev(previos)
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
    return simular([(a, .5), (b, .5)], decidir)


def funding(pagos, precios):
    """Compra la moneda y vende el futuro. Entra si el funding de 30 días supera los
    costos de ida y vuelta (0,4%); sale si el de 7 días es negativo o si el precio
    subió 25% (riesgo de liquidación del corto). Cobra desde el día siguiente."""
    dias, operaciones, entrada, cobrado = sorted(pagos), [], None, 0.0

    def ultimos(dia, n):
        valores = [pagos.get(sumar(dia, -i)) for i in range(n)]
        return None if None in valores else sum(valores)

    for dia in dias:
        if entrada:
            cobrado += pagos[dia]
            semana = ultimos(dia, 7)
            inicio, ahora = precios.get(entrada), precios.get(dia)
            subida = inicio and ahora and ahora["maximo"] / inicio["apertura"] - 1 >= 0.25
            if subida or (semana is not None and semana < 0):
                # La mitad del dinero está en cada pierna; solo el futuro cobra funding.
                operaciones.append(Operacion(entrada, dia, cobrado / 2, "stop" if subida else "señal"))
                entrada = None
        else:
            mes = ultimos(dia, 30)
            if mes is not None and mes > 4 * COSTO_LADO and sumar(dia, 1) <= dias[-1]:
                entrada, cobrado = sumar(dia, 1), 0.0
    if entrada:
        operaciones.append(Operacion(entrada, dias[-1], cobrado / 2, "fin del período"))
    return operaciones


def resumir(operaciones):
    """Neto por operación = % gana x ganancia - % pierde x pérdida - costos."""
    n, costo = len(operaciones), 2 * COSTO_LADO
    if not n:
        return {"operaciones": 0, "bruto": None, "neto": None, "aciertos": None,
                "error": None, "veredicto": "sin operaciones: no concluyente"}
    brutos = [o.bruto for o in operaciones]
    bruto = mean(brutos)
    neto = bruto - costo
    if n < MINIMO_OPERACIONES:
        veredicto = "no concluyente (pocas operaciones)"
    else:
        veredicto = "pasa" if neto > 0 else "descartada: no queda ganancia tras costos"
    return {"operaciones": n, "bruto": bruto, "neto": neto,
            "aciertos": sum(b > 0 for b in brutos) / n,
            "error": stdev(brutos) / math.sqrt(n) if n > 1 else None, "veredicto": veredicto}
