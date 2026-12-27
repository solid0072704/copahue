"""Simula una regla que reparte el capital entre varias monedas a la vez.

Mismos principios que motor.py: la señal del cierre se opera a la apertura siguiente,
cada compra y venta paga costos, y los futuros pagan o cobran funding.
Una orden sobre una moneda con el día bloqueado espera al siguiente día aprobado.
"""
from collections import namedtuple
from datetime import date

from .motor import DIAS_ANIO, Operacion, Resultado, distancia, sumar

# decidir(dia, posiciones) -> {moneda: peso} con lo que cambia, o None.
# stop: pérdida máxima por moneda. stop_canasta: pérdida del capital desde la última orden.
# registro: si la regla cuenta sus propias operaciones, la lista donde las anota.
ReglaCartera = namedtuple("ReglaCartera", "datos decidir stop stop_canasta canasta registro",
                          defaults=(None, None, False, None))


def es_domingo(dia):
    return date.fromisoformat(dia).weekday() == 6


def listadas(datos, dia):
    """Monedas con precio aprobado ese día y ya operables en el exchange."""
    return [m for m, p in datos.precios.items() if dia in p and dia >= datos.inicio.get(m, "")]


def correr_cartera(regla, desde, hasta, costo, efectivo=0.0):
    datos, precios = regla.datos, regla.datos.precios
    finales = {m: max(p) for m, p in precios.items() if p}
    ultimo_dato = max(finales.values())
    unidades, marcas, entradas, visto = {}, {}, {}, {}  # por moneda con posición
    pendientes, operaciones, capital = {}, [], 1.0
    canasta = None  # (día, capital) de la última orden ejecutada
    retornos, exceso = {}, {}

    def cerrar(moneda, precio, dia, motivo):
        """Devuelve la ganancia desde la última marca, menos el costo."""
        u, (inicio, dia_inicio) = unidades.pop(moneda), entradas.pop(moneda)
        bruto = (precio / inicio - 1) * (1 if u > 0 else -1)
        operaciones.append(Operacion(dia_inicio, dia, bruto, motivo))
        visto.pop(moneda)
        return u * (precio - marcas.pop(moneda)) - abs(u) * precio * costo

    previo = sumar(desde, -1)
    pendientes = dict(regla.decidir(previo, {}) or {})
    for i in range(distancia(desde, hasta) + 1):
        dia = sumar(desde, i)
        inicial, ganancia, ordenado = capital, 0.0, False

        # 1. Órdenes a la apertura. Primero todas las marcas, después los tamaños.
        ejecutables = [m for m in pendientes if dia in precios[m] and dia >= datos.inicio.get(m, "")]
        for m in ejecutables:
            if m in unidades:
                ap = precios[m][dia]["apertura"]
                ganancia += unidades[m] * (ap - marcas[m])
                marcas[m] = ap
        base = capital + ganancia
        for m in ejecutables:
            peso, ap = pendientes.pop(m), precios[m][dia]["apertura"]
            nuevas, actuales = base * peso / ap, unidades.get(m, 0.0)
            if nuevas == actuales:
                continue
            ordenado = True
            if actuales and nuevas * actuales <= 0:
                ganancia += cerrar(m, ap, dia, "señal")
                actuales = 0.0
            if nuevas:
                ganancia -= abs(nuevas - actuales) * ap * costo
                if not actuales:
                    entradas[m], visto[m] = (ap, dia), sumar(dia, -1)
                unidades[m], marcas[m] = nuevas, ap
        if ordenado and regla.canasta:
            if canasta:
                operaciones.append(Operacion(canasta[0], dia, base / canasta[1] - 1, "canasta"))
            canasta = (dia, base) if unidades else None

        # 2. Stops, marcas al cierre y funding.
        expuesto = 0.0
        for m in list(unidades):
            fila = precios[m].get(dia)
            if not fila:
                expuesto += abs(unidades[m]) * marcas[m]
                continue
            lado = 1 if unidades[m] > 0 else -1
            if regla.stop:
                limite = entradas[m][0] * (1 - lado * regla.stop)
                if (fila["minimo"] <= limite) if lado > 0 else (fila["maximo"] >= limite):
                    ganancia += cerrar(m, (min if lado > 0 else max)(limite, fila["apertura"]), dia, "stop")
                    continue
            u, cierre = unidades[m], fila["cierre"]
            ganancia += u * (cierre - marcas[m])
            marcas[m] = cierre
            pagos = datos.funding.get(m, {})
            ganancia -= sum(u * cierre * pagos.get(sumar(visto[m], k), 0.0)
                            for k in range(1, distancia(visto[m], dia) + 1))
            visto[m] = dia
            expuesto += abs(u) * cierre
            if dia == finales[m] < ultimo_dato:  # la moneda se retira: se cierra ese día
                ganancia += cerrar(m, cierre, dia, "retirada")

        capital += ganancia
        retornos[dia] = capital / inicial - 1
        exceso[dia] = retornos[dia] - efectivo / DIAS_ANIO * min(1.0, expuesto / inicial)
        if capital <= 0:
            for j in range(i + 1, distancia(desde, hasta) + 1):
                retornos[sumar(desde, j)] = exceso[sumar(desde, j)] = 0.0
            break

        # 3. Decisión al cierre, para mañana.
        orden = regla.decidir(dia, {m: u * marcas[m] / capital for m, u in unidades.items()})
        if orden is not None:
            pendientes = {**pendientes, **orden}
        elif regla.stop_canasta and canasta and unidades and capital / canasta[1] - 1 <= -regla.stop_canasta:
            pendientes = {m: 0.0 for m in unidades}

    if regla.canasta:
        operaciones = [o for o in operaciones if o.motivo == "canasta"]
        if canasta:
            operaciones.append(Operacion(canasta[0], hasta, capital / canasta[1] - 1, "abierta al final"))
    else:
        operaciones += [Operacion(d, hasta, 0.0, "abierta al final") for _, d in entradas.values()]
    if regla.registro is not None:
        operaciones = list(regla.registro)
    return Resultado(retornos, exceso, sorted(operaciones))
