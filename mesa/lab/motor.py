"""Simula una regla día por día. Sin IA: la misma entrada da siempre el mismo resultado.

- La señal se calcula con el cierre de un día y se opera después: a la apertura del
  siguiente día aprobado (o a su cierre, si la regla lo pide).
- Cada compra y cada venta paga el costo por lado.
- Los futuros pagan o cobran el funding publicado. Donde no hay dato, no se inventa.
- Un día bloqueado no tiene resultado propio: lo que pasó en el hueco aparece en el
  siguiente día aprobado.
"""
import math
from collections import namedtuple
from datetime import date, timedelta

DIAS_ANIO = 365

# signo: 1 si la pierna se compra cuando la posición es 1; -1 si se vende.
Pierna = namedtuple("Pierna", "precios peso signo funding")
Regla = namedtuple("Regla", "piernas decidir stop ejecucion")
Operacion = namedtuple("Operacion", "entrada salida bruto motivo")
Resultado = namedtuple("Resultado", "retornos exceso operaciones")


def sumar(dia, n):
    return (date.fromisoformat(dia) + timedelta(days=n)).isoformat()


def distancia(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def correr(regla, desde, hasta, costo, efectivo=0.0):
    """Parte sin posición en `desde`. Devuelve retornos diarios netos por día calendario."""
    piernas = regla.piernas
    todos = sorted(set.intersection(*(set(p.precios) for p in piernas)))
    dias = [d for d in todos if desde <= d <= hasta]
    anteriores = [d for d in todos if d < desde]
    retornos = {sumar(desde, i): 0.0 for i in range(distancia(desde, hasta) + 1)}
    exceso, operaciones = dict(retornos), []
    capital, posicion, entrada, bruto, motivo = 1.0, 0, None, 0.0, "señal"
    unidades, marcas, base, comienzo = [], [], 1.0, []
    # La señal del último cierre previo se opera el primer día, solo si es reciente.
    deseada, previo = 0, anteriores[-1] if anteriores else None
    if previo and distancia(previo, desde) == 1:
        deseada = regla.decidir(previo, 0, None) or 0

    def mover(precios):
        """Lleva las piernas a estos precios y devuelve la ganancia."""
        nonlocal marcas
        ganancia = sum(u * (p - m) for u, p, m in zip(unidades, precios, marcas))
        marcas = precios
        return ganancia

    def pagar(precios):
        return costo * sum(abs(u) * p for u, p in zip(unidades, precios))

    for dia in dias:
        inicial, tenia, ganancia = capital, posicion != 0, 0.0

        def cerrar(precios, por_que):
            nonlocal ganancia, posicion, bruto
            g = mover(precios)
            operaciones.append(Operacion(entrada, dia, (bruto + g) / base, por_que))
            ganancia += g - pagar(precios)
            posicion, bruto = 0, 0.0

        def abrir(precios, lado):
            nonlocal ganancia, posicion, entrada, base, unidades, marcas, comienzo
            base = capital + ganancia
            unidades = [base * p.peso * p.signo * lado / x for p, x in zip(piernas, precios)]
            marcas, comienzo, posicion, entrada = precios, precios, lado, dia
            ganancia -= pagar(precios)

        def ejecutar(campo):
            if deseada != posicion:
                precios = [p.precios[dia][campo] for p in piernas]
                if posicion:
                    cerrar(precios, motivo)
                if deseada:
                    abrir(precios, deseada)

        if regla.ejecucion == "apertura":
            ejecutar("apertura")
        if posicion and regla.stop and len(piernas) == 1:
            fila = piernas[0].precios[dia]
            limite = comienzo[0] * (1 - posicion * regla.stop)
            if (fila["minimo"] <= limite) if posicion > 0 else (fila["maximo"] >= limite):
                # Si abrió más allá del stop, se paga la apertura.
                peor = min if posicion > 0 else max
                cerrar([peor(limite, fila["apertura"])], "stop")
                deseada = 0
        if posicion:
            cierres = [p.precios[dia]["cierre"] for p in piernas]
            g = mover(cierres)
            primero = dia if entrada == dia else sumar(previo, 1)
            pagado = sum(u * c * p.funding.get(sumar(primero, i), 0.0)  # el comprado paga
                         for p, u, c in zip(piernas, unidades, cierres) if p.funding
                         for i in range(distancia(primero, dia) + 1))
            bruto += g - pagado
            ganancia += g - pagado
            if pagado > 0:
                # Se vende lo justo para pagar. Si no, la posición quedaría más grande
                # que el capital: un apalancamiento que nadie pidió.
                antes = capital + ganancia + pagado
                unidades = [u * max(0.0, 1 - pagado / antes) for u in unidades]
        if regla.ejecucion == "cierre":
            ejecutar("cierre")

        capital += ganancia
        retornos[dia] = exceso[dia] = capital / inicial - 1
        if tenia or posicion:
            lapso = distancia(previo, dia) if tenia and previo else 1
            exceso[dia] -= efectivo * lapso / DIAS_ANIO
        motivo = "señal"
        orden = regla.decidir(dia, posicion, entrada if posicion else None)
        deseada = posicion if orden is None else orden
        previo = dia
        if capital <= 0:
            break
    if posicion:
        operaciones.append(Operacion(entrada, dias[-1], bruto / base, "abierta al final"))
    return Resultado(retornos, exceso, operaciones)


def combinar(resultados):
    """Partes iguales en cada moneda, reajustadas cada día."""
    n = len(resultados)
    unir = lambda campo: {d: sum(getattr(r, campo)[d] for r in resultados) / n
                          for d in getattr(resultados[0], campo)}
    return Resultado(unir("retornos"), unir("exceso"),
                     sorted(o for r in resultados for o in r.operaciones))


def medir(resultado):
    """Sharpe = ganancia anual sobre el efectivo / volatilidad anual. t = Sharpe x raíz(años)."""
    x = list(resultado.exceso.values())
    n, media = len(x), sum(x) / len(x)
    desvio = math.sqrt(sum((v - media) ** 2 for v in x) / (n - 1)) if n > 1 else 0.0
    sharpe = media / desvio * math.sqrt(DIAS_ANIO) if desvio > 1e-12 else None
    capital = maximo = 1.0
    caida = 0.0
    for r in resultado.retornos.values():
        capital *= 1 + r
        maximo = max(maximo, capital)
        caida = min(caida, capital / maximo - 1)
    return {"dias": n, "operaciones": len(resultado.operaciones),
            "retorno_anual": capital ** (DIAS_ANIO / n) - 1 if capital > 0 else -1.0,
            "volatilidad": desvio * math.sqrt(DIAS_ANIO), "sharpe": sharpe,
            "t": None if sharpe is None else sharpe * math.sqrt(n / DIAS_ANIO),
            "peor_caida": caida}
