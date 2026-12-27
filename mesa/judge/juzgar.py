"""Decide si un buen resultado fue solo suerte. Vuelve a correr todo desde los datos crudos.

Una regla se ACEPTA solo si cumple todo:
  1. el resultado se repite, con menos de 1% de diferencia
  2. no usa datos del futuro
  3. paga costos
  4. t igual o mayor que la marca (sube con cada regla probada, nunca baja de 3,0)
  5. Sharpe mayor que el de comprar y mantener
  6. 100 operaciones o más
  7. gana en ambas mitades del período
"""
from statistics import NormalDist

from ..lab import __main__ as lab
from ..lab.motor import correr, medir, sumar

MARCA_MINIMA = 3.0
MINIMO_OPERACIONES = 100
TOLERANCIA = 0.01


def marca(n):
    """El t que la mejor de n reglas inútiles no alcanza el 95% de las veces."""
    return max(MARCA_MINIMA, NormalDist().inv_cdf(0.95 ** (1 / max(n, 1))))


def contar_descartadas(texto):
    """Filas de la tabla de ideas_descartadas.md, sin el encabezado."""
    filas = [l for l in texto.splitlines() if l.startswith("|")]
    return max(0, len(filas) - 2)


def contar_reglas(trials, descartadas):
    return len({(f["regla"], f["version"]) for f in trials if f["version"] != "-"}) + descartadas


def coincide(anotado, medido):
    """Compara un texto del registro con el valor nuevo, ya redondeado igual."""
    if anotado == "" or medido is None:
        return anotado == "" and medido is None
    a, b = float(anotado), round(medido, 2)
    return abs(a - b) <= max(TOLERANCIA * abs(b), 0.011)


def diferencias(fila, resultado):
    m = medir(resultado)
    pares = [("operaciones", m["operaciones"]), ("retorno_anual_pct", m["retorno_anual"] * 100),
             ("volatilidad_pct", m["volatilidad"] * 100), ("sharpe", m["sharpe"]), ("t", m["t"]),
             ("peor_caida_pct", m["peor_caida"] * 100)]
    return [f"{c}: anotado {fila[c]}, medido {v if v is None else round(v, 2)}"
            for c, v in pares if not coincide(fila[c], v)]


def ordenes(modulo, datos, desde, hasta, config):
    """Lo que decidió la regla en cada cierre: una lista de (día, orden) por moneda."""
    listas = []
    for regla in modulo.reglas(datos):
        lista = []

        def anotar(dia, posicion, entrada, decidir=regla.decidir, lista=lista):
            orden = decidir(dia, posicion, entrada)
            if desde <= dia <= hasta:
                lista.append((dia, orden))
            return orden
        correr(regla._replace(decidir=anotar), desde, hasta, config["costo_por_lado"])
        listas.append(lista)
    return listas


def invertir_futuro(datos, corte):
    """Desde el día siguiente al corte, lo que subía baja y al revés."""
    def precio(v):
        nuevo = {k: 1e4 / x for k, x in v.items()}
        if "maximo" in v:
            nuevo["maximo"], nuevo["minimo"] = 1e4 / v["minimo"], 1e4 / v["maximo"]
        return nuevo

    def serie(s, cambio):
        return {m: {d: v if d <= corte else cambio(v) for d, v in dias.items()} for m, dias in s.items()}
    return lab.Datos(serie(datos.precios, precio), serie(datos.contado, precio),
                     serie(datos.funding, lambda v: -v - 0.001))


def mira_el_futuro(modulo, datos, desde, hasta, config, cortes=20):
    """Invierte el futuro justo después de un día con señal. Una regla honesta decide
    lo mismo ese día y todos los anteriores."""
    original = ordenes(modulo, datos, desde, hasta, config)
    con_senal = sorted({d for lista in original for d, orden in lista if orden is not None})
    paso = max(1, len(con_senal) // cortes)
    for corte in con_senal[::-paso][:cortes]:
        nuevo = ordenes(modulo, invertir_futuro(datos, corte), desde, corte, config)
        if nuevo != [[x for x in lista if x[0] <= corte] for lista in original]:
            return True
    return False


def ganancia(resultado, desde, hasta):
    total = 1.0
    for dia, r in resultado.retornos.items():
        if desde <= dia <= hasta:
            total *= 1 + r
    return total - 1


def juzgar(modulo, fila, datos, config, n):
    """Devuelve (veredicto, lista de motivos, medidas)."""
    desde, hasta = fila["desde"], fila["hasta"]
    resultado = lab.probar(modulo.reglas(datos), desde, hasta, config)
    medidas, minimo = medir(resultado), marca(n)
    referencia = medir(lab.probar(lab.comprar_y_mantener(datos), desde, hasta, config))
    motivos = []

    distintas = diferencias(fila, resultado)
    if distintas:
        motivos.append("el resultado no se repite (" + "; ".join(distintas) + ")")
    if mira_el_futuro(modulo, datos, desde, hasta, config):
        motivos.append("usa datos del futuro")
    sin_costo = lab.probar(modulo.reglas(datos), desde, hasta, config, costo_por_lado=0.0)
    if medidas["operaciones"] and not (config["costo_por_lado"] >= 0.001 and
                                       medir(sin_costo)["retorno_anual"] > medidas["retorno_anual"]):
        motivos.append("no paga costos")
    t, sharpe = medidas["t"], medidas["sharpe"]
    if t is None or t < minimo:
        motivos.append(f"t de {'-' if t is None else f'{t:.2f}'}, bajo la marca de {minimo:.2f}")
    if sharpe is None or sharpe <= referencia["sharpe"]:
        motivos.append(f"Sharpe de {'-' if sharpe is None else f'{sharpe:.2f}'}, no supera el "
                       f"{referencia['sharpe']:.2f} de comprar y mantener")
    if medidas["operaciones"] < MINIMO_OPERACIONES:
        motivos.append(f"{medidas['operaciones']} operaciones, menos de {MINIMO_OPERACIONES}")
    medio = sumar(desde, medidas["dias"] // 2)
    mitades = ganancia(resultado, desde, sumar(medio, -1)), ganancia(resultado, medio, hasta)
    if min(mitades) <= 0:
        motivos.append(f"no gana en ambas mitades ({mitades[0]:+.1%} y {mitades[1]:+.1%})")
    return "RECHAZADA" if motivos else "ACEPTADA", motivos, medidas
