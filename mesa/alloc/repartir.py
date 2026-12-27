"""Decide cuánto dinero recibe cada regla aprobada. Lo que no se reparte queda en efectivo.

1. Igual riesgo: la que se mueve el doble recibe la mitad (parte proporcional a 1 / volatilidad).
2. Las reglas con correlación sobre 0,7 se tratan como una sola.
3. Topes: 35% del capital y un cuarto de Kelly (ganancia anual / varianza). Lo recortado
   no pasa a las demás: queda en efectivo. Nunca se pide prestado.
"""
import math

DIAS_ANIO = 365


def media(x):
    return sum(x) / len(x)


def volatilidad(serie):
    x = list(serie.values())
    m = media(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) * DIAS_ANIO)


def correlacion(a, b, minimo):
    """Con pocos días en común no se sabe: se supone lo peor, que se mueven juntas."""
    dias = sorted(set(a) & set(b))
    if len(dias) < max(minimo, 2):
        return 1.0
    x, y = [a[d] for d in dias], [b[d] for d in dias]
    mx, my = media(x), media(y)
    sx, sy = sum((v - mx) ** 2 for v in x), sum((v - my) ** 2 for v in y)
    if sx == 0 or sy == 0:
        return 1.0
    return sum((v - mx) * (w - my) for v, w in zip(x, y)) / math.sqrt(sx * sy)


def agrupar(nombres, correlaciones, maximo):
    """Junta las reglas unidas por correlaciones altas, también a través de una tercera."""
    grupos = []
    for n in nombres:
        unidos = [g for g in grupos if any(correlaciones[n, m] > maximo for m in g)]
        grupos = [g for g in grupos if g not in unidos] + [[m for g in unidos for m in g] + [n]]
    return grupos


def riesgo_conjunto(partes, vols, correlaciones):
    return math.sqrt(max(0.0, sum(partes[a] * partes[b] * vols[a] * vols[b] *
                                  (1.0 if a == b else correlaciones[a, b])
                                  for a in partes for b in partes)))


def repartir(series, config):
    """`series`: {regla: {día: retorno sobre el efectivo}}. Devuelve (partes, detalle)."""
    nombres = sorted(series)
    vols = {n: volatilidad(series[n]) for n in nombres}
    correlaciones = {(a, b): correlacion(series[a], series[b], config["minimo_dias_comunes"])
                     for a in nombres for b in nombres if a != b}
    utiles = [n for n in nombres if vols[n] > 0]
    grupos = agrupar(utiles, correlaciones, config["correlacion_maxima"])
    # Cada grupo ocupa un puesto, con la volatilidad promedio de sus reglas.
    puesto = [1 / media([vols[n] for n in g]) for g in grupos]
    partes, detalle = dict.fromkeys(nombres, 0.0), {n: {"limite": "sin movimiento"} for n in nombres}
    tope = config["tope_por_estrategia"]
    for grupo, peso in zip(grupos, puesto):
        del_grupo, inversas = peso / sum(puesto), sum(1 / vols[n] for n in grupo)
        for n in grupo:
            igual_riesgo = del_grupo / vols[n] / inversas
            con_tope = min(del_grupo, tope) / vols[n] / inversas
            kelly = max(0.0, config["fraccion_kelly"] * media(list(series[n].values())) * DIAS_ANIO
                        / vols[n] ** 2)
            partes[n] = min(con_tope, kelly)
            detalle[n] = {"igual_riesgo": igual_riesgo, "kelly": kelly,
                          "limite": "un cuarto de Kelly" if kelly < con_tope
                          else "tope de 35%" if con_tope < igual_riesgo else "igual riesgo",
                          "grupo": [m for m in grupo if m != n]}
    return partes, {"reglas": detalle, "vols": vols, "correlaciones": correlaciones}


def aplicar_aprobacion(propuesta, aprobada):
    """Bajar es automático; subir o entrar necesita el OK de la persona dueña."""
    return {n: min(p, aprobada.get(n, 0.0)) for n, p in propuesta.items()}
