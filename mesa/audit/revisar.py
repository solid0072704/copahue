"""Rehace las cuentas de la mesa a partir de sus archivos, sin confiar en quien los escribió."""
import math

BIEN, MAL = True, False
BRECHA_MINIMA = -2.0
DIAS_PAPEL = 30


def numero(x):
    return float(x) if x not in ("", None) else 0.0


def brecha(vivos, media, vol):
    """(promedio vivo - promedio de la prueba) / (volatilidad diaria / raíz de los días)."""
    if not vivos or vol <= 0:
        return None
    return (sum(vivos) / len(vivos) - media) / (vol / math.sqrt(len(vivos)))


def rehacer(fills, inicial):
    """(efectivo sin funding, {moneda: cantidad con signo}) según las ejecuciones."""
    efectivo, abiertas = inicial, {}
    for f in fills:
        lado = 1 if f["lado"] == "compra" else -1
        precio, cantidad = float(f["precio_pagado"]), float(f["cantidad"])
        efectivo -= float(f["comision_usd"])
        tengo, entrada = abiertas.get(f["moneda"], (0.0, 0.0))
        if tengo * lado < 0:
            efectivo += -lado * (precio - entrada) * cantidad
            queda = round(tengo + lado * cantidad, 8)
        else:
            entrada = precio
            queda = round(tengo + lado * cantidad, 8)
        abiertas[f["moneda"]] = (queda, entrada)
    return efectivo, {m: q for m, (q, _) in abiertas.items() if q}


def revisiones(d, hoy):
    """`d`: contenido de los reportes. Devuelve [(revisión, bien, detalle)]."""
    filas = []

    def anotar(nombre, bien, detalle):
        filas.append((nombre, bool(bien), detalle))

    anotar("Candado del Guard", d["huella"], "la huella coincide" if d["huella"]
           else "mesa/risk/ cambió o no está sellado")
    fechas = {"regime.csv": max((f["vale_desde"] for f in d["regime"]), default="nunca"),
              "allocation.csv": d["plan"][0]["fecha"] if d["plan"] else "nunca",
              "cuenta.csv": d["cuenta"][-1]["fecha"] if d["cuenta"] else "nunca"}
    viejos = [f"{n} es de {f}" for n, f in fechas.items() if f != hoy]
    anotar("Archivos de hoy", not viejos, "; ".join(viejos) or "datos, reparto y cuenta están al día")

    partes = [f for f in d["plan"] if f["regla"] != "EFECTIVO"]
    ganadoras = {(g["regla"], g["version"]) for g in d["winners"]}
    aceptadas = {(v["regla"], v["version"]) for v in d["veredictos"] if v["veredicto"] == "ACEPTADA"}
    ajenas = [f["regla"] for f in partes if (f["regla"], f["version"]) not in ganadoras & aceptadas
              and numero(f["parte_final_pct"]) > 0]
    anotar("Dinero solo a reglas aprobadas", not ajenas,
           f"sin veredicto favorable: {', '.join(ajenas)}" if ajenas else f"{len(partes)} reglas en el reparto")
    total = sum(numero(f["parte_final_pct"]) for f in partes)
    mayor = max((numero(f["parte_final_pct"]) for f in partes), default=0)
    anotar("Topes del reparto", total <= 100.0001 and mayor <= 35.0001,
           f"invertido {total:.1f}%, la mayor {mayor:.1f}%")

    ids = [f["id"] for f in d["fills"]]
    anotar("Órdenes sin repetir", len(ids) == len(set(ids)), f"{len(ids)} ejecuciones")
    permisos = {g["orden"]: float(g["cantidad"]) for g in d["guard"] if g["resultado"] == "APROBADA"}
    sueltas = [f["id"] for f in d["fills"] if f["motivo"] != "stop"
               and float(f["cantidad"]) > permisos.get(f["id"], 0) * (1 + 1e-9)]
    anotar("Cada orden tuvo permiso del Guard", not sueltas, f"{len(sueltas)} sin permiso")

    posiciones = d["papel"]["posiciones"]
    sin_stop = [m for m, p in posiciones.items() if not p.get("stop")]
    anotar("Stops puestos", not sin_stop, f"sin stop: {', '.join(sin_stop)}" if sin_stop
           else f"{len(posiciones)} posiciones abiertas")
    efectivo, abiertas = rehacer(d["fills"], d["inicial"])
    diferencia = d["papel"]["efectivo"] - (efectivo - d["papel"].get("funding_pagado", 0.0))
    reales = {m: p["lado"] * p["cantidad"] for m, p in posiciones.items()}
    iguales = abiertas.keys() == reales.keys() and all(abs(abiertas[m] - reales[m]) < 1e-6 for m in reales)
    anotar("La cuenta cuadra con sus ejecuciones", abs(diferencia) < .01 and iguales,
           f"diferencia de US${abs(diferencia):.2f}" + ("" if iguales else "; las posiciones no coinciden"))

    normales = [f for f in d["fills"] if f["motivo"] != "stop"]
    if normales:
        costo = sum(numero(f["diferencia_pct"]) + 100 * float(f["comision_usd"])
                    / (float(f["cantidad"]) * float(f["precio_pagado"])) for f in normales) / len(normales)
        anotar("Costo real contra el supuesto", costo <= d["costo_supuesto_pct"],
               f"{costo:.3f}% por orden; el Tester supuso {d['costo_supuesto_pct']:.3f}%")
    return filas


def comparar_con_la_prueba(cuenta, fills, esperado):
    """Texto sobre si el resultado vivo se parece al probado. `esperado`: (media, vol) diarias o None."""
    if not fills or not esperado:
        return None, "Todavía no hay una regla operando, así que no hay resultado vivo que comparar."
    desde = min(f["fecha_utc"] for f in fills)[:10]
    valores = [float(f["valor"]) for f in cuenta if f["fecha"] >= desde]
    vivos = [b / a - 1 for a, b in zip(valores, valores[1:])]
    puntaje = brecha(vivos, *esperado)
    if puntaje is None:
        return None, "Falta al menos un día completo de operación para comparar."
    texto = f"Brecha con la prueba: {puntaje:.2f} en {len(vivos)} días. "
    if puntaje < BRECHA_MINIMA:
        return puntaje, texto + "Rinde bastante peor que en la prueba: propongo dejar de operarla."
    if len(vivos) < DIAS_PAPEL:
        return puntaje, texto + f"Faltan {DIAS_PAPEL - len(vivos)} días en papel para evaluar el paso siguiente."
    return puntaje, texto + "Cumplió los 30 días en papel. Pasar a dinero real requiere que escribas «go live»."
