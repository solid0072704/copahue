"""Las cinco revisiones de cada fila. Código simple: misma entrada, mismo resultado.

1. fuente y hora UTC registradas (y precios coherentes)
2. sin huecos ni duplicados
3. dos fuentes con cierres a menos de 0,5%
4. puntaje atípico bajo 3,5, o confirmado por la segunda fuente
5. los activos retirados del mercado conservan su historia

Una fila bloqueada nunca se rellena ni se corrige: se guarda con su motivo.
"""
import math
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from statistics import median

PRIORIDAD = ("coingecko", "coinmetrics")  # orden fijo: no se elige la que más convenga


def dias_entre(primero, ultimo):
    dia, fin = date.fromisoformat(primero), date.fromisoformat(ultimo)
    while dia <= fin:
        yield dia.isoformat()
        dia += timedelta(days=1)


def numero(texto):
    try:
        valor = float(texto)
    except (TypeError, ValueError):
        return None
    return valor if math.isfinite(valor) else None


def puntaje_atipico(precio, previos):
    """0,6745 x (precio - mediana) / MAD (Iglewicz y Hoaglin, 1993)."""
    centro = median(previos)
    mad = median(abs(p - centro) for p in previos)
    if mad == 0:
        return 0.0 if precio == centro else math.copysign(math.inf, precio - centro)
    return 0.6745 * (precio - centro) / mad


def fecha_utc(texto):
    try:
        momento = datetime.fromisoformat((texto or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return momento if momento.utcoffset() == timedelta(0) else None


def error_de_origen(fila):
    """Revisión 1. Devuelve el problema, o None si la fila está bien."""
    if not fila.get("fuente"):
        return "sin fuente"
    cierre = fecha_utc(fila.get("cierre_utc"))
    descarga = fecha_utc(fila.get("descargado_utc"))
    if not cierre or not descarga:
        return "sin hora UTC"
    if cierre.date().isoformat() != (
            date.fromisoformat(fila["fecha"]) + timedelta(days=1)).isoformat():
        return "la hora de cierre no corresponde a la fecha"
    if descarga < cierre:
        return "descargada antes del cierre del día"
    a, x, n, c = (numero(fila.get(k)) for k in ("apertura", "maximo", "minimo", "cierre"))
    if None in (a, x, n, c) or n <= 0:
        return "precio inválido"
    if not n <= min(a, c) <= max(a, c) <= x:
        return "apertura, máximo, mínimo y cierre no son coherentes"
    return None


def verificar_precios(filas, segundas, config, hasta, baja=None):
    """`segundas`: {fuente: filas}. `hasta`: último día cerrado (AAAA-MM-DD).
    Devuelve (limpias, bloqueadas)."""
    limpias, bloqueadas = [], []
    referencia = {}
    for fuente in reversed(PRIORIDAD):
        for f in segundas.get(fuente, []):
            precio = numero(f["cierre"])
            if precio and precio > 0:
                referencia[f["fecha"]] = (fuente, precio)

    def bloquear(fila, revision, motivo):
        bloqueadas.append({**fila, "revision": revision, "motivo": motivo})

    por_fecha = defaultdict(list)
    for fila in filas:
        if not baja or fila["fecha"] <= baja:  # tras la baja ya no hay mercado
            por_fecha[fila["fecha"]].append(fila)
    if not por_fecha:
        return limpias, bloqueadas

    # Un activo retirado se revisa hasta su baja, pero su historia no se borra.
    fin = max(min(hasta, baja) if baja else hasta, max(por_fecha))
    buenos = []  # cierres aprobados, para medir los atípicos
    for dia in dias_entre(min(por_fecha), fin):
        grupo = por_fecha.get(dia)
        if not grupo:
            bloquear({"fecha": dia}, 2, "hueco: no hay precio para este día")
            continue
        if len(grupo) > 1:
            for fila in grupo:
                bloquear(fila, 2, f"duplicado: {len(grupo)} filas para el mismo día")
            continue
        fila = grupo[0]
        problema = error_de_origen(fila)
        if problema:
            bloquear(fila, 1, problema)
            continue

        cierre = float(fila["cierre"])
        fuente, segundo = referencia.get(dia, ("", None))
        diferencia = cierre / segundo - 1 if segundo else None
        confirmado = diferencia is not None and abs(diferencia) <= config["diferencia_maxima"]
        previos = buenos[-config["ventana_atipico"]:]
        puntaje = (puntaje_atipico(cierre, previos)
                   if len(previos) == config["ventana_atipico"] else None)
        atipico = puntaje is not None and abs(puntaje) > config["puntaje_atipico_maximo"]
        detalle = {**fila, "segunda_fuente": fuente, "segundo_cierre": segundo or "",
                   "diferencia_pct": "" if diferencia is None else round(diferencia * 100, 4),
                   "puntaje_atipico": "" if puntaje is None else round(puntaje, 2)}
        if not confirmado:
            motivo = ("sin segunda fuente para comparar" if diferencia is None
                      else f"las fuentes difieren {abs(diferencia) * 100:.2f}%".replace(".", ","))
            if atipico:
                bloquear(detalle, 4, "precio atípico sin confirmar; " + motivo)
            else:
                bloquear(detalle, 3, motivo)
            continue
        detalle["atipico_confirmado"] = int(atipico)
        # Antes de operar de verdad, Hyperliquid publica precios sin operaciones propias.
        detalle["con_operaciones"] = int(int(fila["operaciones"]) > 0)
        limpias.append(detalle)
        buenos.append(cierre)
    return limpias, bloqueadas


def verificar_funding(filas, hasta, tope=0.04):
    """Suma el funding por día. Los pagos eran cada 8 horas y después cada hora.
    No hay una segunda fuente: se revisan origen, hora, huecos, duplicados y tope."""
    bloqueadas, por_dia = [], defaultdict(list)
    veces = Counter(f["pago_utc"][:13] for f in filas)
    for f in filas:
        momento, tasa = fecha_utc(f["pago_utc"]), numero(f["tasa"])
        if not f.get("fuente") or not momento or tasa is None:
            bloqueadas.append({**f, "revision": 1, "motivo": "sin fuente, hora UTC o tasa"})
        elif veces[f["pago_utc"][:13]] > 1:
            bloqueadas.append({**f, "revision": 2, "motivo": "duplicado: dos pagos en la misma hora"})
        elif abs(tasa) > tope:
            bloqueadas.append({**f, "revision": 4, "motivo": "tasa sobre el tope del exchange"})
        else:
            # El pago de las 00:00 corresponde al día que termina.
            dia = (momento - timedelta(minutes=30)).date().isoformat()
            por_dia[dia].append((momento.hour, tasa, f["fuente"]))
    limpias = []
    if not por_dia:
        return limpias, bloqueadas
    inicio_horario = min((d for d, p in por_dia.items() if any(h % 8 for h, *_ in p)),
                         default="9999-12-31")
    primero = min(por_dia)
    for dia in dias_entre(primero, hasta):  # lo posterior a `hasta` queda fuera
        pagos = por_dia.get(dia, [])
        esperados = 24 if dia >= inicio_horario else 3
        if len(pagos) == esperados:
            limpias.append({"fecha": dia, "funding_dia": f"{sum(p[1] for p in pagos):.10f}",
                            "pagos": len(pagos), "fuente": pagos[0][2],
                            "segunda_fuente": "ninguna"})
        else:
            bloqueadas.append({"pago_utc": dia, "revision": 2,
                               "motivo": f"día incompleto: {len(pagos)} de {esperados} pagos"})
    return limpias, bloqueadas
