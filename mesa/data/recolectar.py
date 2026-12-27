"""Descarga precios y funding, y los guarda tal como llegan en mesa/data/crudo/.

Nada se corrige aquí: decidir qué sirve es trabajo de verificar.py.
Fuentes: Hyperliquid (principal), CoinGecko y Coin Metrics (segunda fuente).
"""
import csv
import io
import json
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

HYPERLIQUID = "https://api.hyperliquid.xyz/info"
COINGECKO = ("https://api.coingecko.com/api/v3/coins/{}/market_chart"
             "?vs_currency=usd&days=365&interval=daily")
COINMETRICS = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/{}.csv"
DIA_MS = 86_400_000
INICIO_FUNDING_MS = 1_672_531_200_000  # 2023-01-01, antes del primer pago publicado

COLUMNAS_PRECIO = ["fecha", "apertura", "maximo", "minimo", "cierre", "volumen",
                   "operaciones", "cierre_utc", "fuente", "descargado_utc"]
COLUMNAS_SEGUNDA = ["fecha", "cierre", "fuente", "descargado_utc"]
COLUMNAS_FUNDING = ["pago_utc", "tasa", "fuente", "descargado_utc"]


def utc(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc)


def sello(momento):
    return momento.strftime("%Y-%m-%dT%H:%M:%SZ")


def pedir(url, cuerpo=None, intentos=6):
    datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
    cabeceras = {"Content-Type": "application/json", "User-Agent": "mesa-datos/1.0"}
    for intento in range(intentos):
        try:
            pedido = urllib.request.Request(url, data=datos, headers=cabeceras)
            with urllib.request.urlopen(pedido, timeout=40) as respuesta:
                return respuesta.read().decode()
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500 or intento == intentos - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if intento == intentos - 1:
                raise
        time.sleep(min(30, 3 * 2 ** intento))


def leer(ruta):
    if not Path(ruta).exists():
        return []
    with open(ruta, newline="", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def escribir(ruta, columnas, filas):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".tmp")
    with open(temporal, "w", newline="", encoding="utf-8") as archivo:
        salida = csv.DictWriter(archivo, columnas, lineterminator="\n")
        salida.writeheader()
        salida.writerows(filas)
    temporal.replace(ruta)


def agregar_nuevas(guardadas, llegadas, clave, valor):
    """Suma solo claves nuevas. Un dato ya guardado nunca se reescribe: si la
    fuente lo cambió después, se informa. Los duplicados de una misma descarga
    pasan, para que la verificación los vea y los bloquee."""
    previas = {f[clave]: f for f in guardadas}
    revisiones = [f"{f[clave]}: {previas[f[clave]][valor]} -> {f[valor]}"
                  for f in llegadas if f[clave] in previas
                  and float(previas[f[clave]][valor]) != float(f[valor])]
    nuevas = [f for f in llegadas if f[clave] not in previas]
    return sorted(guardadas + nuevas, key=lambda f: f[clave]), revisiones


def velas(moneda, desde_ms, ahora):
    texto = pedir(HYPERLIQUID, {"type": "candleSnapshot", "req": {
        "coin": moneda, "interval": "1d", "startTime": desde_ms,
        "endTime": int(ahora.timestamp() * 1000)}})
    return [{"fecha": f"{utc(v['t']):%Y-%m-%d}", "apertura": v["o"], "maximo": v["h"],
             "minimo": v["l"], "cierre": v["c"], "volumen": v["v"], "operaciones": v["n"],
             "cierre_utc": sello(utc(v["T"] + 1)), "fuente": "hyperliquid",
             "descargado_utc": sello(ahora)}
            for v in json.loads(texto) if utc(v["T"]) < ahora]  # solo días cerrados


def cierres_coingecko(identificador, ahora):
    filas = []
    for ms, precio in json.loads(pedir(COINGECKO.format(identificador)))["prices"]:
        if ms % DIA_MS:  # el último punto es el precio del momento, no un cierre
            continue
        # CoinGecko marca las 00:00: es el cierre del día anterior.
        filas.append({"fecha": f"{utc(ms - DIA_MS):%Y-%m-%d}", "cierre": precio,
                      "fuente": "coingecko", "descargado_utc": sello(ahora)})
    return filas


def cierres_coinmetrics(identificador, ahora):
    texto = pedir(COINMETRICS.format(identificador))
    return [{"fecha": f["time"][:10], "cierre": f["PriceUSD"], "fuente": "coinmetrics",
             "descargado_utc": sello(ahora)}
            for f in csv.DictReader(io.StringIO(texto))
            if f["PriceUSD"] and f["time"][:10] >= "2020-08-01"]


def pagos_funding(moneda, desde_ms, ahora, pausa=2.0):
    filas = []
    while True:
        pagina = json.loads(pedir(HYPERLIQUID, {
            "type": "fundingHistory", "coin": moneda, "startTime": desde_ms}))
        filas += [{"pago_utc": sello(utc(p["time"])), "tasa": p["fundingRate"],
                   "fuente": "hyperliquid", "descargado_utc": sello(ahora)} for p in pagina]
        if len(pagina) < 500:
            return filas
        desde_ms = pagina[-1]["time"] + 1
        time.sleep(pausa)  # respeta el límite de pedidos del exchange


def recolectar(activo, carpeta, ahora, con_funding=True):
    """Actualiza los archivos crudos de una moneda. Devuelve los avisos."""
    moneda, avisos = activo["moneda"], []
    crudo = Path(carpeta) / "crudo"

    ruta = crudo / f"precio_{moneda}.csv"
    guardadas = leer(ruta)
    desde = 0
    if guardadas:
        ultimo = date.fromisoformat(guardadas[-1]["fecha"]) - timedelta(days=7)
        desde = int(datetime(ultimo.year, ultimo.month, ultimo.day,
                             tzinfo=timezone.utc).timestamp() * 1000)
    filas, revisadas = agregar_nuevas(guardadas, velas(moneda, desde, ahora), "fecha", "cierre")
    escribir(ruta, COLUMNAS_PRECIO, filas)
    avisos += [f"{moneda}: Hyperliquid cambió un cierre ya guardado ({r})" for r in revisadas]

    for nombre, funcion in (("coingecko", cierres_coingecko), ("coinmetrics", cierres_coinmetrics)):
        ruta = crudo / f"{nombre}_{moneda}.csv"
        try:
            llegadas = funcion(activo[nombre], ahora)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as error:
            avisos.append(f"{moneda}: no se pudo leer {nombre} ({error})")
            continue
        # CoinMetrics cambia decimales al recalcular; por eso no se avisan sus revisiones.
        filas, _ = agregar_nuevas(leer(ruta), llegadas, "fecha", "cierre")
        escribir(ruta, COLUMNAS_SEGUNDA, filas)

    if not con_funding:
        return avisos
    ruta = crudo / f"funding_{moneda}.csv"
    guardadas = leer(ruta)
    desde = INICIO_FUNDING_MS
    if guardadas:
        ultimo = datetime.fromisoformat(guardadas[-1]["pago_utc"].replace("Z", "+00:00"))
        desde = int(ultimo.timestamp() * 1000) + 1000
    filas, _ = agregar_nuevas(guardadas, pagos_funding(moneda, desde, ahora), "pago_utc", "tasa")
    escribir(ruta, COLUMNAS_FUNDING, filas)
    return avisos
