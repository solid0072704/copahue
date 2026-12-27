"""Precios públicos de Hyperliquid. No usa claves y no puede enviar órdenes."""
import json
import time
from datetime import datetime, timezone

from ..data.recolectar import HYPERLIQUID, pagos_funding, pedir


def consultar(cuerpo):
    return json.loads(pedir(HYPERLIQUID, cuerpo))


class Mercado:
    def __init__(self):
        nombres, estados = consultar({"type": "metaAndAssetCtxs"})
        self.fichas = {a["name"]: {"decimales": a["szDecimals"], "volumen": float(c["dayNtlVlm"]),
                                   "activa": not a.get("isDelisted")}
                       for a, c in zip(nombres["universe"], estados)}

    def ahora(self):
        return time.time()

    def libro(self, moneda):
        """Órdenes en espera: compras y ventas como (precio, cantidad), la mejor primero."""
        r = consultar({"type": "l2Book", "coin": moneda})
        compras, ventas = ([(float(n["px"]), float(n["sz"])) for n in lado] for lado in r["levels"])
        return {"momento": r["time"] / 1000, "compras": compras, "ventas": ventas}

    def velas(self, moneda, desde, hasta):
        """Velas de 5 minutos que empiezan en [desde, hasta)."""
        filas, inicio, fin = [], int(desde * 1000), int(hasta * 1000) - 1
        while inicio <= fin:
            lote = consultar({"type": "candleSnapshot", "req": {
                "coin": moneda, "interval": "5m", "startTime": inicio,
                "endTime": min(fin, inicio + 4000 * 300_000)}})
            filas += [{"momento": v["t"] / 1000, "apertura": float(v["o"]), "maximo": float(v["h"]),
                       "minimo": float(v["l"])} for v in lote if inicio <= v["t"] <= fin]
            inicio += 4000 * 300_000 + 1
        return filas

    def funding(self, moneda, desde, hasta):
        """[(momento, tasa)] de los pagos por hora posteriores a `desde`."""
        ahora, filas = datetime.fromtimestamp(hasta, timezone.utc), []
        for f in pagos_funding(moneda, int(desde * 1000) + 1, ahora):
            pago = datetime.strptime(f["pago_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if desde < pago.timestamp() <= hasta:
                filas.append((pago.timestamp(), float(f["tasa"])))
        return filas
