"""Simula 7 fallas sobre una cuenta inventada y comprueba qué hace la mesa con cada una."""
import json
import os
import tempfile
import time
from pathlib import Path

from ..engine.motor import Motor, fecha
from ..engine.papel import CuentaPapel
from ..engine.senales import Objetivo

CONFIG = json.loads((Path(__file__).parents[1] / "engine" / "config.json").read_text(encoding="utf-8"))
T0 = 1_800_000_000.0
COMPRA = {"BTC": Objetivo(.03, True, .10)}  # US$30 a 100, con stop en 90


class MercadoFalso:
    def __init__(self):
        self.t, self.precio, self.disponible, self.atraso, self.eventos = T0, 100.0, 1000.0, 0, []
        self.fichas = {"BTC": {"decimales": 3, "volumen": 1e9, "activa": True}}

    def ahora(self):
        return self.t

    def libro(self, _):
        return {"momento": self.t - self.atraso, "compras": [(self.precio * .9999, self.disponible)],
                "ventas": [(self.precio * 1.0001, self.disponible)]}

    def velas(self, _, desde, hasta):
        return [v for v in self.eventos if desde <= v["momento"] < hasta]

    def funding(self, *_):
        return []


class SinRespuesta(CuentaPapel):
    """La orden llegó, pero la respuesta se perdió."""
    def enviar(self, *a):
        super().enviar(*a)
        raise TimeoutError("sin respuesta")


class Ensayo:
    def __init__(self, carpeta):
        self.c, self.m = Path(carpeta), MercadoFalso()

    def correr(self, metas, clase=CuentaPapel):
        """Cada corrida lee la cuenta desde el disco, como un programa recién iniciado."""
        self.ex = clase(self.c / "papel.json", self.m, CONFIG)
        motor = Motor(self.ex, self.m, CONFIG, [], {}, self.c / "KILL", self.c / "guard.csv")
        cuenta = motor.correr(metas)
        self.notas = " ".join(motor.notas)
        return cuenta


def caida_repentina(e):
    e.correr(COMPRA)
    e.m.eventos, e.m.precio = [{"momento": T0 + 3000, "apertura": 70.0, "maximo": 72.0, "minimo": 60.0}], 70.0
    e.m.t += 86400
    cuenta = e.correr({})
    perdida = 1000 - cuenta.valor
    return (not cuenta.posiciones and 9 < perdida < 9.2,
            f"El stop sacó a la mesa a 70, no a 90. Perdió US${perdida:.2f} en vez de los US$3 previstos.")


def precio_viejo(e):
    e.m.atraso = 120
    return not e.correr(COMPRA).posiciones and "7 precio viejo" in e.notas, "El Guard rechazó la orden."


def orden_duplicada(e):
    e.correr(COMPRA)
    cuenta = e.correr(COMPRA)
    # Aunque la posición desaparezca de la lectura, el ID impide enviarla otra vez.
    e.ex.estado["posiciones"] = {}
    e.ex._guardar()
    e.correr(COMPRA)
    return (cuenta.posiciones[0].cantidad == .3 and len(e.ex.ordenes()) == 1,
            "Se corrió tres veces el mismo día y hubo una sola orden.")


def stop_perdido(e):
    e.correr(COMPRA)
    e.ex.estado["posiciones"]["BTC"]["stop"] = None
    e.ex._guardar()
    e.m.t += 600
    return not e.correr(COMPRA).posiciones and "perdió su stop" in e.notas, "Cerró la posición sin protección."


def sin_respuesta(e):
    cuenta = e.correr(COMPRA, SinRespuesta)
    e.correr(COMPRA)
    return (cuenta.posiciones[0].cantidad == .3 and len(e.ex.ordenes()) == 1,
            "Preguntó por el ID, encontró la orden y no la repitió.")


def zona_horaria(e):
    antes = os.environ.get("TZ")
    fechas, ids = set(), set()
    try:
        for zona in ("UTC", "America/Santiago", "Asia/Tokyo"):
            os.environ["TZ"] = zona
            time.tzset()
            e.correr(COMPRA)
            fechas.add(fecha(e.m.t))
            ids |= set(e.ex.ordenes())
    finally:
        os.environ.pop("TZ", None)
        if antes is not None:
            os.environ["TZ"] = antes
        time.tzset()
    # Un precio con la hora local en vez de UTC queda 3 horas corrido.
    with tempfile.TemporaryDirectory() as otra:
        corrido = Ensayo(otra)
        corrido.m.atraso = -3 * 3600
        rechazado = not corrido.correr(COMPRA).posiciones
    return (len(fechas) == len(ids) == 1 and rechazado,
            "Con el reloj en tres zonas usó el mismo día y no repitió la orden. Rechazó un precio corrido 3 horas.")


def ejecucion_parcial(e):
    e.m.disponible = .1
    p = e.correr(COMPRA).posiciones[0]
    return p.cantidad == .1 and p.stop == 90, "Se compró un tercio, con stop puesto. No persiguió el resto."


FALLAS = [("Caída repentina del precio", caida_repentina), ("Precio viejo", precio_viejo),
          ("Orden duplicada", orden_duplicada), ("Stop perdido", stop_perdido),
          ("El exchange no responde", sin_respuesta), ("Error de zona horaria", zona_horaria),
          ("Ejecución parcial", ejecucion_parcial)]


def simular():
    """[(falla, resistió, qué pasó)]"""
    filas = []
    for nombre, prueba in FALLAS:
        with tempfile.TemporaryDirectory() as carpeta:
            try:
                bien, detalle = prueba(Ensayo(carpeta))
            except Exception as error:
                bien, detalle = False, f"El motor se cayó: {type(error).__name__}: {error}"
        filas.append((nombre, bien, detalle if bien else f"NO RESISTIÓ. {detalle}"))
    return filas
