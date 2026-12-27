"""Pruebas del Regime Agent, con precios inventados."""
import json
import math
from datetime import date, timedelta
from pathlib import Path

import pytest

from mesa.regime import calcular as c

CONFIG = json.loads((Path(c.__file__).parent / "config.json").read_text())


def fecha(i):
    return (date(2025, 1, 1) + timedelta(days=i)).isoformat()


def serie(volatilidad, dias=60):
    """Precio que sube y baja siempre lo mismo: su volatilidad anual es exacta."""
    paso = volatilidad / math.sqrt(365)
    return {fecha(i): 100 * math.exp(paso * (i % 2)) for i in range(dias)}


@pytest.mark.parametrize("vol,tamano,etiqueta", [
    (.05, 1, "calma"), (.10, 1, "calma"), (.15, .667, "calma"), (.20, .50, "calma"),
    (.40, .25, "calma"), (.55, .182, "normal"), (.70, .143, "agitado"), (.90, .111, "agitado")])
def test_tabla_de_la_guia(vol, tamano, etiqueta):
    f = c.calcular(serie(vol), CONFIG)[-1]
    assert f["volatilidad"] == pytest.approx(vol)
    assert f["tamano"] == pytest.approx(tamano, abs=.001) and f["etiqueta"] == etiqueta


def test_formula_94_6():
    precios = serie(.20, 40)
    antes = c.calcular(precios, CONFIG)[-1]["volatilidad"] ** 2 / 365
    precios[fecha(40)] = precios[fecha(39)] * math.exp(.10)
    ahora = c.calcular(precios, CONFIG)[-1]["volatilidad"] ** 2 / 365
    assert ahora == pytest.approx(.94 * antes + .06 * .01)


def test_solo_usa_el_pasado():
    precios = serie(.20, 60)
    completo = c.calcular(precios, CONFIG)
    cortado = c.calcular({d: p for d, p in precios.items() if d <= fecha(45)}, CONFIG)
    precios[fecha(59)] *= 3
    alterado = c.calcular(precios, CONFIG)
    assert completo[:len(cortado)] == cortado and alterado[:-1] == completo[:-1]


def test_subida_y_caida_pesan_igual():
    a, b = serie(.2, 40), serie(.2, 40)
    a[fecha(40)], b[fecha(40)] = a[fecha(39)] * math.exp(.1), b[fecha(39)] * math.exp(-.1)
    assert c.calcular(a, CONFIG)[-1]["tamano"] == pytest.approx(c.calcular(b, CONFIG)[-1]["tamano"])


def test_una_fila_por_dia_y_el_hueco_no_pierde_el_salto():
    precios = serie(.20, 50)
    antes = c.calcular(precios, CONFIG)[-1]
    precios[fecha(52)] = precios[fecha(49)] * .7
    filas = c.calcular(precios, CONFIG, hasta=fecha(53))
    dias = [f["fecha"] for f in filas]
    assert dias == [fecha(i) for i in range(30, 54)]
    assert [f["precio_aprobado"] for f in filas[-4:]] == [0, 0, 1, 0]
    assert filas[-4]["tamano"] == antes["tamano"]
    assert filas[-1]["tamano"] == filas[-2]["tamano"] < antes["tamano"] / 2


def test_nunca_supera_100():
    assert c.tamano(0, .1) == 1 and c.tamano(.01, .1) == 1
