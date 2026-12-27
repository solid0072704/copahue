"""Pruebas del laboratorio: precios inventados y comparación con el filtro del Scout."""
import json
import math
import random
from pathlib import Path

import pytest

from mesa.lab import __main__ as lab, motor
from mesa.lab.motor import Pierna, Regla, correr, medir, sumar
from mesa.lab.strategies import funding, momentum_semanal, pares, tendencia
from mesa.scout import filtro

INICIO = "2020-01-01"
CONFIG = json.loads((Path(lab.__file__).parent / "config.json").read_text())


def d(i):
    return sumar(INICIO, i)


def serie(cierres):
    precios, previo = {}, cierres[0]
    for i, c in enumerate(cierres):
        precios[d(i)] = {"apertura": previo, "maximo": max(previo, c), "minimo": min(previo, c), "cierre": c}
        previo = c
    return precios


def azar(semilla, n=1500, vol=.035):
    r, p = random.Random(semilla), [100.0]
    for _ in range(n - 1):
        p.append(p[-1] * math.exp(r.gauss(0, vol)))
    return serie(p)


def regla(precios, decidir, stop=None, pagos=None):
    return Regla([Pierna(precios, 1, 1, pagos)], decidir, stop, "apertura")


def final(resultado):
    return math.prod(1 + r for r in resultado.retornos.values()) - 1


def test_costo_por_cada_lado():
    r = correr(regla(serie([100] * 5), lambda dia, *_: int(dia < d(2))), d(1), d(4), .001)
    assert final(r) == pytest.approx(-.002, abs=1e-5) and len(r.operaciones) == 1


def test_no_gana_con_el_salto_que_genero_la_senal():
    p = serie([100, 100, 200, 200, 200])
    r = correr(regla(p, lambda dia, *_: int(p[dia]["cierre"] > 150)), d(1), d(4), 0)
    assert r.operaciones[0].entrada == d(3) and final(r) == 0


def test_retornos_suman_lo_que_se_movio_el_precio():
    p = azar(1, 100)
    r = correr(regla(p, lambda *_: 1), d(1), d(99), 0)
    assert final(r) == pytest.approx(p[d(99)]["cierre"] / p[d(1)]["apertura"] - 1)


@pytest.mark.parametrize("apertura,perdida", [(100, -.10), (80, -.20)])
def test_stop_paga_el_salto(apertura, perdida):
    p = serie([100] * 5)
    p[d(3)] = {"apertura": apertura, "maximo": 100, "minimo": 70, "cierre": 75}
    r = correr(regla(p, lambda dia, *_: 1 if dia == d(0) else None, .10), d(1), d(4), 0)
    assert r.operaciones[0].motivo == "stop" and final(r) == pytest.approx(perdida)


def test_stop_de_un_corto():
    p = serie([100] * 5)
    p[d(3)] = {"apertura": 100, "maximo": 130, "minimo": 100, "cierre": 125}
    r = correr(regla(p, lambda dia, *_: -1 if dia == d(0) else None, .10), d(1), d(4), 0)
    assert final(r) == pytest.approx(-.10)


def test_comprado_paga_funding_y_corto_cobra():
    pagos = {d(i): .001 for i in range(5)}
    for lado in (1, -1):
        r = correr(regla(serie([100] * 5), lambda *_: lado, None, pagos), d(1), d(4), 0)
        assert final(r) == pytest.approx(-lado * .004, abs=1e-5)


def test_dia_bloqueado_no_pierde_movimiento_ni_funding():
    p, pagos = serie([100, 100, 90, 80, 80]), {d(i): .001 for i in range(5)}
    p[d(3)]["apertura"] = 90
    del p[d(2)]
    r = correr(regla(p, lambda *_: 1, None, pagos), d(1), d(4), 0)
    assert r.retornos[d(2)] == 0
    assert final(r) == pytest.approx(-.2 - .001 * (1 + .8 * 3), abs=5e-4)


def test_descuenta_efectivo_solo_con_posicion():
    r = correr(regla(serie([100] * 11), lambda dia, *_: int(dia < d(5))), d(1), d(10), 0, .365)
    assert sum(r.exceso.values()) == pytest.approx(-.001 * 6, abs=.0011) and final(r) == 0


def test_sharpe_t_y_caida():
    exceso = {d(i): (.02 if i % 2 else -.01) for i in range(730)}
    m = medir(motor.Resultado(exceso, exceso, []))
    esperado = .005 / (.015 * math.sqrt(730 / 729)) * math.sqrt(365)
    assert m["sharpe"] == pytest.approx(esperado) and m["t"] == pytest.approx(esperado * math.sqrt(2))
    assert m["peor_caida"] == pytest.approx(-.01)


def test_calendario_de_revision():
    tramos = lab.revisiones("2020-08-19", CONFIG)
    assert tramos[0] == ("2022-08-24", "2023-02-23") and tramos[-1][1] == "2026-10-31"
    assert all(sumar(a[1], 1) == b[0] for a, b in zip(tramos, tramos[1:]))


@pytest.mark.parametrize("semilla", range(5))
def test_coincide_con_el_filtro_del_scout(semilla):
    """Dos programas distintos deben encontrar las mismas operaciones y la misma ganancia."""
    a, b = azar(semilla), azar(semilla + 50)
    for i in random.Random(semilla).sample(range(1500), 60):
        a.pop(d(i), None)
    casos = [(tendencia.crear(a, None), filtro.tendencia(a)),
             (momentum_semanal.crear(a, None), filtro.momentum_semanal(a)),
             (pares.crear(a, b, None, None), filtro.pares(a, b))]
    for r, esperadas in casos:
        primero = min(set.intersection(*(set(p.precios) for p in r.piernas)))
        obtenidas = correr(r, primero, d(1499), 0).operaciones
        assert [(o.entrada, o.salida) for o in obtenidas] == [(o.entrada, o.salida) for o in esperadas]
        assert [o.bruto for o in obtenidas] == pytest.approx([o.bruto for o in esperadas])


@pytest.mark.parametrize("semilla", range(3))
def test_ninguna_regla_mira_el_futuro(semilla):
    """Cambiar los precios posteriores a un día no puede cambiar lo ocurrido hasta ese día."""
    corte, r = 1100, random.Random(semilla)
    p = {"BTC": azar(semilla), "ETH": azar(semilla + 9)}
    f = {m: {d(i): r.gauss(.0002, .0004) for i in range(1500)} for m in p}

    def alterar(datos):
        return {m: {dia: ({k: x * 3 for k, x in v.items()} if isinstance(v, dict) else v * -5)
                    if dia > d(corte) else v for dia, v in s.items()} for m, s in datos.items()}
    antes = lab.Datos(p, p, f)
    despues = lab.Datos(alterar(p), alterar(p), alterar(f))
    for modulo in (funding, momentum_semanal, tendencia, pares):
        x, y = (lab.probar(modulo.reglas(q), d(400), d(1499), CONFIG) for q in (antes, despues))
        hasta = [dia for dia in x.retornos if dia <= d(corte)]
        assert [x.retornos[k] for k in hasta] == [y.retornos[k] for k in hasta]


def test_funding_cobra_y_descuenta_cuatro_lados():
    p, pagos = serie([100] * 80), {d(i): (.0005 if i < 60 else -.001) for i in range(80)}
    datos = lab.Datos({"BTC": p}, {"BTC": p}, {"BTC": pagos})
    r = correr(funding.reglas(datos)[0], d(30), d(63), .001)  # señal de salida al cierre del 62
    assert [(o.entrada, o.salida) for o in r.operaciones] == [(d(30), d(63))]
    assert final(r) == pytest.approx((29 * .0005 - 4 * .001) / 2 - .002, abs=1e-4)


def test_pagar_funding_no_apalanca():
    """Tras pagar funding, una compra sin deuda se mueve igual que el precio."""
    p, pagos = serie([100] * 200 + [50]), {d(i): .002 for i in range(200)}
    r = correr(regla(p, lambda *_: 1, None, pagos), d(1), d(200), 0)
    assert r.retornos[d(200)] == pytest.approx(-.5)
    assert final(r) == pytest.approx(.998 ** 199 * .5 - 1)


def test_comprar_y_mantener_es_el_precio():
    p = azar(3, 300)
    datos = lab.Datos({"BTC": p}, {}, {"BTC": {d(i): .01 for i in range(300)}})
    r = lab.probar(lab.comprar_y_mantener(datos), d(1), d(299), CONFIG, costo_por_lado=0)
    assert final(r) == pytest.approx(p[d(299)]["cierre"] / p[d(1)]["apertura"] - 1)


def test_pagar_funding_no_mueve_el_stop():
    p, pagos = serie([100] * 100 + [89]), {d(i): .001 for i in range(100)}
    r = correr(regla(p, lambda dia, *_: 1 if dia == d(0) else None, .10, pagos), d(1), d(100), 0)
    assert r.operaciones[0].motivo == "stop"
    assert final(r) == pytest.approx(.999 ** 99 * .9 - 1)
