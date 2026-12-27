"""Pruebas del motor de cartera y de las reglas de 16 monedas, con precios inventados."""
import math
import random
from datetime import date

import pytest

from mesa.judge.juzgar import mira_el_futuro
from mesa.lab import __main__ as lab
from mesa.lab.cartera import ReglaCartera, correr_cartera
from mesa.lab.motor import Pierna, Regla, correr, sumar
from mesa.lab.strategies import carry_relativo, momentum_16, pares_16, reversion_16, tendencia_16
from tests.test_mesa_lab import CONFIG, azar, d, final, serie


def datos(precios, funding=None, inicio=None):
    return lab.Datos(precios, precios, funding or {m: {} for m in precios}, inicio or {})


@pytest.mark.parametrize("semilla", range(3))
@pytest.mark.parametrize("costo,margen", [(0, 1e-12), (.001, 2e-4)])
def test_una_moneda_coincide_con_el_otro_motor(semilla, costo, margen):
    """Dos simuladores escritos aparte deben dar el mismo resultado día por día. Con costos
    difieren apenas: al invertir una posición, uno descuenta el costo antes de calcular el tamaño."""
    p, r = azar(semilla, 500), random.Random(semilla)
    for i in r.sample(range(5, 499), 25):
        p.pop(d(i))
    senal = {d(i): r.choice([-1, 0, 1]) for i in range(0, 500, 9)}
    a = correr(Regla([Pierna(p, 1, 1, None)], lambda dia, *_: senal.get(dia), .08, "apertura"),
               d(1), d(499), costo)

    def decidir(dia, posiciones):
        s = senal.get(dia)
        lado = (posiciones.get("X", 0) > 0) - (posiciones.get("X", 0) < 0)
        return None if s is None or dia not in p or s == lado else {"X": s}
    b = correr_cartera(ReglaCartera(datos({"X": p}), decidir, stop=.08), d(1), d(499), costo)
    assert list(b.retornos.values()) == pytest.approx(list(a.retornos.values()), abs=margen)
    assert [(o.entrada, o.salida) for o in a.operaciones] == [(o.entrada, o.salida) for o in b.operaciones]


def test_reparto_costos_y_funding():
    p = {"A": serie([100, 100, 110, 110]), "B": serie([100, 100, 90, 90])}
    f = {"A": {d(i): .01 for i in range(4)}, "B": {d(i): .01 for i in range(4)}}
    regla = lambda q: ReglaCartera(q, lambda dia, _: {"A": .5, "B": -.5} if dia == d(0) else None)
    assert final(correr_cartera(regla(datos(p)), d(1), d(3), 0)) == pytest.approx(.10)
    assert final(correr_cartera(regla(datos(p)), d(1), d(3), .001)) == pytest.approx(.099)
    # El comprado paga y el corto cobra: 1% diario sobre 100+110+110 contra 100+90+90.
    assert final(correr_cartera(regla(datos(p, f)), d(1), d(3), 0)) == pytest.approx(.10 - .002)


def test_moneda_retirada_se_cierra_y_no_revive():
    p = {"A": serie([100] * 10), "B": serie([100, 100, 100, 50])}
    r = correr_cartera(ReglaCartera(datos(p), lambda dia, _: {"A": .5, "B": .5} if dia == d(0) else None),
                       d(1), d(9), 0)
    assert final(r) == pytest.approx(-.25)
    assert [o.motivo for o in r.operaciones if o.salida == d(3)] == ["retirada"]


def test_no_opera_antes_del_listado():
    p = {"A": serie([100, 100, 200, 200, 200])}
    r = correr_cartera(ReglaCartera(datos(p, inicio={"A": d(3)}), lambda *_: {"A": 1.0}), d(1), d(4), 0)
    assert final(r) == 0 and r.operaciones[0].entrada == d(3)


def test_stop_de_canasta():
    p = {"A": serie([100, 100, 94, 80, 80])}
    r = correr_cartera(ReglaCartera(datos(p), lambda dia, _: {"A": 1.0} if dia == d(0) else None,
                                    stop_canasta=.05, canasta=True), d(1), d(4), 0)
    # Se ve al cierre (-6%) y se sale a la apertura siguiente.
    assert final(r) == pytest.approx(-.06) and len(r.operaciones) == 1


def grupo(n=900):
    r = random.Random(5)
    p = {f"M{k:02}": azar(k + 1, n) for k in range(10)}
    # M08 y M09 son casi la misma moneda: el par natural.
    p["M09"] = {dia: {c: x * math.exp(.004 * math.sin(i) + .02 * (i % 60 < 4)) for c, x in v.items()}
                for i, (dia, v) in enumerate(p["M08"].items())}
    f = {m: {d(i): r.gauss(k * 1e-4, 2e-4) for i in range(n)} for k, m in enumerate(p)}
    return datos(p, f)


@pytest.mark.parametrize("modulo", [carry_relativo, reversion_16, momentum_16, tendencia_16, pares_16])
def test_ninguna_regla_mira_el_futuro(modulo):
    assert not mira_el_futuro(modulo, grupo(620), d(400), d(619), CONFIG, cortes=8)


@pytest.mark.parametrize("modulo,medida", [
    (carry_relativo, lambda q, m, dia: sum(q.funding[m][sumar(dia, -i)] for i in range(30))),
    (reversion_16, lambda q, m, dia: q.precios[m][dia]["cierre"] / q.precios[m][sumar(dia, -7)]["cierre"])])
def test_canasta_compra_las_bajas_y_vende_las_altas(modulo, medida):
    q = grupo(200)
    domingo = next(d(i) for i in range(60, 70) if date.fromisoformat(d(i)).weekday() == 6)
    orden = modulo.reglas(q)[0].decidir(domingo, {"M00": .1})
    fila = sorted(q.precios, key=lambda m: medida(q, m, domingo))
    assert {m for m, w in orden.items() if w == .125} == set(fila[:4])
    assert {m for m, w in orden.items() if w == -.125} == set(fila[-4:])
    assert modulo.reglas(q)[0].decidir(sumar(domingo, 1), {}) is None


def test_pares_encuentra_el_par_natural_y_no_se_endeuda():
    q, vistos = grupo(), []
    regla = pares_16.reglas(q)[0]

    def espiar(dia, posiciones, decidir=regla.decidir):
        orden = decidir(dia, posiciones)
        if orden:
            vistos.append(orden)
        return orden
    r = correr_cartera(regla._replace(decidir=espiar), d(400), d(899), 0)
    assert any(o.get("M08") and o.get("M08") == -o.get("M09", 0) for o in vistos)
    assert all(sum(abs(w) for w in o.values()) <= 1 + 1e-9 and abs(sum(o.values())) < 1e-9 for o in vistos)
    assert len(r.operaciones) > 0
