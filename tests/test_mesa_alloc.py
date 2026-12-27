"""Pruebas del Allocator. Como no hay reglas aprobadas, usan reglas y precios inventados."""
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesa.alloc import __main__ as alloc, repartir as r
from mesa.lab import __main__ as lab
from mesa.lab.strategies import momentum_semanal
from tests.test_mesa_lab import CONFIG as LAB, azar, d

CONFIG = json.loads((Path(r.__file__).parent / "config.json").read_text())
HOY = d(900)


def ondas(vols, ganancia=5.0, n=720):
    """Series sin correlación entre sí y con volatilidad exacta."""
    series = {}
    for k, vol in enumerate(vols):
        x = [math.sin(2 * math.pi * (k + 1) * i / n) for i in range(n)]
        escala = vol / r.volatilidad(dict(enumerate(x)))
        series[f"r{k}"] = {d(i): v * escala + ganancia * vol ** 2 / 365 for i, v in enumerate(x)}
    return series


def test_ejemplo_de_la_guia():
    partes, _ = r.repartir(ondas([.20, .10, .10, .20]), CONFIG)
    assert [round(p, 2) for p in partes.values()] == [.17, .33, .33, .17]


@pytest.mark.parametrize("rho,esperado", [(0, .045), (.3, .066), (.7, .087), (1, .10)])
def test_riesgo_del_fondo_de_la_guia(rho, esperado):
    n = range(5)
    total = r.riesgo_conjunto({i: .2 for i in n}, {i: .1 for i in n},
                              {(a, b): rho for a in n for b in n if a != b})
    assert total == pytest.approx(esperado, abs=.0006)


def test_tope_y_el_resto_en_efectivo():
    partes, _ = r.repartir(ondas([.10, .10]), CONFIG)
    assert list(partes.values()) == pytest.approx([.35, .35])


def test_dos_reglas_gemelas_comparten_un_puesto():
    s = ondas([.10, .10, .10])
    s["gemela"] = {k: v * 1.0001 for k, v in s["r0"].items()}
    partes, detalle = r.repartir(s, CONFIG)
    assert partes["r0"] + partes["gemela"] == pytest.approx(partes["r1"], abs=.001)
    assert detalle["reglas"]["r0"]["grupo"] == ["gemela"]


def test_sin_dias_comunes_supone_lo_peor():
    s = ondas([.1, .1])
    s["r1"] = {d(i + 5000): v for i, v in enumerate(s["r1"].values())}
    partes, _ = r.repartir(s, CONFIG)
    assert sum(partes.values()) == pytest.approx(.35)


def test_kelly_recorta_y_una_perdedora_recibe_cero():
    partes, _ = r.repartir(ondas([.1, .1], ganancia=.4), CONFIG)
    assert list(partes.values()) == pytest.approx([.1, .1], abs=1e-6)  # 0,25 x 0,4
    assert set(r.repartir(ondas([.1, .1], ganancia=-1), CONFIG)[0].values()) == {0}


def test_nunca_se_endeuda():
    azaroso = random.Random(2)
    for _ in range(200):
        s = ondas([azaroso.uniform(.02, .9) for _ in range(azaroso.randint(1, 9))], azaroso.uniform(-1, 9))
        partes = r.repartir(s, CONFIG)[0].values()
        assert sum(partes) <= 1 + 1e-9 and max(partes) <= .35 + 1e-9 and min(partes) >= 0


def test_bajar_es_automatico_y_subir_no():
    assert r.aplicar_aprobacion({"a": .1, "b": .3, "nueva": .2}, {"a": .2, "b": .2, "vieja": .3}) == \
        {"a": .1, "b": .2, "nueva": 0}


def fila(moneda, vale, tamano="50", aprobado="1"):
    return {"moneda": moneda, "vale_desde": vale, "tamano_pct": tamano, "precio_aprobado": aprobado}


def test_regime_vencido_o_sin_precio_vale_cero():
    filas = [fila("A", HOY), fila("B", d(899)), fila("C", HOY, aprobado="0"),
             fila("D", HOY, "30"), fila("D", d(901), "90")]
    assert alloc.tamanos(filas, HOY) == {"A": .5, "B": 0, "C": 0, "D": .3}


def plan(aprobar, previo=(), modulo=None, regimen=None):
    p = {m: azar(k) for k, m in enumerate(("BTC", "ETH"))}
    datos = lab.Datos(p, p, {m: {} for m in p})
    # Siempre comprada en un mercado que sube: gana de sobra.
    for m in p:
        for i, dia in enumerate(p[m]):
            p[m][dia] = {c: v * math.exp(.004 * i) for c, v in p[m][dia].items()}
    mod = modulo or SimpleNamespace(NOMBRE="x", reglas=lab.comprar_y_mantener)
    ganadora = {"regla": "x", "version": "v1", "desde": d(100), "hasta": d(800)}
    return alloc.planificar([ganadora], {("x", "v1"): mod if modulo is not False else None}, datos,
                            regimen or [fila("BTC", HOY, "20"), fila("ETH", HOY, "40")],
                            list(previo), HOY, CONFIG, LAB, aprobar)


def test_una_regla_nueva_espera_el_ok():
    filas, texto = plan(False)
    assert filas[0][5] == 0 and filas[-1][1] == "EFECTIVO" and filas[-1][5] == 1
    assert "Espera tu OK" in texto


def test_con_ok_recibe_su_parte_por_el_regime():
    filas, texto = plan(True)
    assert filas[0][3] == pytest.approx(.35) and filas[0][5] == pytest.approx(.35 * .30)
    assert sum(f[5] for f in filas) == pytest.approx(1) and "Espera tu OK" not in texto
    assert "todas repiten su peor caída" in texto


def test_el_ok_se_recuerda_y_no_vale_para_otra_version():
    previo = {"regla": "x", "version": "v1", "parte_aprobada_pct": "20"}
    assert plan(False, [previo])[0][0][3] == pytest.approx(.20)
    assert plan(False, [{**previo, "version": "v0"}])[0][0][3] == 0


def test_archivo_cambiado_recibe_cero():
    filas, texto = plan(True, modulo=False)
    assert len(filas) == 1 and filas[0][5] == 1 and "su archivo cambió" in texto


def test_sin_ganadoras_todo_en_efectivo():
    filas, texto = alloc.planificar([], {}, None, [], [], HOY, CONFIG, LAB, True)
    assert filas == [[HOY, "EFECTIVO", "-", "", "", 1, ""]] and "vacío" in texto


def test_la_version_debe_ser_la_aprobada():
    clave = {"regla": momentum_semanal.NOMBRE, "version": "inventada"}
    assert alloc.cargar_reglas([clave]) == {(momentum_semanal.NOMBRE, "inventada"): None}
