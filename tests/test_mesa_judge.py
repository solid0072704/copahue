"""Pruebas del Judge: cada una intenta colar una regla que no debe pasar."""
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesa.judge import juzgar as j
from mesa.lab import __main__ as lab
from mesa.lab.motor import Pierna, Regla, medir, sumar

CONFIG = json.loads((Path(lab.__file__).parent / "config.json").read_text())
DESDE, HASTA = "2021-01-01", "2023-12-31"


@pytest.mark.parametrize("n,esperada", [(1, 3), (10, 3), (100, 3.28), (1000, 3.88), (10000, 4.41)])
def test_marca_de_la_guia(n, esperada):
    assert j.marca(n) == pytest.approx(esperada, abs=.006)


def test_cuenta_todas_las_reglas():
    f = lambda r, v: {"regla": r, "version": v}
    trials = [f("a", "1"), f("a", "1"), f("a", "2"), f("b", "1"), f("comprar y mantener", "-")]
    tabla = "# x\n\n| Fecha | Regla |\n|---|---|\n| 1 | c |\n| 2 | d |\n"
    assert j.contar_reglas(trials, j.contar_descartadas(tabla)) == 5


def mercado():
    """Los lunes sube 2% y el resto de los días cae: una regla que sabe eso gana de verdad."""
    r, p, precios, inicio = random.Random(1), 100.0, {}, "2020-12-01"
    for i in range(1200):
        dia = sumar(inicio, i)
        c = p * math.exp((.02 if i % 7 == 0 else -.0035) + r.gauss(0, .004))
        precios[dia] = {"apertura": p, "maximo": max(p, c), "minimo": min(p, c), "cierre": c}
        p = c
    return lab.Datos({"BTC": precios}, {"BTC": precios}, {"BTC": {}}), inicio


def indice(dia):
    from datetime import date
    return (date.fromisoformat(dia) - date(2020, 12, 1)).days


def modulo(decidir):
    return SimpleNamespace(reglas=lambda datos: [
        Regla([Pierna(datos.precios["BTC"], 1, 1, None)],
              lambda dia, pos, ent: decidir(datos.precios["BTC"], dia), None, "apertura")])


BUENA = modulo(lambda p, dia: int(indice(dia) % 7 == 6))


def anotar(mod, datos, **cambios):
    m = medir(lab.probar(mod.reglas(datos), DESDE, HASTA, {**CONFIG, **cambios}))
    return {"desde": DESDE, "hasta": HASTA, "operaciones": str(m["operaciones"]),
            "retorno_anual_pct": f"{m['retorno_anual'] * 100:.2f}",
            "volatilidad_pct": f"{m['volatilidad'] * 100:.2f}", "sharpe": f"{m['sharpe']:.2f}",
            "t": f"{m['t']:.2f}", "peor_caida_pct": f"{m['peor_caida'] * 100:.2f}"}


def test_una_regla_buena_de_verdad_pasa():
    datos, _ = mercado()
    veredicto, motivos, _ = j.juzgar(BUENA, anotar(BUENA, datos), datos, CONFIG, 10)
    assert veredicto == "ACEPTADA", motivos


@pytest.mark.parametrize("campo", ["sharpe", "t", "retorno_anual_pct", "operaciones"])
def test_resultado_inflado_2_por_ciento(campo):
    datos, _ = mercado()
    fila = anotar(BUENA, datos)
    fila[campo] = str(float(fila[campo]) * 1.02)
    assert "no se repite" in j.juzgar(BUENA, fila, datos, CONFIG, 10)[1][0]


def test_regla_que_mira_el_futuro():
    datos, _ = mercado()

    def tramposa(p, dia):
        sig = p.get(sumar(dia, 1))
        return int(bool(sig) and sig["cierre"] > sig["apertura"])
    mod = modulo(tramposa)
    assert "usa datos del futuro" in j.juzgar(mod, anotar(mod, datos), datos, CONFIG, 10)[1]


@pytest.mark.parametrize("adelanto", [1, 3, 10])
def test_trampa_en_una_senal_semanal(adelanto):
    """La trampa mira algunos días adelante y decide una vez por semana."""
    datos, _ = mercado()

    def tramposa(p, dia):
        if indice(dia) % 7 or sumar(dia, adelanto) not in p:
            return None
        return int(p[sumar(dia, adelanto)]["cierre"] > p[sumar(dia, 1)]["apertura"])
    assert j.mira_el_futuro(modulo(tramposa), datos, DESDE, HASTA, CONFIG)


def test_resultado_sin_costos():
    datos, _ = mercado()
    gratis = {**CONFIG, "costo_por_lado": 0.0}
    assert "no paga costos" in j.juzgar(BUENA, anotar(BUENA, datos, costo_por_lado=0.0), datos, gratis, 10)[1]


def test_pocas_operaciones_y_una_mitad_perdedora():
    datos, _ = mercado()
    mod = modulo(lambda p, dia: int(indice(dia) % 7 == 6 if dia < "2022-01-01" else indice(dia) % 70 == 3))
    texto = " ".join(j.juzgar(mod, anotar(mod, datos), datos, CONFIG, 10)[1])
    assert "menos de 100" in texto and "ambas mitades" in texto


def test_mil_reglas_al_azar_no_pasan():
    """Con suficientes intentos, la mejor regla inútil supera t = 3; la marca la detiene."""
    r = random.Random(7)
    mejores = [max(r.gauss(0, 1) for _ in range(1000)) for _ in range(200)]
    assert sum(t >= 3 for t in mejores) > 100
    assert sum(t >= j.marca(1000) for t in mejores) <= 20
