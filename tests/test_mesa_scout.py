"""Pruebas del filtro de costos del Scout, con precios inventados."""
import pytest

from mesa.scout import filtro
from mesa.scout.filtro import Operacion, simular, sumar


def serie(cierres, inicio="2024-01-01", **cambios):
    precios, previo = {}, cierres[0]
    for i, c in enumerate(cierres):
        precios[sumar(inicio, i)] = {"apertura": previo, "maximo": max(previo, c),
                                     "minimo": min(previo, c), "cierre": c}
        previo = c
    return precios


def test_ejemplo_de_la_guia():
    ops = [Operacion("", "", 0.01, "")] * 55 + [Operacion("", "", -0.01, "")] * 45
    r = filtro.resumir(ops)
    assert round(r["bruto"], 6) == 0.001 and round(r["neto"], 6) == -0.001
    assert r["veredicto"].startswith("descartada")


def test_pocas_operaciones_no_descartan():
    assert "no concluyente" in filtro.resumir([Operacion("", "", -0.5, "")] * 5)["veredicto"]


def test_opera_al_dia_siguiente_de_la_senal():
    p = serie([100, 100, 200, 200])  # el salto ocurre el día 2
    inicio = "2024-01-01"
    # Señal al cierre del día 2, después del salto: no puede ganar nada.
    ops = simular([(p, 1)], lambda d, _: int(d >= sumar(inicio, 2)))
    assert ops[0].entrada == sumar(inicio, 3) and ops[0].bruto == 0


@pytest.mark.parametrize("apertura,esperado", [(95, -0.10), (80, -0.20)])
def test_stop_y_salto_de_precio(apertura, esperado):
    p = serie([100, 100, 100])
    p["2024-01-04"] = {"apertura": apertura, "maximo": apertura, "minimo": 75, "cierre": 78}
    ops = simular([(p, 1)], lambda d, _: 1 if d == "2024-01-01" else None, stop=0.10)
    assert ops[0].motivo == "stop" and ops[0].bruto == pytest.approx(esperado)


def test_corto_gana_si_baja():
    p = serie([100, 100, 50])
    assert simular([(p, 1)], lambda *_: -1)[0].bruto == pytest.approx(0.5)


def test_dos_piernas_se_cancelan():
    p = serie([100, 100, 150])
    assert simular([(p, .5), (p, .5)], lambda *_: 1)[0].bruto == 0


def test_dia_bloqueado_no_da_senal():
    p = serie([100] * 10)
    del p["2024-01-02"]
    assert filtro.retorno(p, "2024-01-09", 7) is None


def test_reversion_paga_cada_semana():
    a, b = serie([100 + i for i in range(36)]), serie([100] * 36)
    ops = filtro.reversion(a, b)
    assert len(ops) == 4 and all(o.bruto < 0 for o in ops)


def test_pares_entra_y_sale():
    base = [100 + (1 if i % 2 else -1) for i in range(370)]
    a = serie(base + [102.5, 102.5, 102.5, 99, 99, 99])
    ops = filtro.pares(a, serie([100] * len(a)))
    assert len(ops) == 1 and ops[0].motivo == "señal" and ops[0].bruto > 0


def test_funding_cobra_solo_despues_de_entrar():
    pagos = {sumar("2024-01-01", i): 0.0005 if i < 40 else -0.001 for i in range(60)}
    ops = filtro.funding(pagos, serie([100] * 60))
    assert ops[0].entrada == sumar("2024-01-01", 30) and ops[0].salida == sumar("2024-01-01", 42)
    assert ops[0].bruto == pytest.approx((10 * 0.0005 - 3 * 0.001) / 2)


def test_funding_sale_si_el_precio_sube_mucho():
    pagos = {sumar("2024-01-01", i): 0.0005 for i in range(60)}
    ops = filtro.funding(pagos, serie([100] * 35 + [130] * 25))
    assert ops[0].motivo == "stop"


def test_solo_mira_los_primeros_24_meses():
    assert filtro.fin_practica("2020-08-19") == "2022-08-18"
    assert list(filtro.recortar({"2022-08-18": 1, "2022-08-19": 2}, "2022-08-18")) == ["2022-08-18"]


def test_pares_exige_un_ano_completo():
    base = [100 + (1 if i % 2 else -1) for i in range(300)]
    a = serie(base + [102.5, 102.5, 99, 99])
    assert filtro.pares(a, serie([100] * len(a))) == []


def test_pares_tolera_dias_bloqueados():
    base = [100 + (1 if i % 2 else -1) for i in range(370)]
    a = serie(base + [102.5, 102.5, 102.5, 99, 99, 99])
    for i in range(100, 180):
        del a[sumar("2024-01-01", i)]
    assert len(filtro.pares(a, serie([100] * 376))) == 1
