"""Pruebas del Guard: cada revisión se rompe a propósito."""
import random

import pytest

from mesa.risk import guard as g, huella as h
from mesa.risk.__main__ import AHORA, CASOS, CUENTA, ORDEN, PRECIO, correr_caso

LIMITES = g.cargar_limites()


def pedir(tmp_path, orden=ORDEN, cuenta=CUENTA, precio=PRECIO, ahora=AHORA):
    return g.autorizar(orden, cuenta, precio, ahora, tmp_path / "KILL", tmp_path / "guard.csv")


@pytest.mark.parametrize("caso", CASOS, ids=lambda c: c[0])
def test_caso(caso):
    decision, bien = correr_caso(caso)
    assert bien, decision


def test_limites_de_la_guia():
    assert LIMITES == {"riesgo_por_operacion": .005, "perdida_diaria": .02, "caida_mitad": .05,
                       "caida_cuarto": .10, "caida_parar": .15, "riesgo_abierto_total": .03,
                       "segundos_precio": 60, "exposicion_total": 1.0}


def test_las_ventas_en_corto_se_miden_igual(tmp_path):
    corto = ORDEN._replace(lado=-1, stop=105.0)
    assert pedir(tmp_path, corto).aprobada
    assert not pedir(tmp_path, corto._replace(cantidad=1.01)).aprobada
    assert not pedir(tmp_path, corto._replace(stop=95.0)).aprobada


def test_caida_de_15_deja_parada_la_mesa(tmp_path):
    assert not pedir(tmp_path, cuenta=CUENTA._replace(valor=850.0, inicio_dia=850.0)).aprobada
    # Aunque la cuenta se recupere, sigue parada hasta borrar KILL.
    assert pedir(tmp_path).motivos == ["1 KILL: existe el archivo de parada"]
    (tmp_path / "KILL").unlink()
    assert pedir(tmp_path).aprobada


def test_kill_y_precio_viejo_tambien_frenan_un_cierre(tmp_path):
    abierta = CUENTA._replace(posiciones=(g.Posicion("BTC", 1, 1.0, 100.0, 95.0),))
    cierre = ORDEN._replace(lado=-1, stop=None)
    assert pedir(tmp_path, cierre, abierta).aprobada
    assert not pedir(tmp_path, cierre, abierta, PRECIO._replace(momento=AHORA - 61)).aprobada
    (tmp_path / "KILL").touch()
    assert not pedir(tmp_path, cierre, abierta).aprobada


def test_un_cierre_mayor_que_la_posicion_no_es_cierre(tmp_path):
    abierta = CUENTA._replace(posiciones=(g.Posicion("BTC", 1, 1.0, 100.0, 95.0),))
    assert not pedir(tmp_path, ORDEN._replace(lado=-1, cantidad=1.5, stop=None), abierta).aprobada


def test_posicion_abierta_sin_stop_bloquea_lo_nuevo(tmp_path):
    abierta = CUENTA._replace(posiciones=(g.Posicion("ETH", 1, .1, 100.0, None),))
    assert any(m.startswith("6 ") for m in pedir(tmp_path, cuenta=abierta).motivos)


def test_cuenta_vieja_o_de_otro_dia(tmp_path):
    assert not pedir(tmp_path, cuenta=CUENTA._replace(momento=AHORA - 60)).aprobada
    assert not pedir(tmp_path, cuenta=CUENTA._replace(dia="2020-01-01")).aprobada
    assert not pedir(tmp_path, precio=PRECIO._replace(momento=AHORA + 3600)).aprobada
    assert not pedir(tmp_path, precio=PRECIO._replace(moneda="ETH")).aprobada


@pytest.mark.parametrize("malo", [None, "1", True, 0, -1, float("inf"), float("nan")])
@pytest.mark.parametrize("campo", ["cantidad", "entrada"])
def test_datos_malos(tmp_path, campo, malo):
    assert not pedir(tmp_path, ORDEN._replace(**{campo: malo})).aprobada


def test_ante_un_error_rechaza(tmp_path, monkeypatch):
    assert not pedir(tmp_path, cuenta=None).aprobada
    assert not g.autorizar(ORDEN, CUENTA, PRECIO, AHORA, tmp_path / "KILL", tmp_path / "no" / "x.csv").aprobada
    monkeypatch.setattr(g, "AQUI", tmp_path)  # sin limites.json
    assert not pedir(tmp_path).aprobada


def test_el_tamano_calculado_siempre_respeta_el_limite(tmp_path):
    r = random.Random(1)
    for _ in range(500):
        valor, entrada, lado = r.uniform(850.1, 5000), 10 ** r.uniform(-2, 5), r.choice([1, -1])
        cuenta = CUENTA._replace(valor=valor, inicio_dia=valor, maximo=valor * r.uniform(1, 1.17))
        stop = entrada * (1 - lado * r.uniform(.01, .3))
        cantidad = g.tamano(cuenta, entrada, stop, LIMITES, 6)
        if not cantidad:
            continue
        orden = ORDEN._replace(lado=lado, cantidad=cantidad, entrada=entrada, stop=stop)
        assert g.revisar(orden, cuenta, PRECIO._replace(valor=entrada), LIMITES, False, AHORA) == []
        doble = orden._replace(cantidad=cantidad * 2)
        assert g.revisar(doble, cuenta, PRECIO._replace(valor=entrada), LIMITES, False, AHORA)


def test_anota_cada_decision(tmp_path):
    pedir(tmp_path)
    pedir(tmp_path, ORDEN._replace(stop=None))
    lineas = (tmp_path / "guard.csv").read_text().splitlines()
    assert len(lineas) == 3 and "APROBADA" in lineas[1] and "RECHAZADA" in lineas[2]


def test_la_huella_detecta_cualquier_cambio(tmp_path):
    risk, sello = tmp_path / "risk", tmp_path / "sello"
    risk.mkdir()
    (risk / "a.py").write_text("x = 1")
    assert not h.intacta(risk, sello)
    sello.write_text(h.huella(risk))
    assert h.intacta(risk, sello)
    (risk / "a.py").write_text("x = 2")
    assert not h.intacta(risk, sello)
    (risk / "a.py").write_text("x = 1")
    (risk / "b.py").touch()
    assert not h.intacta(risk, sello)
