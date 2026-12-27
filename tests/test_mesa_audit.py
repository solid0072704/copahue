"""Pruebas del Auditor: cada revisión debe notar un archivo alterado."""
import copy

import pytest

from mesa.audit import revisar as r
from mesa.audit.__main__ import informe_manana
from mesa.audit.fallas import FALLAS, simular

HOY = "2027-01-15"


def base():
    """Una compra abierta y otra ya cerrada, con cuentas hechas a mano."""
    def fill(id_, moneda, lado, precio, motivo):
        return {"id": id_, "fecha_utc": HOY + "T00:00:00Z", "moneda": moneda, "lado": lado, "motivo": motivo,
                "precio_pagado": precio, "cantidad": "1", "comision_usd": "0.05", "diferencia_pct": "0.01"}
    return {
        "huella": True, "kill": False, "inicial": 1000.0, "costo_supuesto_pct": .1, "trials": [],
        "regime": [{"vale_desde": HOY}], "cuenta": [{"fecha": HOY, "valor": "1010"}],
        "plan": [{"fecha": HOY, "regla": "x", "version": "v", "parte_final_pct": "20",
                  "parte_aprobada_pct": "30", "propuesta_pct": "30"},
                 {"fecha": HOY, "regla": "EFECTIVO", "version": "-", "parte_final_pct": "80",
                  "parte_aprobada_pct": "", "propuesta_pct": ""}],
        "winners": [{"regla": "x", "version": "v"}],
        "veredictos": [{"regla": "x", "version": "v", "veredicto": "ACEPTADA"}],
        "fills": [fill("a", "BTC", "compra", "100", "apertura"), fill("b", "ETH", "venta", "100", "apertura"),
                  fill("c", "ETH", "compra", "90", "cierre")],
        "guard": [{"orden": i, "cantidad": "1", "resultado": "APROBADA"} for i in "abc"],
        # 1000 + 10 de ETH - 0,15 de comisiones - 0,50 de funding.
        "papel": {"efectivo": 1009.35, "funding_pagado": .5,
                  "posiciones": {"BTC": {"lado": 1, "cantidad": 1.0, "stop": 90.0}}}}


def malas(d):
    return [n for n, bien, _ in r.revisiones(d, HOY) if not bien]


def test_todo_en_orden():
    assert malas(base()) == []


@pytest.mark.parametrize("cambio,revision", [
    (lambda d: d.update(huella=False), "Candado del Guard"),
    (lambda d: d["cuenta"][0].update(fecha="2027-01-14"), "Archivos de hoy"),
    (lambda d: d["plan"].clear(), "Archivos de hoy"),
    (lambda d: d["winners"].clear(), "Dinero solo a reglas aprobadas"),
    (lambda d: d["veredictos"][0].update(veredicto="RECHAZADA"), "Dinero solo a reglas aprobadas"),
    (lambda d: d["plan"][0].update(parte_final_pct="36"), "Topes del reparto"),
    (lambda d: d["guard"].pop(), "Cada orden tuvo permiso del Guard"),
    (lambda d: d["guard"][0].update(cantidad="0.5"), "Cada orden tuvo permiso del Guard"),
    (lambda d: d["papel"]["posiciones"]["BTC"].update(stop=None), "Stops puestos"),
    (lambda d: d["papel"].update(efectivo=1019.35), "La cuenta cuadra con sus ejecuciones"),
    (lambda d: d["papel"]["posiciones"]["BTC"].update(cantidad=2.0), "La cuenta cuadra con sus ejecuciones"),
    (lambda d: d["fills"][0].update(diferencia_pct="0.5"), "Costo real contra el supuesto")])
def test_nota_cada_alteracion(cambio, revision):
    d = base()
    cambio(d)
    assert malas(d) == [revision]


def test_orden_repetida():
    d = base()
    d["fills"].append(copy.deepcopy(d["fills"][0]))
    assert "Órdenes sin repetir" in malas(d)


def test_brecha_de_la_guia():
    # 25 días a -0,1% contra +0,1% probado, con 0,5% de volatilidad: -0,2 / (0,5 / 5).
    assert r.brecha([-.001] * 25, .001, .005) == pytest.approx(-2.0)
    assert r.brecha([], .001, .005) is None


def cuenta_viva(dias, diario):
    return [{"fecha": f"2027-{1 + i // 28:02}-{1 + i % 28:02}", "valor": str(1000 * (1 + diario) ** i)}
            for i in range(dias + 1)]


@pytest.mark.parametrize("dias,diario,frase", [
    (10, .001, "Faltan 20 días"), (30, .001, "go live"), (30, -.005, "dejar de operarla")])
def test_que_propone(dias, diario, frase):
    fills = [{"fecha_utc": "2027-01-01T00:00:00Z"}]
    assert frase in r.comparar_con_la_prueba(cuenta_viva(dias, diario), fills, (.001, .005))[1]


def test_sin_reglas_no_inventa_un_numero():
    assert r.comparar_con_la_prueba([], [], None)[0] is None


def test_una_sola_pregunta_y_la_mas_urgente():
    d = base()
    assert "Ninguna" in informe_manana(d, [], HOY, "")
    d["plan"][0]["propuesta_pct"] = "35"
    assert "¿Apruebas subir" in informe_manana(d, [], HOY, "")
    assert "¿Quieres que la investigue?" in informe_manana(d, [("Z", False, "t")], HOY, "")
    d["kill"] = True
    texto = informe_manana(d, [("Z", False, "t")], HOY, "")
    assert "KILL" in texto and texto.count("¿Quieres") == 1


def test_resiste_las_siete_fallas():
    filas = simular()
    assert len(FALLAS) == 7 and all(bien for _, bien, _ in filas), filas
