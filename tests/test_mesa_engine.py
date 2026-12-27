"""Pruebas del motor de órdenes con un mercado inventado. Nada sale a internet."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesa.engine import motor as mo, senales
from mesa.engine.papel import CuentaPapel
from mesa.engine.senales import Objetivo
from mesa.lab import __main__ as lab
from mesa.lab.cartera import ReglaCartera
from mesa.lab.motor import Pierna, Regla
from tests.test_mesa_lab import d, serie

CONFIG = json.loads((Path(mo.__file__).parent / "config.json").read_text())
T0 = 1_800_000_000.0


class Falso:
    """Mercado con un precio por moneda y órdenes en espera a su alrededor."""
    def __init__(self, **precios):
        self.t, self.precios, self.profundidad = T0, precios, 1000.0
        self.eventos, self.tasas, self.atraso = {}, [], 0
        self.fichas = {m: {"decimales": 3, "volumen": 1e9, "activa": True} for m in precios}

    def ahora(self):
        return self.t

    def libro(self, m):
        p = self.precios[m]
        return {"momento": self.t - self.atraso, "compras": [(p * .9999, self.profundidad)],
                "ventas": [(p * 1.0001, self.profundidad)]}

    def velas(self, m, desde, hasta):
        return [v for v in self.eventos.get(m, []) if desde <= v["momento"] < hasta]

    def funding(self, m, desde, hasta):
        return [x for x in self.tasas if desde < x[0] <= hasta]


class Mesa:
    """Cada corrida lee todo desde el disco, como un programa recién iniciado."""
    def __init__(self, carpeta, mercado, exchange=CuentaPapel):
        self.c, self.m, self.clase, self.historia = carpeta, mercado, exchange, []

    def correr(self, metas):
        ex = self.clase(self.c / "papel.json", self.m, CONFIG)
        self.motor = mo.Motor(ex, self.m, CONFIG, self.historia, {"A": .03}, self.c / "KILL", self.c / "guard.csv")
        try:
            return self.motor.correr(metas)
        finally:
            self.motor.anotar_ejecuciones(self.c / "fills.csv")

    def fills(self):
        return lab.leer(self.c / "fills.csv")

    def dia_siguiente(self, cuenta):
        self.historia.append({"fecha": mo.fecha(self.m.t), "valor": cuenta.valor, "maximo": cuenta.maximo})
        self.m.t += 86400


@pytest.fixture
def mesa(tmp_path):
    return Mesa(tmp_path, Falso(A=100.0, B=50.0))


SUBE = {"A": Objetivo(.03, True, .10)}


def test_sin_objetivos_no_hace_nada(mesa):
    cuenta = mesa.correr({})
    assert cuenta.valor == 1000 and not cuenta.posiciones and not mesa.fills()


def test_abre_con_stop_y_cuentas_exactas(mesa):
    cuenta = mesa.correr(SUBE)
    p, f = cuenta.posiciones[0], mesa.fills()[0]
    # US$30 a 100: 0,3 unidades compradas a 100,01, con comisión de 0,045%.
    assert (p.cantidad, p.stop) == (.3, 90.0)
    assert cuenta.valor == pytest.approx(1000 - .3 * .01 - .3 * 100.01 * .00045)
    assert float(f["precio_pagado"]) == pytest.approx(100.01) and float(f["precio_planeado"]) == 100
    assert float(f["diferencia_pct"]) == pytest.approx(.01)
    assert float(f["costo_estimado_pct"]) == pytest.approx(3 * math.sqrt(30.003 / 1e9), abs=1e-4)


def test_el_riesgo_limita_el_tamano(mesa):
    cuenta = mesa.correr({"A": Objetivo(.35, True, .10)})
    p = cuenta.posiciones[0]
    assert 4.9 < p.cantidad * (100.1 - p.stop) <= 5.0


def test_correr_dos_veces_no_duplica(mesa):
    mesa.correr(SUBE)
    cuenta = mesa.correr(SUBE)
    assert cuenta.posiciones[0].cantidad == .3 and len(mesa.fills()) == 1


class CortaAntes(CuentaPapel):
    def enviar(self, *a):
        raise KeyboardInterrupt


class CortaDespues(CuentaPapel):
    def enviar(self, *a):
        super().enviar(*a)
        raise KeyboardInterrupt


class SinRespuesta(CuentaPapel):
    """El exchange recibió la orden, pero la respuesta nunca llegó."""
    def enviar(self, *a):
        super().enviar(*a)
        raise TimeoutError


@pytest.mark.parametrize("corte", [CortaAntes, CortaDespues])
def test_corte_a_mitad_de_una_orden(tmp_path, corte):
    mesa = Mesa(tmp_path, Falso(A=100.0), corte)
    with pytest.raises(KeyboardInterrupt):
        mesa.correr(SUBE)
    mesa.clase = CuentaPapel
    cuenta = mesa.correr(SUBE)
    assert cuenta.posiciones[0].cantidad == .3 and len(mesa.fills()) == 1


def test_timeout_pregunta_y_no_reenvia(tmp_path):
    mesa = Mesa(tmp_path, Falso(A=100.0), SinRespuesta)
    cuenta = mesa.correr(SUBE)
    assert cuenta.posiciones[0].cantidad == .3 and len(mesa.fills()) == 1


def test_stop_entre_corridas_y_no_vuelve_a_entrar(mesa):
    mesa.dia_siguiente(mesa.correr(SUBE))
    mesa.m.eventos["A"] = [{"momento": T0 + 3000, "apertura": 85.0, "maximo": 86.0, "minimo": 80.0}]
    mesa.m.precios["A"] = 100.0
    cuenta = mesa.correr({"A": Objetivo(.03, False, .10)})
    assert not cuenta.posiciones and mesa.fills()[1]["motivo"] == "stop"
    # Abrió bajo el stop: sale a 85, no a 90, menos el deslizamiento.
    assert float(mesa.fills()[1]["precio_pagado"]) == pytest.approx(85 * .999)


def test_stop_de_un_corto(mesa):
    mesa.dia_siguiente(mesa.correr({"A": Objetivo(-.03, True, .10)}))
    mesa.m.eventos["A"] = [{"momento": T0 + 3000, "apertura": 100.0, "maximo": 111.0, "minimo": 99.0}]
    cuenta = mesa.correr({})
    assert not cuenta.posiciones and float(mesa.fills()[1]["precio_pagado"]) == pytest.approx(110 * 1.001)


def test_funding_se_cobra_una_sola_vez(mesa):
    antes = mesa.correr(SUBE).valor
    mesa.m.tasas = [(T0 + 3600, .01)]
    mesa.m.t += 7200
    for _ in range(2):
        cuenta = mesa.correr(SUBE)
    assert cuenta.valor == pytest.approx(antes - .3 * 100.01 * .01)


def test_cierra_y_despues_invierte(mesa):
    mesa.dia_siguiente(mesa.correr(SUBE))
    cuenta = mesa.correr({"A": Objetivo(-.03, True, .10)})
    assert cuenta.posiciones[0].lado == -1 and cuenta.posiciones[0].stop == 110.0
    assert [f["motivo"] for f in mesa.fills()] == ["apertura", "cierre", "apertura"]


def test_reduce_pero_nunca_agranda(mesa):
    mesa.dia_siguiente(mesa.correr(SUBE))
    cuenta = mesa.correr({"A": Objetivo(.045, True, .10)})
    assert cuenta.posiciones[0].cantidad == .3
    mesa.dia_siguiente(cuenta)
    assert mesa.correr({"A": Objetivo(.015, True, .10)}).posiciones[0].cantidad == pytest.approx(.15, abs=.002)


def test_ejecucion_parcial(mesa):
    mesa.m.profundidad = .1
    cuenta = mesa.correr(SUBE)
    assert cuenta.posiciones[0].cantidad == .1 and cuenta.posiciones[0].stop == 90.0
    assert mesa.correr(SUBE).posiciones[0].cantidad == .1


def test_bajo_el_minimo_no_opera(mesa):
    assert not mesa.correr({"A": Objetivo(.009, True, .10)}).posiciones
    assert "bajo el mínimo" in mesa.motor.notas[0]


def test_maximo_uno_por_ciento_del_volumen(mesa):
    mesa.m.fichas["A"]["volumen"] = 2000.0
    assert mesa.correr(SUBE).posiciones[0].cantidad == .2


def test_kill_detiene_todo(mesa):
    mesa.correr(SUBE)
    (mesa.c / "KILL").touch()
    mesa.m.t += 86400
    assert mesa.correr({}).posiciones and len(mesa.fills()) == 1


def test_caida_de_15_crea_kill_sin_esperar_una_orden(mesa):
    mesa.historia = [{"fecha": "2020-01-01", "valor": 1000.0, "maximo": 1200.0}]
    mesa.correr(SUBE)
    assert (mesa.c / "KILL").exists() and not mesa.fills()


def test_precio_viejo_lo_frena_el_guard(mesa):
    mesa.m.atraso = 61
    assert not mesa.correr(SUBE).posiciones and "7 precio viejo" in mesa.motor.notas[0]


def test_perdida_del_dia_frena_abrir_pero_no_cerrar(mesa):
    mesa.dia_siguiente(mesa.correr(SUBE))
    mesa.historia[-1]["valor"] = 1030.0
    cuenta = mesa.correr({"B": Objetivo(.03, True, .10)})
    assert not cuenta.posiciones and "4 pérdida del día" in " ".join(mesa.motor.notas)


@pytest.mark.parametrize("precio,decimales,abajo,arriba", [
    (49855.37, 5, 49855, 49856), (123456.7, 5, 123456, 123457), (1.234567, 1, 1.2345, 1.2346),
    (.0488234, 0, .048823, .048824), (100.0, 3, 100.0, 100.0)])
def test_redondeo_de_precios(precio, decimales, abajo, arriba):
    assert mo.redondear(precio, decimales, False) == pytest.approx(abajo)
    assert mo.redondear(precio, decimales, True) == pytest.approx(arriba)


# --- Señales ---

def modulo(reglas):
    return SimpleNamespace(NOMBRE="x", reglas=reglas, MONEDAS="todas")


def senal(reglas, ayer=d(5), fecha="hoy", n=6):
    p = {m: serie([100] * n) for m in ("A", "B")}
    datos = lab.Datos(p, p, {m: {} for m in p})
    plan = [{"fecha": fecha, "regla": "x", "version": "v", "parte_final_pct": "20"}]
    return senales.objetivos(plan, {("x", "v"): modulo(reglas)}, {("x", "v"): d(1)}, datos, "hoy", ayer)


def simple(orden_ultimo, stop=.1):
    return lambda q: [Regla([Pierna(q.precios[m], 1, 1, {})],
                            lambda dia, *_: 1 if dia == d(2) else orden_ultimo if dia == d(5) else None,
                            stop, "apertura") for m in q.precios]


def test_senal_nueva_y_senal_antigua():
    assert senal(simple(1))[0]["A"] == Objetivo(.1, True, .1)
    assert senal(simple(None))[0]["A"] == Objetivo(.1, False, .1)
    assert senal(simple(0))[0] == {}


def test_senal_de_cartera():
    regla = lambda q: [ReglaCartera(q, lambda dia, _: {"A": .5} if dia == d(2) else {"B": -.5}
                                    if dia == d(5) else None, stop=.2)]
    metas = senal(regla)[0]
    assert metas["A"] == Objetivo(pytest.approx(.1), False, .2) and metas["B"] == Objetivo(-.1, True, .2)


@pytest.mark.parametrize("argumentos,motivo", [
    ({"reglas": simple(1, None)}, "stop"), ({"reglas": simple(1), "ayer": d(6)}, "aprobado"),
    ({"reglas": simple(1), "fecha": "ayer"}, "no es de hoy")])
def test_ante_la_duda_no_opera(argumentos, motivo):
    metas, avisos, congelar = senal(**argumentos)
    assert metas == {} and motivo in avisos[0] and congelar == (motivo != "stop")


def test_sin_datos_conserva_la_posicion(mesa):
    mesa.correr(SUBE)
    mesa.m.t += 86400
    motor = mo.Motor(CuentaPapel(mesa.c / "papel.json", mesa.m, CONFIG), mesa.m, CONFIG, [], {},
                     mesa.c / "KILL", mesa.c / "guard.csv")
    assert motor.correr({}, congelar=True).posiciones and "faltan datos" in motor.notas[0]


def test_el_motor_no_puede_llegar_a_un_exchange():
    """La única dirección permitida es la de consulta de precios."""
    for ruta in Path(mo.__file__).parent.glob("*.py"):
        texto = ruta.read_text(encoding="utf-8")
        assert "/exchange" not in texto and "http" not in texto
