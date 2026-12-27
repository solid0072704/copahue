"""Pruebas del Data Agent de la mesa (sin internet). Cada una intenta romper una revisión."""
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from mesa.data import recolectar, verificar

CONFIG = json.loads((Path(verificar.__file__).parent / "config.json").read_text())
CIERRES = [99, 100, 100, 101, 102]


def dia(i):
    return (date(2025, 1, 1) + timedelta(days=i)).isoformat()


def fila(i, cierre, **cambios):
    return {"fecha": dia(i), "apertura": cierre, "maximo": cierre, "minimo": cierre,
            "cierre": cierre, "volumen": 1, "operaciones": 5,
            "cierre_utc": dia(i + 1) + "T00:00:00Z", "fuente": "hyperliquid",
            "descargado_utc": "2025-03-01T00:00:00Z", **cambios}


def segunda(cierres, fuente="coingecko"):
    return {fuente: [{"fecha": dia(i), "cierre": c, "fuente": fuente} for i, c in enumerate(cierres)]}


def correr(filas, segundas, **opciones):
    hasta = opciones.pop("hasta", max(f["fecha"] for f in filas))
    return verificar.verificar_precios(filas, segundas, CONFIG, hasta, **opciones)


def base():
    return [fila(i, c) for i, c in enumerate(CIERRES)]


@pytest.mark.parametrize("precio,esperado", [(103, 2.0), (150, 33.7)])
def test_puntaje_de_la_guia(precio, esperado):
    assert round(verificar.puntaje_atipico(precio, CIERRES), 1) == esperado


def test_precio_normal_pasa():
    limpias, bloqueadas = correr(base() + [fila(5, 103)], segunda(CIERRES + [103]))
    assert len(limpias) == 6 and not bloqueadas


@pytest.mark.parametrize("referencias", [CIERRES + [102], CIERRES])
def test_precio_falso_de_150_se_bloquea(referencias):
    limpias, bloqueadas = correr(base() + [fila(5, 150)], segunda(referencias))
    assert len(limpias) == 5
    assert bloqueadas[0]["revision"] == 4 and bloqueadas[0]["cierre"] == 150


def test_caida_real_confirmada_pasa():
    limpias, _ = correr(base() + [fila(5, 60)], segunda(CIERRES + [60.1]))
    assert limpias[-1]["cierre"] == 60 and limpias[-1]["atipico_confirmado"] == 1


@pytest.mark.parametrize("otro,pasa", [(100.49, True), (99.4, False)])
def test_limite_entre_fuentes(otro, pasa):
    limpias, bloqueadas = correr([fila(0, 100)], segunda([otro]))
    assert bool(limpias) is pasa
    assert pasa or bloqueadas[0]["revision"] == 3


def test_no_elige_la_fuente_que_conviene():
    limpias, _ = correr([fila(0, 100)], {**segunda([90]), **segunda([100], "coinmetrics")})
    assert not limpias


def test_usa_coinmetrics_si_falta_coingecko():
    limpias, _ = correr([fila(0, 100)], segunda([100], "coinmetrics"))
    assert limpias[0]["segunda_fuente"] == "coinmetrics"


def test_hueco_se_informa_y_no_se_rellena():
    limpias, bloqueadas = correr([fila(0, 100), fila(2, 100)], segunda([100] * 4), hasta=dia(3))
    assert [f["fecha"] for f in limpias] == [dia(0), dia(2)]
    assert [f["fecha"] for f in bloqueadas] == [dia(1), dia(3)]


def test_duplicado_bloquea_ambas():
    limpias, bloqueadas = correr([fila(0, 100), fila(0, 100)], segunda([100]))
    assert not limpias and [f["revision"] for f in bloqueadas] == [2, 2]


@pytest.mark.parametrize("cambios", [
    {"fuente": ""}, {"cierre_utc": ""}, {"descargado_utc": "2025-03-01T00:00:00"},
    {"descargado_utc": "2025-01-01T12:00:00Z"}, {"cierre_utc": "2025-01-05T00:00:00Z"},
    {"minimo": 101}, {"maximo": 99}, {"cierre": "nan"}, {"minimo": 0}])
def test_fila_sin_origen_o_incoherente(cambios):
    limpias, bloqueadas = correr([{**fila(0, 100), **cambios}], segunda([100]))
    assert not limpias and bloqueadas[0]["revision"] == 1


def test_activo_retirado_conserva_historia():
    limpias, bloqueadas = correr(base(), segunda(CIERRES), hasta=dia(40), baja=dia(4))
    assert len(limpias) == 5 and not bloqueadas


def pagos(dia_, horas, tasa="0.001"):
    inicio = datetime.fromisoformat(dia_ + "T00:00:00+00:00")
    return [{"pago_utc": recolectar.sello(inicio + timedelta(hours=h)), "tasa": tasa,
             "fuente": "hyperliquid"} for h in horas]


def test_funding_suma_por_dia_y_bloquea_incompletos():
    filas = pagos(dia(0), [8, 16, 24]) + pagos(dia(1), range(1, 25)) + pagos(dia(2), range(1, 24))
    limpias, bloqueadas = verificar.verificar_funding(filas, dia(2))
    assert [(f["pagos"], float(f["funding_dia"])) for f in limpias] == [(3, .003), (24, .024)]
    assert "23 de 24" in bloqueadas[0]["motivo"]


def test_funding_duplicado_o_absurdo():
    filas = pagos(dia(0), list(range(1, 25)) + [5]) + pagos(dia(1), range(1, 24)) + pagos(dia(1), [24], "0.5")
    limpias, bloqueadas = verificar.verificar_funding(filas, dia(1))
    assert not limpias and {f["revision"] for f in bloqueadas} == {2, 4}


def test_dato_guardado_no_se_reescribe():
    filas, revisiones = recolectar.agregar_nuevas(
        [fila(0, 100)], [fila(0, 105), fila(1, 101)], "fecha", "cierre")
    assert [f["cierre"] for f in filas] == [100, 101] and len(revisiones) == 1


def test_no_guarda_el_dia_en_curso(monkeypatch):
    ahora = datetime(2025, 1, 2, 12, tzinfo=timezone.utc)
    inicio = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    velas = [{"t": inicio + i * recolectar.DIA_MS, "T": inicio + (i + 1) * recolectar.DIA_MS - 1,
              "o": "1", "h": "1", "l": "1", "c": "1", "v": "1", "n": 1} for i in range(2)]
    monkeypatch.setattr(recolectar, "pedir", lambda *a, **k: json.dumps(velas))
    assert [f["fecha"] for f in recolectar.velas("BTC", 0, ahora)] == ["2025-01-01"]


def test_coingecko_corresponde_al_dia_anterior(monkeypatch):
    ms = int(datetime(2025, 1, 2, tzinfo=timezone.utc).timestamp() * 1000)
    monkeypatch.setattr(recolectar, "pedir",
                        lambda *a, **k: json.dumps({"prices": [[ms, 100], [ms + 5, 101]]}))
    filas = recolectar.cierres_coingecko("bitcoin", datetime.now(timezone.utc))
    assert [(f["fecha"], f["cierre"]) for f in filas] == [("2025-01-01", 100)]
