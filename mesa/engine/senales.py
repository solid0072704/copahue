"""Traduce allocation.csv a lo que la mesa debería tener hoy en cada moneda."""
from collections import namedtuple

from ..lab import __main__ as lab
from ..lab.cartera import ReglaCartera

class SinDato(ValueError):
    """No se sabe qué quiere la regla hoy: se deja todo como está."""


# peso: parte de la cuenta, negativa si es en corto. nueva: la señal se dio en el último cierre.
Objetivo = namedtuple("Objetivo", "peso nueva distancia_stop")


def posicion_final(regla, desde, ayer, datos):
    """Repite la regla hasta ayer: ({moneda: peso para hoy}, monedas con señal nueva)."""
    visto = {}

    def espiar(dia, *resto):
        orden = regla.decidir(dia, *resto)
        visto.update(dia=dia, actual=resto[0], orden=orden)
        return orden

    lab.simular(regla._replace(decidir=espiar), desde, ayer, 0.0)
    if visto.get("dia") != ayer:
        raise SinDato("el último cierre no está aprobado")
    actual, orden = visto["actual"], visto["orden"]
    if isinstance(regla, ReglaCartera):
        if orden and any(ayer not in datos.precios[m] for m in orden):
            raise SinDato("el último cierre no está aprobado")
        return {**actual, **(orden or {})}, set(orden or {})
    nombres = [next((m for m, serie in datos.precios.items() if serie is p.precios), None)
               for p in regla.piernas]
    if None in nombres:
        raise ValueError("usa monedas al contado, que la mesa no opera")
    lado = actual if orden is None else orden
    return ({m: lado * p.peso * p.signo for m, p in zip(nombres, regla.piernas)},
            set(nombres) if orden is not None else set())


def objetivos(plan, modulos, desde, datos, hoy, ayer):
    """({moneda: Objetivo}, avisos, congelar). Una regla con problemas queda en cero.

    `congelar`: faltó un dato, así que no hay que tocar las posiciones abiertas."""
    pesos, nuevas, stops, avisos, congelar = {}, set(), {}, [], False
    for fila in plan:
        clave, parte = (fila["regla"], fila["version"]), float(fila["parte_final_pct"]) / 100
        if fila["regla"] == "EFECTIVO" or parte <= 0:
            continue
        try:
            if fila["fecha"] != hoy:
                raise SinDato("el reparto no es de hoy")
            if not modulos.get(clave):
                raise ValueError("no es la versión aprobada por el Judge")
            universo = lab.universo(modulos[clave], datos)
            reglas = modulos[clave].reglas(universo)
            if any(not r.stop for r in reglas):
                raise ValueError("no define un stop por moneda, y el Guard lo exige")
            finales = [(r.stop, *posicion_final(r, desde[clave], ayer, universo)) for r in reglas]
        except ValueError as error:
            avisos.append(f"{fila['regla']}: {error}. No se opera.")
            congelar = congelar or isinstance(error, SinDato)
            continue
        for stop, final, con_senal in finales:
            for m, peso in final.items():
                if peso:
                    pesos[m] = pesos.get(m, 0.0) + parte * peso / len(reglas)
                    stops[m] = min(stop, stops.get(m, 1.0))
                    nuevas |= {m} & con_senal
    return {m: Objetivo(p, m in nuevas, stops[m]) for m, p in pesos.items() if p}, avisos, congelar
