"""Lleva la cuenta hacia los objetivos del día. Código simple, sin IA.

- Primero cierra o reduce; después abre. Nunca agranda ni invierte una posición abierta.
- Abre solo con una señal nueva: si un stop ya sacó a la mesa, no vuelve a entrar sola.
- Una orden de cada tipo por moneda y día, con un ID que depende solo de eso. Si el
  programa se corta y vuelve a partir, encuentra la orden por su ID y no la repite.
- Toda orden pasa por mesa/risk/. Sin su permiso, no sale.
"""
import csv
import hashlib
import math
from datetime import datetime, timezone

from ..risk import guard

FILLS = ["fecha_utc", "id", "moneda", "lado", "motivo", "precio_planeado", "precio_pagado", "cantidad",
         "comision_usd", "diferencia_pct", "costo_estimado_pct"]


def fecha(momento):
    return datetime.fromtimestamp(momento, timezone.utc).date().isoformat()


def id_orden(dia, moneda, tipo):
    return "0x" + hashlib.sha256(f"mesa|{dia}|{moneda}|{tipo}".encode()).hexdigest()[:32]


def redondear(precio, decimales, arriba):
    """Regla de Hyperliquid: 5 cifras y hasta 6 - decimales de cantidad; un entero siempre vale."""
    d = min(4 - math.floor(math.log10(precio)), 6 - decimales)
    escala = 10 ** max(d, 0)
    return (math.ceil if arriba else math.floor)(round(precio * escala, 6)) / escala


def hacia_abajo(cantidad, decimales):
    return math.floor(round(cantidad * 10 ** decimales, 6)) / 10 ** decimales


def costo_estimado(vol_diaria, dolares, volumen):
    """Regla de la guía: movimiento diario x raíz(tamaño / volumen diario)."""
    return vol_diaria * math.sqrt(dolares / volumen) if volumen > 0 else math.inf


class Motor:
    def __init__(self, exchange, mercado, config, historia, vols, kill, bitacora):
        """`historia`: [{fecha, valor, maximo}] de corridas anteriores."""
        self.ex, self.mercado, self.config, self.historia = exchange, mercado, config, historia
        self.vols, self.kill, self.bitacora, self.notas = vols, kill, bitacora, []

    def cuenta(self):
        """Lee todo de nuevo, en el formato que pide el Guard."""
        abiertas = self.ex.posiciones()
        libros = {m: self.mercado.libro(m) for m in abiertas}
        medios = {m: self.medio(b) for m, b in libros.items()}
        momento = min([b["momento"] for b in libros.values()] + [self.mercado.ahora()])
        valor, hoy = self.ex.valor(medios), fecha(self.mercado.ahora())
        previas = [h for h in self.historia if h["fecha"] < hoy]
        # La pérdida del día se mide desde la última lectura del día anterior.
        inicio = previas[-1]["valor"] if previas else self.config["cuenta_inicial"]
        maximo = max([valor, self.config["cuenta_inicial"]] + [h["maximo"] for h in self.historia[-1:]])
        return guard.Cuenta(valor, maximo, inicio, hoy, momento, tuple(
            guard.Posicion(m, p["lado"], p["cantidad"], medios[m], p["stop"])
            for m, p in sorted(abiertas.items())))

    @staticmethod
    def medio(libro):
        return (libro["compras"][0][0] + libro["ventas"][0][0]) / 2

    def pedir(self, moneda, lado, cantidad, tipo, distancia_stop=None):
        """Prepara una orden, pide permiso y la envía."""
        ficha, id_ = self.mercado.fichas[moneda], id_orden(fecha(self.mercado.ahora()), moneda, tipo)
        if id_ in self.ex.ordenes():
            return self.notas.append(f"{moneda}: la orden de {tipo} de hoy ya se había enviado. No se repite.")
        cuenta, libro = self.cuenta(), self.mercado.libro(moneda)
        medio = self.medio(libro)
        limite = redondear(medio * (1 + lado * self.config["deslizamiento_maximo"]),
                           ficha["decimales"], arriba=lado < 0)
        stop = None
        if distancia_stop:
            # Hacia el lado que arriesga menos.
            stop = redondear(medio * (1 - lado * distancia_stop), ficha["decimales"], arriba=lado > 0)
            limites = guard.cargar_limites()
            cantidad = min(cantidad, guard.tamano(cuenta, limite, stop, limites, ficha["decimales"]))
        cantidad = hacia_abajo(min(cantidad, self.config["maximo_del_volumen"] * ficha["volumen"] / medio),
                               ficha["decimales"])
        if cantidad * medio < self.config["minimo_por_orden"] and (tipo != "cerrar" or not cantidad):
            return self.notas.append(f"{moneda}: la orden de {tipo} sería de US${cantidad * medio:.2f}, "
                                     "bajo el mínimo. No se opera.")
        orden = guard.Orden(id_, moneda, lado, cantidad, limite, stop)
        decision = guard.autorizar(orden, cuenta, guard.Precio(moneda, medio, libro["momento"]),
                                   self.mercado.ahora(), self.kill, self.bitacora)
        if not decision.aprobada:
            return self.notas.append(f"{moneda}: el Guard rechazó la orden de {tipo} ({'; '.join(decision.motivos)}).")
        try:
            self.ex.enviar(orden, libro)
        except (OSError, TimeoutError) as error:
            # Sin respuesta no se sabe si llegó: se pregunta por el ID y nunca se reenvía.
            if id_ not in self.ex.ordenes():
                return self.notas.append(f"{moneda}: sin respuesta al {tipo} ({error}). No se reenvía hoy.")
        hecho = self.ex.ordenes()[id_]["cantidad"]
        self.notas.append(f"{moneda}: {tipo}, {hecho:g} de {cantidad:g} ejecutado.")

    def correr(self, objetivos, congelar=False):
        """Una pasada completa. Con `congelar`, solo cierra lo que quedó sin stop."""
        self.ex.poner_al_dia()
        inicial = self.cuenta()
        if guard.factor(guard.caida(inicial), guard.cargar_limites()) == 0 and not self.kill.exists():
            self.kill.write_text(f"Caída de {guard.caida(inicial):.2%} desde el máximo. "
                                 "Solo la persona dueña borra este archivo.\n", encoding="utf-8")
        if self.kill.exists():
            self.notas.append("Existe mesa/KILL: no se envió ninguna orden. Los stops siguen puestos.")
            return inicial
        for moneda, p in sorted(self.ex.posiciones().items()):
            o = objetivos.get(moneda)
            mantener = 0.0
            if o and o.peso * p["lado"] > 0:
                mantener = abs(o.peso) * inicial.valor / self.medio(self.mercado.libro(moneda))
            sobra = p["cantidad"] - mantener
            if not guard.positivo(p["stop"]):
                self.notas.append(f"{moneda}: la posición perdió su stop. Se cierra completa.")
                self.pedir(moneda, -p["lado"], p["cantidad"], "cerrar")
            elif congelar:
                self.notas.append(f"{moneda}: faltan datos de hoy. La posición sigue igual, con su stop.")
            elif mantener == 0:
                self.pedir(moneda, -p["lado"], p["cantidad"], "cerrar")
            elif sobra * p["entrada"] >= self.config["minimo_por_orden"]:
                self.pedir(moneda, -p["lado"], sobra, "reducir")
        for moneda, o in sorted([] if congelar else objetivos.items()):
            if moneda in self.ex.posiciones():
                continue
            if not o.nueva:
                self.notas.append(f"{moneda}: la señal no es de ayer. Se espera la próxima.")
            elif not self.mercado.fichas.get(moneda, {}).get("activa"):
                self.notas.append(f"{moneda}: no se opera hoy en el exchange.")
            else:
                medio = self.medio(self.mercado.libro(moneda))
                self.pedir(moneda, 1 if o.peso > 0 else -1, abs(o.peso) * inicial.valor / medio,
                           "abrir", o.distancia_stop)
        return self.cuenta()

    def anotar_ejecuciones(self, ruta):
        """Copia a fills.csv lo que falte, según el registro del exchange. Repetirla no duplica."""
        nuevo = not ruta.exists()
        ya = set()
        if not nuevo:
            with open(ruta, newline="", encoding="utf-8") as archivo:
                ya = {f["id"] for f in csv.DictReader(archivo)}
        with open(ruta, "a", newline="", encoding="utf-8") as archivo:
            salida = csv.writer(archivo, lineterminator="\n")
            if nuevo:
                salida.writerow(FILLS)
            for id_, o in sorted(self.ex.ordenes().items(), key=lambda x: (x[1]["momento"], x[0])):
                if id_ in ya or not o["cantidad"]:
                    continue
                volumen = self.mercado.fichas.get(o["moneda"], {}).get("volumen", 0)
                estimado = costo_estimado(self.vols.get(o["moneda"], 0), o["cantidad"] * o["precio"], volumen)
                salida.writerow([
                    datetime.fromtimestamp(o["momento"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), id_,
                    o["moneda"], "compra" if o["lado"] > 0 else "venta", o["motivo"], o["planeado"],
                    f"{o['precio']:.8g}", o["cantidad"], f"{o['comision']:.6f}",
                    f"{o['lado'] * (o['precio'] / o['planeado'] - 1) * 100:.4f}", f"{estimado * 100:.4f}"])
