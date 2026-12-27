"""Cuenta en papel: dinero ficticio, precios reales. Ningún pedido sale hacia un exchange.

Se comporta como un exchange: recuerda cada orden por su ID y nunca repite una, ejecuta
contra las órdenes en espera reales, cobra comisión y funding, y deja el stop puesto.
El estado se guarda completo o no se guarda, para sobrevivir a un corte.
"""
import json
import os

VELA = 300


class CuentaPapel:
    def __init__(self, ruta, mercado, config):
        self.ruta, self.mercado, self.config = ruta, mercado, config
        self.estado = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {
            "efectivo": config["cuenta_inicial"], "funding_pagado": 0.0, "posiciones": {}, "ordenes": {}}

    def _guardar(self):
        temporal = self.ruta.with_suffix(".tmp")
        temporal.write_text(json.dumps(self.estado, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(temporal, self.ruta)

    def _ejecutar(self, id_, moneda, lado, cantidad, precio, planeado, momento, motivo):
        """Cambia la posición y anota la ejecución. Las ganancias pasan al efectivo al cerrar."""
        comision = cantidad * precio * self.config["comision"]
        p = self.estado["posiciones"].get(moneda)
        self.estado["efectivo"] -= comision
        if p and p["lado"] == -lado:
            self.estado["efectivo"] += p["lado"] * (precio - p["entrada"]) * cantidad
            p["cantidad"] = round(p["cantidad"] - cantidad, 8)
            if p["cantidad"] <= 0:
                del self.estado["posiciones"][moneda]
        self.estado["ordenes"][id_] = {
            "momento": momento, "moneda": moneda, "lado": lado, "planeado": planeado, "precio": precio,
            "cantidad": cantidad, "comision": comision, "motivo": motivo}

    def poner_al_dia(self):
        """Aplica el funding y los stops ocurridos desde la última corrida."""
        ahora = self.mercado.ahora()
        cerrado = ahora // VELA * VELA  # solo velas terminadas
        for moneda, p in list(self.estado["posiciones"].items()):
            salida = None
            for v in self.mercado.velas(moneda, p["revisado"], cerrado):
                if p["stop"] is None:
                    break
                toco = v["minimo"] <= p["stop"] if p["lado"] > 0 else v["maximo"] >= p["stop"]
                if toco:  # si abrió más allá del stop, se paga la apertura
                    salida = (v["momento"], (min if p["lado"] > 0 else max)(p["stop"], v["apertura"]))
                    break
            hasta = salida[0] if salida else ahora
            for momento, tasa in self.mercado.funding(moneda, p["funding_hasta"], hasta):
                pago = p["lado"] * p["cantidad"] * p["entrada"] * tasa
                self.estado["efectivo"] -= pago
                self.estado["funding_pagado"] += pago
                p["funding_hasta"] = momento
            p["revisado"] = max(p["revisado"], cerrado)
            if salida:
                # Un stop se ejecuta al precio que haya: se castiga con el deslizamiento máximo.
                precio = salida[1] * (1 - p["lado"] * self.config["deslizamiento_maximo"])
                self._ejecutar(p["id"] + "-stop", moneda, -p["lado"], p["cantidad"], precio, p["stop"],
                               salida[0], "stop")
        self._guardar()

    def posiciones(self):
        return {m: dict(p) for m, p in self.estado["posiciones"].items()}

    def valor(self, precios):
        return self.estado["efectivo"] + sum(
            p["lado"] * (precios[m] - p["entrada"]) * p["cantidad"]
            for m, p in self.estado["posiciones"].items())

    def ordenes(self):
        return self.estado["ordenes"]

    def enviar(self, orden, libro):
        """Orden límite inmediata: toma lo disponible hasta su precio y cancela el resto."""
        if orden.id in self.estado["ordenes"]:
            raise ValueError("ID de orden repetido")
        resto, pagado = orden.cantidad, 0.0
        for precio, disponible in libro["ventas" if orden.lado > 0 else "compras"]:
            if resto <= 0 or orden.lado * (precio - orden.entrada) > 0:
                break
            parte = min(resto, disponible)
            resto, pagado = round(resto - parte, 8), pagado + parte * precio
        cantidad, momento = round(orden.cantidad - resto, 8), self.mercado.ahora()
        actual = self.estado["posiciones"].get(orden.moneda)
        if actual and (actual["lado"] == orden.lado or cantidad > actual["cantidad"]):
            raise ValueError("la mesa no agranda ni invierte una posición abierta")
        if not actual and orden.stop is None:
            raise ValueError("no se abre una posición sin stop")
        precio = pagado / cantidad if cantidad else orden.entrada
        # Lo planeado es el precio medio al decidir: así la diferencia muestra el costo real.
        medio = (libro["compras"][0][0] + libro["ventas"][0][0]) / 2
        self._ejecutar(orden.id, orden.moneda, orden.lado, cantidad, precio, medio, momento,
                       "cierre" if actual else "apertura")
        if cantidad and not actual:
            self.estado["posiciones"][orden.moneda] = {
                "id": orden.id, "lado": orden.lado, "cantidad": cantidad, "entrada": precio,
                "stop": orden.stop, "revisado": (momento // VELA + 1) * VELA, "funding_hasta": momento}
        self._guardar()
