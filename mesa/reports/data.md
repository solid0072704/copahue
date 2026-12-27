# Data Agent: resumen diario

Generado: 2026-12-27T00:30:38Z. Último día cerrado: 2026-12-26.

**Listo: el último día cerrado quedó aprobado en todas las monedas.**

Prueba del precio falso de 150: **bloqueado**.

## Filas revisadas

| Moneda | Dato | Revisadas | Aprobadas | Bloqueadas | Período aprobado |
|---|---|---:|---:|---:|---|
| BTC | Precio | 2321 | 2225 | 96 | 2020-08-19 a 2026-12-26 |
| BTC | Funding | 1326 | 1322 | 4 | 2023-05-12 a 2026-12-26 |
| ETH | Precio | 2321 | 2167 | 154 | 2020-08-19 a 2026-12-26 |
| ETH | Funding | 1326 | 1322 | 4 | 2023-05-12 a 2026-12-26 |

En funding, cada fila aprobada es un día completo.

## Motivos de bloqueo

| Moneda | Dato | Revisión | Motivo | Filas |
|---|---|---:|---|---:|
| BTC | Precio | 3 | las fuentes difieren más de 0,5% | 59 |
| BTC | Precio | 4 | precio atípico sin confirmar | 37 |
| BTC | Funding | 2 | día incompleto | 4 |
| ETH | Precio | 3 | las fuentes difieren más de 0,5% | 100 |
| ETH | Precio | 4 | precio atípico sin confirmar | 54 |
| ETH | Funding | 2 | día incompleto | 4 |

## Avisos

- BTC: 495 cierres atípicos aprobados porque la segunda fuente los confirmó.
- BTC: antes del 2023-02-26 Hyperliquid no tenía operaciones propias; esos precios son de referencia y su volumen es 0 (`con_operaciones` = 0).
- ETH: 494 cierres atípicos aprobados porque la segunda fuente los confirmó.
- ETH: antes del 2023-02-26 Hyperliquid no tenía operaciones propias; esos precios son de referencia y su volumen es 0 (`con_operaciones` = 0).
- La segunda fuente confirma solo el cierre, no el máximo, el mínimo ni el volumen.
- El funding no tiene segunda fuente (`segunda_fuente` = ninguna).
