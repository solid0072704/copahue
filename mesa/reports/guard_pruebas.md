# Pruebas del Guard

Cada caso rompe una sola cosa, sobre una cuenta inventada de US$1.000.

**17 de 17 casos respondieron como debían.**

| Caso | Respuesta | Motivo | ¿Era lo esperado? |
|---|---|---|---|
| Orden correcta: pierde US$5 al stop | Pasa | - | Sí |
| Existe el archivo KILL | Bloqueada | 1 KILL: existe el archivo de parada | Sí |
| Perdería US$5,05 al stop | Bloqueada | 2 riesgo: perdería 5.05 al stop y el máximo es 5.00 | Sí |
| Repetir una compra ya hecha | Bloqueada | 2 riesgo: perdería 10.00 al stop y el máximo es 5.00 | Sí |
| Sin stop | Bloqueada | 3 stop: la orden no trae un stop válido | Sí |
| Stop al lado equivocado | Bloqueada | 3 stop: la orden no trae un stop válido | Sí |
| La cuenta perdió 2% hoy | Bloqueada | 4 pérdida del día: 2.00% | Sí |
| La cuenta cayó 15% desde su máximo | Bloqueada | 5 caída desde el máximo: 15.00% | Sí |
| Séptima posición: riesgo total de 3,5% | Bloqueada | 6 riesgo total: 35.00 y el máximo es 30.00 | Sí |
| Precio de hace 60 segundos | Bloqueada | 7 precio viejo: el precio tiene 60 segundos | Sí |
| Posición mayor que la cuenta, con stop muy cercano | Bloqueada | 8 deuda: posiciones por 1100.00 y el máximo es 1000.00 | Sí |
| Caída de 5%: arriesga la mitad | Pasa | - | Sí |
| Caída de 5%: arriesga más de la mitad | Bloqueada | 2 riesgo: perdería 2.40 al stop y el máximo es 2.38 | Sí |
| Caída de 10%: arriesga un cuarto | Pasa | - | Sí |
| Caída de 10%: arriesga más de un cuarto | Bloqueada | 2 riesgo: perdería 1.15 al stop y el máximo es 1.12 | Sí |
| Cerrar una posición aunque el día vaya en −3% | Pasa | - | Sí |
| Dato inválido: cantidad que no es un número | Bloqueada | datos: falta un dato o no es válido | Sí |
