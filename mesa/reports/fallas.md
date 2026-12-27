# Simulación de fallas

Cada falla se provoca a propósito, con precios inventados.

**La mesa resistió 7 de 7.**

| Falla | ¿Resistió? | Qué pasó |
|---|---|---|
| Caída repentina del precio | Sí | El stop sacó a la mesa a 70, no a 90. Perdió US$9.05 en vez de los US$3 previstos. |
| Precio viejo | Sí | El Guard rechazó la orden. |
| Orden duplicada | Sí | Se corrió tres veces el mismo día y hubo una sola orden. |
| Stop perdido | Sí | Cerró la posición sin protección. |
| El exchange no responde | Sí | Preguntó por el ID, encontró la orden y no la repitió. |
| Error de zona horaria | Sí | Con el reloj en tres zonas usó el mismo día y no repitió la orden. Rechazó un precio corrido 3 horas. |
| Ejecución parcial | Sí | Se compró un tercio, con stop puesto. No persiguió el resto. |
