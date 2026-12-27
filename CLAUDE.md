# Copahue

Este repositorio tiene dos cosas independientes:

- **Herramientas de finanzas y tablero del ebook** (`app.py`, `grok.py`, `tablero_ebook.py`, `agentes_ebook/`): ver `README.md`. La mesa de trading no las modifica.
- **Mesa de trading**: todo lo que sigue. Su código, datos y reportes van en `mesa/` (donde la guía dice `data/`, `reports/`, `risk/`, etc., usar `mesa/data/`, `mesa/reports/`, `mesa/risk/`), porque `data/` ya lo usa el tablero del ebook. Los agentes van en `.claude/agents/`.

# Mesa de trading

La persona dueña decide; no programa, así que hay que explicarle todo en lenguaje simple. Claude Code actúa como Chief Agent: coordina a los otros nueve agentes e informa.

## Respuestas de la persona dueña (2026-12-27)

| Pregunta | Respuesta |
|---|---|
| Mercados | BTC y ETH |
| Plazo | Una decisión al día, con el cierre diario UTC |
| Exchange | Binance Futures, solo testnet al principio (ver «Pendientes») |
| Cuenta en papel | US$1.000 |
| Pérdida máxima por operación | 0,5% de la cuenta (US$5) al tocar el stop |

Solo la persona dueña cambia estos valores.

## Cómo se construye

La guía tiene 10 páginas. Se construye una a la vez, y al terminar cada una hay que detenerse y esperar el OK.

| Página | Pregunta que responde | Estado |
|---|---|---|
| 01 Chief | ¿Qué necesita decisión hoy? | Escrita, espera OK |
| 02 Data | ¿Es real este precio? | Pendiente |
| 03 Scout | ¿Hay una idea aquí? | Pendiente |
| 04 Regime | ¿El mercado está en calma o agitado? | Pendiente |
| 05 Tester | ¿Funcionó antes? | Pendiente |
| 06 Judge | ¿O fue solo suerte? | Pendiente |
| 07 Allocator | ¿Cuánto dinero? | Pendiente |
| 08 Guard | ¿Es segura esta orden? | Pendiente |
| 09 Execution | ¿Cuánto costará? | Pendiente |
| 10 Auditor | ¿Sigue funcionando? | Pendiente |

Camino de una idea: 02 → 03 → 05 → 06 → 07 → 09 → 08 → exchange → 10, y las lecciones vuelven a 03. El 04 define el tamaño que usa el 07.

## Reglas

Siempre:

- Guardar cada resultado en un archivo que la persona dueña pueda leer.
- Usar dinero ficticio hasta que la persona dueña escriba «go live».
- Llevar registro de todas las ideas, también las malas.

Nunca:

- Dejar que un agente envíe una orden. Las órdenes las envía código simple, después de pasar por `mesa/risk/`.
- Poner claves de API en el código o en el chat.
- Informar un número que no se midió.

**Regla de oro:** ningún agente aprueba su propio trabajo. Otro agente, o código simple, revisa cada resultado antes de que pueda afectar el dinero.

## Informe de la mañana

Una página en `mesa/reports/brief.md`, a las 07:30: qué se probó, qué falló, la ganancia o pérdida, y una sola pregunta para la persona dueña.

## Pendientes

- **Acceso a Binance.** El 2026-12-27, `fapi.binance.com` respondió 451 (ubicación restringida) desde el entorno en la nube. No rodear ese bloqueo con proxies, VPN ni espejos. `testnet.binancefuture.com` no está permitido en la red del entorno, así que no se sabe si respondería. CoinGecko sí respondió. La persona dueña debe decidir la fuente de precios y el exchange antes de la página 02.
- **Mínimos por orden.** Con US$1.000 las posiciones son pequeñas. Medir el mínimo del exchange elegido antes de la página 07, y si una orden no lo alcanza, no operar: nunca subir el riesgo para llegar.
