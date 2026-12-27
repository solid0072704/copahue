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
| Exchange | Hyperliquid, solo testnet al principio (reemplazó a Binance, que bloquea el entorno en la nube) |
| Cuenta en papel | US$1.000 |
| Pérdida máxima por operación | 0,5% de la cuenta (US$5) al tocar el stop |

Solo la persona dueña cambia estos valores.

## Cómo se construye

La guía tiene 10 páginas. Se construye una a la vez, y al terminar cada una hay que detenerse y esperar el OK.

| Página | Pregunta que responde | Estado |
|---|---|---|
| 01 Chief | ¿Qué necesita decisión hoy? | Aprobada |
| 02 Data | ¿Es real este precio? | Escrita, espera OK |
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

## Datos (página 02)

- Actualizar con `python -m mesa.data`; el resumen queda en `mesa/reports/data.md`. Pruebas: `python -m pytest tests/test_mesa_datos.py`.
- Los demás agentes leen solo `mesa/data/clean/`. Ahí faltan los días bloqueados: tratarlos como huecos, nunca rellenarlos, y no calcular un «retorno diario» a través de un hueco.
- Los días bloqueados se concentran en los días más violentos. El Tester debe medir cuánto cambia cada resultado por esa ausencia.
- Las filas con `con_operaciones` = 0 son anteriores al mercado propio de Hyperliquid: el precio es de referencia y el volumen no sirve.
- Los precios descargados no se suben a git: el repositorio es público y las licencias de las fuentes limitan redistribuirlos.

## Pendientes

- **Guardar los datos entre corridas.** La guía pide que cada corrida nocturna suba sus archivos a `main`, pero los precios no pueden ir a un repositorio público. Resolver antes de la página 10.
- **Mínimos por orden.** Con US$1.000 las posiciones son pequeñas. Medir el mínimo de Hyperliquid antes de la página 07, y si una orden no lo alcanza, no operar: nunca subir el riesgo para llegar.
- **Red.** No rodear bloqueos de red o de ubicación con proxies, VPN ni espejos.
