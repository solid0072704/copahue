# Copahue

Este repositorio tiene dos cosas independientes:

- **Herramientas de finanzas y tablero del ebook** (`app.py`, `grok.py`, `tablero_ebook.py`, `agentes_ebook/`): ver `README.md`. La mesa de trading no las modifica.
- **Mesa de trading**: todo lo que sigue. Su código, datos y reportes van en `mesa/` (donde la guía dice `data/`, `reports/`, `risk/`, etc., usar `mesa/data/`, `mesa/reports/`, `mesa/risk/`), porque `data/` ya lo usa el tablero del ebook. Los agentes van en `.claude/agents/`.

# Mesa de trading

La persona dueña decide; no programa, así que hay que explicarle todo en lenguaje simple. Claude Code actúa como Chief Agent: coordina a los otros nueve agentes e informa.

## Respuestas de la persona dueña (2026-12-27)

| Pregunta | Respuesta |
|---|---|
| Mercados | 16 monedas de Hyperliquid, lista en `mesa/data/config.json` (al inicio solo BTC y ETH) |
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
| 02 Data | ¿Es real este precio? | Aprobada |
| 03 Scout | ¿Hay una idea aquí? | Aprobada |
| 04 Regime | ¿El mercado está en calma o agitado? | Aprobada |
| 05 Tester | ¿Funcionó antes? | Aprobada |
| 06 Judge | ¿O fue solo suerte? | Aprobada |
| 07 Allocator | ¿Cuánto dinero? | Aprobada |
| 08 Guard | ¿Es segura esta orden? | Aprobada |
| 09 Execution | ¿Cuánto costará? | Aprobada con cuenta en papel local, sin testnet |
| 10 Auditor | ¿Sigue funcionando? | Aprobada |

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

Una página en `mesa/reports/brief.md`, lista antes de las 07:30 porque la genera la corrida nocturna: qué se probó, qué falló, la ganancia o pérdida, y una sola pregunta para la persona dueña.

## Datos (página 02)

- Actualizar con `python -m mesa.data`; el resumen queda en `mesa/reports/data.md`. Pruebas: `python -m pytest tests/test_mesa_datos.py`.
- Los demás agentes leen solo `mesa/data/clean/`. Ahí faltan los días bloqueados: tratarlos como huecos, nunca rellenarlos, y no calcular un «retorno diario» a través de un hueco.
- Los días bloqueados se concentran en los días más violentos. El Tester debe medir cuánto cambia cada resultado por esa ausencia.
- Las filas con `con_operaciones` = 0 son anteriores al mercado propio de Hyperliquid: el precio es de referencia y el volumen no sirve.
- Los precios descargados no se suben a git: el repositorio es público y las licencias de las fuentes limitan redistribuirlos.

## Monedas

- Son todas las que Hyperliquid listaba al 2023-08-31 y que tienen una segunda fuente con historia larga. Incluye MKR, retirada. No agregar ni quitar una por cómo rindió.
- Las reglas con `MONEDAS = "todas"` usan las 16; las cuatro primeras siguen con BTC y ETH.
- La primera descarga completa demora unos 40 minutos por el límite de pedidos de Hyperliquid; las siguientes solo traen lo nuevo.

## Ideas (página 03)

- `python -m mesa.scout` mide las reglas y escribe `mesa/reports/scout.csv`. Después, el agente `scout` escribe `ideas.md` (máximo 5) y registra los descartes en `ideas_descartadas.md`.
- El Scout mide solo el período de práctica de 24 meses de cada regla, indicado en `ideas.md`. Las revisiones del Tester empiezan después.
- Escribir y subir la definición de una regla antes de medirla.
- El Judge cuenta como probadas todas las reglas de `ideas.md` y de `ideas_descartadas.md`.

## Tamaño (página 04)

- `python -m mesa.regime` escribe `mesa/reports/regime.csv` (una fila por moneda y día) y `regime.html`. Los límites están en `mesa/regime/config.json`.
- Etiquetas aprobadas por la persona dueña: calma hasta 40% de volatilidad, agitado desde 70% (la guía decía 10% y 20%). El objetivo de volatilidad sigue en 10%.
- Usar la fila de un día solo desde su `vale_desde`.
- Con `precio_aprobado` = 0 se repite el tamaño anterior; no significa que el día haya sido tranquilo.

## Pruebas (página 05)

- `python -m mesa.lab` prueba cada archivo de `mesa/lab/strategies/` y agrega filas a `mesa/reports/trials.csv`, que nunca se borra ni se edita. Demora segundos; sus pruebas están en `tests/test_mesa_lab.py`.
- `tipo` = `revision` es el resultado que evalúa el Judge. `tramo` lo divide en partes de 6 meses, `segunda revision` parte el 2026-11-01, y `sensibilidad` y `referencia` son solo contexto.
- `version` identifica el archivo de la regla: si cambia, es una regla nueva. Ignorar las filas cuyo `motor` empieza con «error»: son de un simulador con fallas ya corregidas.
- El Sharpe descuenta lo que habría rendido el efectivo mientras hay una posición abierta: 4% anual, un supuesto en `mesa/lab/config.json`.
- Las reglas se prueban con tamaño completo, sin el ajuste del Regime.

## Veredictos (página 06)

- `python -m mesa.judge` rehace todo desde `mesa/data/crudo/` y muestra los veredictos. El agente `judge` no escribe: el Chief guarda con `--guardar`, que genera `mesa/reports/veredictos.csv` y `winners.csv`.
- Solo se opera lo que está en `winners.csv`. Si está vacío, todo queda en efectivo.
- Reglas contadas al 2026-12-27: 12 (9 en `trials.csv` y 3 en `ideas_descartadas.md`). Ninguna aceptada. Cada regla nueva o cambiada suma una, también las versiones corregidas.
- La marca de t, las 100 operaciones y los demás criterios no se bajan.

## Reparto (página 07)

- `python -m mesa.alloc` lee `winners.csv` y `regime.csv`, y escribe `mesa/reports/allocation.csv` (el plan para el motor de órdenes) y `allocation.md` (la explicación). Límites en `mesa/alloc/config.json`; pruebas en `tests/test_mesa_alloc.py`.
- Las bajas se aplican solas. Entrar o subir necesita el OK de la persona dueña; después, el Chief corre `--aprobar`. El OK vale para esa versión de la regla.
- La parte de una regla se multiplica por el promedio de los tamaños del Regime de sus monedas. Sin un tamaño vigente para hoy, recibe 0%.
- Las correlaciones se recalculan en cada corrida: correrlo al menos una vez por semana.
- Al 2026-12-27 no hay reglas aprobadas: 100% en efectivo.

## Guard (página 08)

- `mesa/risk/` es código simple, sin IA. El motor de órdenes pide permiso con `mesa.risk.guard.autorizar`; si la respuesta no es `aprobada`, la orden no sale. Cada decisión queda en `mesa/reports/guard.csv`.
- Los límites están en `mesa/risk/limites.json`. Solo la persona dueña los cambia, y nunca después de una buena racha.
- `python -m mesa.risk` rompe cada revisión a propósito y escribe `mesa/reports/guard_pruebas.md`. Pruebas: `tests/test_mesa_risk.py`.
- Si existe `mesa/KILL`, no sale ninguna orden, tampoco para cerrar. El Guard lo crea al caer 15% desde el máximo. Solo la persona dueña decide borrarlo.
- Una orden que solo cierra o reduce una posición pasa aunque haya pérdida del día o caída, pero no con KILL ni con datos viejos.
- El motor debe incluir en `posiciones` las órdenes enviadas y aún no ejecutadas, y verificar `mesa.risk.huella.intacta()` al partir.
- Con candado desde el 2026-12-27: la huella está en `mesa/risk.sha256`, y `.claude/settings.json` impide editar `mesa/risk/` y la huella. No modificarlos por otra vía, como Bash, ni volver a sellar sin el OK de la persona dueña.

## Motor de órdenes (página 09)

- `python -m mesa.engine` hace una pasada: verifica la huella del Guard, aplica stops y funding, cierra o reduce y después abre. Pruebas: `tests/test_mesa_engine.py`.
- Hoy solo existe la **cuenta en papel local** (`mesa/engine/papel.py`): dinero ficticio contra las órdenes en espera reales de Hyperliquid. No usa claves y no puede enviar nada a un exchange.
- Escribe en `mesa/reports/`: `fills.csv` (cada ejecución), `cuenta.csv` (valor diario), `cuenta_papel.json` (la cuenta; no editarla) y `ejecucion.md` (el resumen).
- `precio_planeado` es el precio medio al decidir. `costo_estimado_pct` usa la regla de la guía: movimiento diario por raíz de tamaño sobre volumen.
- Una orden por tipo, moneda y día. Nunca agranda ni invierte una posición, y abre solo con una señal del último cierre. En eso opera menos que las pruebas del Tester.
- Solo opera reglas con stop por moneda. Carry relativo, reversión, pares y funding no lo tienen: necesitarían una versión nueva, que cuenta como otra regla.
- Mínimo por orden: US$10, según la documentación de Hyperliquid. Comisión: 0,045%, la publicada para una cuenta nueva.
- **Testnet:** su dinero de prueba exige haber depositado antes dinero real en la red principal con la misma dirección. No está conectada; lo decide la persona dueña. No tiene LTC, CRV, LINK, XRP, BCH, TRX ni UNI.

## Auditor (página 10)

- `python -m mesa.audit` rehace las cuentas desde los archivos y escribe `mesa/reports/auditoria.md` y `brief.md`, el informe de la mañana. Pruebas: `tests/test_mesa_audit.py`.
- `python -m mesa.audit --fallas` simula 7 fallas y escribe `mesa/reports/fallas.md`.
- El agente `auditor` solo agrega lecciones a `mesa/reports/lessons.md`.
- La brecha con la prueba se mide sobre la cuenta completa, no por regla: el motor suma las posiciones de todas.
- Niveles: 30 días en papel, y después 10%, 25%, 50% y 100% del dinero. Subir requiere que la persona dueña escriba «go live»; con una brecha bajo -2 se propone bajar. Hoy no existe conexión para operar dinero real.

## Corrida diaria

- `python -m mesa.noche` hace todo, desde una copia vacía del repositorio, en menos de un minuto: precios, tamaño, reparto, motor en papel, auditoría e informe. Correrlo después de las 00:00 UTC, porque las reglas operan al abrir el día.
- Baja los precios de nuevo cada vez, así que no hace falta guardarlos ni publicarlos. Omite el funding: solo se necesita para probar reglas que lo usan, y se baja con `python -m mesa.data`.
- Al terminar se suben solo los archivos de `mesa/reports/`. La cuenta en papel vive ahí: sin subirlos, la corrida siguiente empieza de cero.
- No probar reglas viejas cada noche con `mesa.lab`: los datos nuevos no cambian su revisión.
- Programada desde el 2026-12-27, todos los días a las 00:23 UTC, con el OK de la persona dueña. Trabaja y sube en la rama `claude/jolly-mccarthy-3irm81`; si la mesa pasa a `main`, hay que cambiar la rama en la tarea programada.

## Pendientes

- **Red.** No rodear bloqueos de red o de ubicación con proxies, VPN ni espejos.
