# Ideas para el Tester

Fecha: 2026-12-27. Cuatro reglas; una quinta (reversión) se descartó: ver `ideas_descartadas.md`.

**Ninguna está aprobada.** Los números salen de `scout.csv` y miden solo los primeros 24 meses de datos. Sirven para ver si la ganancia supera los costos, no para saber si la regla funciona.

Para todas: BTC y ETH; la señal se calcula con el cierre diario UTC y se opera a la apertura del día siguiente; costo de 0,1% por lado; si falta un día que la señal necesita, no hay señal nueva. Los porcentajes son por operación, sobre el dinero total puesto en ella.

| Regla | Operaciones | Antes de costos | Costos | Después de costos | Margen de error | Filtro |
|---|---:|---:|---:|---:|---:|---|
| 1. Funding | 30 | 1,17% | 0,20% | **0,97%** | ±0,27% | Pasa |
| 2. Momentum semanal | 45 | 6,80% | 0,20% | **6,60%** | ±4,89% | Pasa, muy incierto |
| 3. Tendencia de 12 meses | 7 | 4,61% | 0,20% | **4,41%** | ±10,22% | No concluyente |
| 4. Pares ETH/BTC | 1 | 5,82% | 0,20% | **5,62%** | sin medir | No concluyente |

El margen de error es un error estándar. Con menos de 30 operaciones no se aprueba ni se descarta: decide el Tester.

## 1. Funding

- **Entrada:** si el funding de los últimos 30 días suma más de 0,4%, comprar la moneda y vender en corto el futuro por el mismo monto.
- **Salida:** cuando el funding de los últimos 7 días suma menos de 0.
- **Stop:** cerrar ambas partes si el precio sube 25% desde la entrada.
- **Quién paga:** quienes compran futuros con dinero prestado para apostar al alza. Pagan por el apalancamiento, y pocos toman el otro lado porque exige capital y margen.
- **Falla cuando:** un alza brusca liquida el corto, o el funding se vuelve negativo.
- **Fuentes:** [Koijen y otros, 2018](https://econpapers.repec.org/RePEc:eee:jfinec:v:127:y:2018:i:2:p:197-225); en cripto, [Schmeling y otros, BIS](https://www.bis.org/publ/work1087.pdf).
- **Límite de la medición:** cuenta solo el funding cobrado. No incluye la diferencia de precio entre la moneda y el futuro, porque no hay precios propios de la moneda al contado. 12 de 30 salidas fueron por stop.

## 2. Momentum semanal

- **Entrada:** el domingo, si la moneda subió en los últimos 7 días, comprar.
- **Salida:** el primer domingo en que los últimos 7 días no fueron positivos.
- **Stop:** 10% bajo la entrada.
- **Quién paga:** quienes reaccionan tarde a las noticias y compran cuando el movimiento ya partió. Es la razón más débil de la lista.
- **Falla cuando:** el mercado cambia de dirección cada semana.
- **Fuente:** [Liu y Tsyvinski, 2021](https://nber.org/papers/w24877), que encuentra momentum diario y semanal en cripto.
- **Límite de la medición:** en ese período BTC subió 97% y ETH 353%, así que cualquier regla que solo compra se ve bien. El Judge debe compararla con comprar y mantener. No descuenta el funding que paga quien compra futuros.

## 3. Tendencia de 12 meses

- **Entrada:** el último día del mes, si el precio subió en los últimos 365 días, comprar; si bajó, vender en corto.
- **Salida:** la primera revisión mensual en que la señal cambia.
- **Stop:** 20% desde la entrada. Después, esperar la siguiente revisión mensual.
- **Quién paga:** quienes tardan en reaccionar y quienes se cubren sin importarles el precio.
- **Falla cuando:** el mercado cambia de dirección seguido.
- **Fuente:** [Moskowitz, Ooi y Pedersen, 2012](https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:2:p:228-250), con 58 mercados. Aquí hay solo dos, muy parecidos entre sí.
- **Límite de la medición:** no descuenta funding, y necesita un año previo, así que solo alcanzó a operar 12 meses.

## 4. Pares ETH/BTC

- **Entrada:** calcular la relación ETH/BTC (en logaritmo) contra sus 365 días previos. Si se aleja más de 2 desviaciones, comprar la barata y vender la cara por montos iguales.
- **Salida:** cuando la relación vuelve a su promedio.
- **Stop:** a 3,5 desviaciones. Después, esperar a que vuelva bajo 2.
- **Quién paga:** quienes empujan una de las dos monedas con compras o ventas urgentes.
- **Falla cuando:** las dos dejan de moverse juntas para siempre.
- **Fuente:** [Gatev, Goetzmann y Rouwenhorst, 2006](https://econpapers.repec.org/RePEc:oup:rfinst:v:19:y:2006:i:3:p:797-827). Usa muchos pares de acciones; aquí hay uno solo.
- **Límite de la medición:** una sola operación no dice nada, y difícilmente llegará a las 100 que pide el Judge.
