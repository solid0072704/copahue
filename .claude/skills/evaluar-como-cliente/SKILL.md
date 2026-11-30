---
name: evaluar-como-cliente
description: Evalúa un producto, servicio, landing, ebook, correo de venta, propuesta, precio o flujo como si fueran clientes reales. Arma un panel de 5 a 7 clientes simulados (incluidos el escéptico y el que no compra), recorre con cada uno el viaje completo (primera impresión, entender la oferta, confianza, precio, objeciones y decisión) y entrega un informe con puntuaciones, citas en primera persona, fricciones y mejoras priorizadas con el texto ya reescrito. Úsala cuando pidan "evalúa mi servicio/producto como cliente", "qué pensaría un cliente de esto", "ponte en los zapatos del cliente", "mystery shopper", "focus group", "panel de clientes", "testea mi landing/oferta/correo/ebook", "por qué no me compran" o "compara la versión A y la B".
---

# Evaluar como cliente · panel de clientes simulados

Pones el material frente a un panel de clientes ficticios pero realistas, y cada uno reacciona como lo haría
una persona real: con poco tiempo, con dudas y con alternativas. El objetivo es encontrar lo que impide comprar
**antes** de gastar en publicidad o de probar con clientes reales.

## Reglas que no se rompen

1. **Es una simulación, no datos reales.** Dilo en el informe. Los resultados son hipótesis que hay que validar
   con personas reales; nunca los presentes como "los clientes dicen".
2. **El cliente solo sabe lo que ve.** Evalúa el material tal como llega al cliente, no lo que el creador quiso
   decir. Si algo no está escrito en la página o el correo, el cliente no lo sabe.
3. **Nada de complacencia.** Los clientes reales están apurados, distraídos y desconfían. Al menos 2 personas
   del panel no deben comprar, salvo que el material sea de verdad excelente (y entonces explica por qué).
4. **Cada opinión apunta a algo concreto.** Toda reacción cita la frase, sección, imagen o paso que la provocó.
5. **Voces independientes.** Las personas no se ponen de acuerdo entre sí ni convergen en la misma opinión.
   Si dos coinciden, que sea por motivos distintos.

## Paso 1 · Reunir el material

Acepta lo que te den: URL, PDF, ebook, presentación, texto pegado, correo, capturas o la app funcionando.
Si es una URL, léela; si es una app, ábrela y recórrela como lo haría un cliente nuevo.

Necesitas cuatro datos. Si no aparecen en el material, pregunta **una sola vez**, todo junto; si no hay
respuesta, asume, y escribe tus supuestos al inicio del informe:

- Qué es y qué problema resuelve.
- Para quién es (cliente ideal, sector, tamaño, país).
- Precio o esfuerzo que se le pide al cliente (dinero, datos, tiempo, una reunión).
- La acción que se busca (comprar, agendar, descargar, responder).

### En este repositorio

Si piden evaluar "mi servicio" sin pasar material, estos son los puntos de contacto que vive el cliente:

| Punto de contacto | Dónde está | Cómo evaluarlo |
|---|---|---|
| Correos de seguimiento a quien descargó el ebook | `agentes_ebook/plantillas.py` | Léelos en orden, como los recibe un lead caliente, uno tibio y uno frío. |
| Ebook / guías | `PDF/` | Como alguien que lo descargó por curiosidad y decide si vale la pena una reunión. |
| Alertas y propuesta de reunión | `agentes_ebook/reuniones.py`, `agentes_ebook/notificador.py` | Como el lead que recibe la invitación y los horarios. |
| Tablero y apps internas | `tablero_ebook.py`, `app.py`, `grok.py` | Aquí el "cliente" es el usuario interno: evalúa claridad y facilidad de uso. |

El mercado por defecto es Latinoamérica, en español, sector finanzas y empresas (CFO, gerentes, contadores,
dueños de pyme). Ajusta si el material dice otra cosa.

## Paso 2 · Armar el panel

Entre 5 y 7 personas, con esta mezcla (adapta los roles al mercado del producto):

1. **El cliente ideal**: para quien se diseñó la oferta. Si él no compra, hay un problema serio.
2. **El escéptico**: ya lo estafaron o le vendieron humo. Busca pruebas, casos, nombres y letra chica.
3. **El que compara**: tiene una alternativa concreta. Nómbrala: un competidor, "lo hago yo en Excel",
   "le pregunto a mi contador" o "no hago nada".
4. **El apurado**: 30 segundos, desde el celular, entre dos reuniones. Solo lee títulos y botones.
5. **El principiante**: no conoce la jerga. Marca cada palabra que no entiende.
6. **El que aprueba pero no usa**: el gerente o dueño que firma el presupuesto, o el usuario que
   tiene que convencer a su jefe.
7. *(opcional)* **El que no encaja**: el cliente equivocado; muestra a quién está atrayendo el mensaje sin querer.

Ficha de cada persona (breve, en una tabla o lista):

- Nombre ficticio, cargo, empresa (sector, tamaño, país).
- Qué problema tiene hoy y cómo llegó al material.
- Qué le importa y qué teme.
- Presupuesto y quién decide.
- Alternativa actual.
- Nivel de conocimiento del tema y dispositivo.

## Paso 3 · El recorrido de cada cliente

Escribe en primera persona, con la voz de cada cliente (frases cortas y reales, no lenguaje de consultor).
Por cada persona, recorre las etapas que apliquen:

1. **Primeros 5 segundos**: ¿qué cree que es? ¿Sigue o se va?
2. **Entender la oferta**: que la explique con sus palabras: qué gana, para quién es y qué tiene que hacer ahora.
   Si su explicación no coincide con lo que el creador quería decir, eso es un hallazgo.
3. **Confianza**: qué le da credibilidad y qué se la quita (pruebas, casos, remitente, diseño, errores,
   promesas exageradas, falta de precio o de contacto).
4. **Precio y esfuerzo**: dinero, tiempo, datos que entrega, riesgo y cambios en su forma de trabajar.
5. **Objeciones**: la que diría en voz alta y la que pensaría sin decirla.
6. **Decisión**: compra, agenda, responde, lo deja para después o se va, y **qué tendría que cambiar** para que decida otra cosa.
7. **Después** *(si aplica)*: primer correo, onboarding, primer uso. ¿Lo recomendaría?

Puntuación de cada persona, con una línea de justificación atada al material:

| Criterio | Escala |
|---|---|
| Claridad (entiende qué es y qué hacer) | 1–10 |
| Relevancia (es para alguien como yo) | 1–10 |
| Confianza | 1–10 |
| Valor percibido frente al precio o esfuerzo | 1–10 |
| Facilidad del siguiente paso | 1–10 |
| Intención de actuar | 0–100 % |
| Recomendaría (NPS) | 0–10 |

### Evaluación a ciegas (opcional)

Si piden una evaluación "a ciegas" o más profunda, evalúa a cada persona por separado con un subagente que
reciba **solo** el material y la ficha de la persona, sin la intención del creador ni las opiniones de las demás.
Así se evita que el panel sepa lo que "debería" entender.

## Paso 4 · Síntesis

1. **Tabla del panel**: persona · decisión · intención · NPS · la frase que lo resume.
2. **Fricciones principales** (3 a 5): dónde ocurren, cuántas personas tropezaron y la gravedad
   (🔴 impide la compra · 🟠 genera duda · 🟡 molesta).
3. **Objeciones recurrentes** y la respuesta que falta en el material.
4. **Lo que funciona**: lo que hay que conservar.
5. **Brecha de mensaje**: lo que quieres que entiendan frente a lo que entendieron.
6. **Mejoras priorizadas** por impacto y esfuerzo. Para cada mejora de texto, escribe el **antes → después**
   listo para copiar.
7. **Cómo validarlo con clientes reales**: 3 preguntas para hacer a clientes de verdad, un test A/B posible y
   la métrica que hay que mirar (en este repo, por ejemplo, la tasa de respuesta por segmento del tablero).

Cierra con: *"Panel simulado: son hipótesis para validar con clientes reales, no resultados de una encuesta."*

## Variantes

- **Rápida**: 3 personas (cliente ideal, escéptico y apurado), solo primera impresión y decisión, y las 3 mejoras principales.
- **A vs B**: cada persona ve las dos versiones, elige una y explica por qué. Termina con un conteo y la versión ganadora por segmento.
- **Secuencia**: para correos o un embudo, el panel avanza paso a paso y marca en qué paso abandona cada persona.

## Formato de entrega

Entrega el informe en el chat, en español, con tablas y sin relleno. Si el usuario lo va a compartir con su
equipo o socios, ofrécelo como página o documento.
