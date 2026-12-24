# Video de lanzamiento de TPDV Academy

Video de 1 minuto 3 segundos (1920×1080, 30 fps) para presentar la academia al resto de la organización.
Lo narra «Victoria», una voz femenina chilena de la biblioteca de ElevenLabs, sobre música original y
escenas animadas con capturas reales de la plataforma.

Todo se reconstruye con un solo comando y **sin gastar créditos de ElevenLabs**, porque las tomas de
voz ya están guardadas en `voz/`.

```bash
bash academia/video_lanzamiento/construir.sh
```

El resultado queda en `academia/video_lanzamiento/salida/TPDV_Academy_lanzamiento.mp4` (unos 3 minutos).

## Qué se necesita

- Node.js con Playwright y Chromium (los mismos de `academia/tests/vista_previa.js`).
- Python 3 con `numpy` y `mido` (`pip install numpy mido`).
- `ffmpeg`.
- FluidSynth y el banco de sonidos FluidR3 (`apt-get install fluidsynth fluid-soundfont-gm`). Si el
  banco está en otra ruta, se indica con `SF2=/ruta/FluidR3_GM.sf2`.

### Logos

Los logos no se publican en el repositorio. Antes de construir, descarga estos tres archivos del set de
logos 2026 en Drive y déjalos en `academia/video_lanzamiento/escenas/assets/` con estos nombres:

| Archivo en Drive | ID de Drive | Guardar como |
| --- | --- | --- |
| horizontal_blanco.png | `1XWLUOPw-nXc8ps8VOdk_sc7glwxIk_dD` | `logo_blanco.png` |
| vertical_blanco.png | `1HSw2WFBGAKTvSjev4LH8GRuWq2ePvxaL` | `logo_vertical_blanco.png` |
| Horizontal_multicolor.png | `1PpMp46Vcb0dZiZeGX9L1aglMz1APL_RM` | `logo_color.png` |

Las fuentes (Montserrat y Lato) se descargan solas desde npm, y las capturas de la academia se generan
con el simulador de pruebas (datos ficticios), así que tampoco se guardan en el repositorio.

## Cómo está hecho

| Paso | Archivo | Qué hace |
| --- | --- | --- |
| Guion y voz | `guion.md`, `voz/victoria1.mp3`, `voz/victoria2.mp3` | Texto narrado y las dos tomas de ElevenLabs (modelo `eleven_v4`). |
| Pista de voz | `voz/armar_voz.py`, `voz/palabras.json` | Toma de cada toma la frase más limpia, corta en los silencios reales, deja aire entre escenas y anota cuándo se dice cada palabra (`salida/linea.json`). |
| Música | `musica/musica.py` | Composición original en Re mayor a 72 BPM (piano, cuerdas, cello y celesta), tranquila y con un crecimiento hacia el cierre. FluidSynth la convierte en audio. |
| Escenas | `escenas/video.html`, `escenas/render.js` | Nueve escenas con la marca (#005A82, #007264, #FFB829, #85B500; Montserrat y Lato). Cada animación se dispara con la palabra que la nombra; Playwright las graba cuadro a cuadro. |
| Mezcla | `mezcla/mezclar.py` | La música queda unos 14 dB bajo la voz mientras se habla y sube en la entrada y el cierre. Volumen final de -16 LUFS, el estándar para web y redes. |

### Las escenas

1. Presentación: logo y «TPDV Academy», la nueva plataforma de inducción.
2. Todo en un solo lugar: videos, guías y herramientas, con la ruta real de la plataforma.
3. La ruta: 8 módulos en 4 semanas, que aparecen a medida que se nombran.
4. Mini evaluación de 4 preguntas por video; al aprobarla se abre lo que sigue.
5. Evaluación final de cada módulo.
6. Barra de avance que llega al 100% justo cuando la voz lo dice.
7. Práctica con la tutora y certificado.
8. Cómo entrar: correo de Tu Proyecto de Vida, en computador o celular.
9. Cierre: «Tu camino comienza aquí.»

## Cambiar algo

- **Textos en pantalla o animaciones:** edita `escenas/video.html` y vuelve a ejecutar `construir.sh`.
  Para revisar cuadros sueltos sin grabar todo:
  `node escenas/render.js --linea salida/linea.json --cuadros 5,20,42 --dir salida/cuadros`.
- **Música:** edita acordes o melodía en `musica/musica.py`.
- **Guion o voz:** hay que generar tomas nuevas en ElevenLabs (cuesta unos 460 créditos por toma),
  reemplazar los MP3 de `voz/`, actualizar las marcas de tiempo de `voz/palabras.json` (vienen en la
  respuesta de ElevenLabs) y revisar en `voz/armar_voz.py` de qué toma sale cada escena.
