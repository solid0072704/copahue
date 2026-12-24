#!/usr/bin/env bash
# Reconstruye el video de lanzamiento de TPDV Academy (ver README.md de esta carpeta).
# No gasta créditos de ElevenLabs: usa las tomas de voz guardadas en voz/.
#
#   bash academia/video_lanzamiento/construir.sh
#
# Resultado: academia/video_lanzamiento/salida/TPDV_Academy_lanzamiento.mp4
set -euo pipefail

AQUI="$(cd "$(dirname "$0")" && pwd)"
ACADEMIA="$(dirname "$AQUI")"
SALIDA="$AQUI/salida"
ASSETS="$AQUI/escenas/assets"
SF2="${SF2:-/usr/share/sounds/sf2/FluidR3_GM.sf2}"
mkdir -p "$SALIDA" "$ASSETS"

paso() { printf '\n▶ %s\n' "$1"; }

# 0. Logos (se descargan a mano desde el set de logos 2026 en Drive; ver README)
for logo in logo_blanco.png logo_vertical_blanco.png logo_color.png; do
  if [ ! -f "$ASSETS/$logo" ]; then
    echo "Falta escenas/assets/$logo. Descárgalo desde Drive (ver README, sección «Logos») y vuelve a ejecutar." >&2
    exit 1
  fi
done

paso "1/6 Fuentes (Montserrat y Lato)"
if [ ! -d "$SALIDA/fuentes/node_modules/@fontsource/montserrat" ]; then
  mkdir -p "$SALIDA/fuentes"
  (cd "$SALIDA/fuentes" && npm init -y >/dev/null && npm install --silent @fontsource/montserrat @fontsource/lato)
fi
F="$SALIDA/fuentes/node_modules/@fontsource"
cp "$F"/montserrat/files/montserrat-latin-{600,700,800}-normal.woff2 "$F"/lato/files/lato-latin-{400,700}-normal.woff2 "$ASSETS/"

paso "2/6 Capturas reales de la academia (simulador + Playwright)"
node "$ACADEMIA/tests/vista_previa.js" --salida "$SALIDA/capturas" --logo "$ASSETS/logo_blanco.png" --fuentes "$F" >/dev/null
for c in 01_mi_ruta 06_resultado 08_certificado 11_movil_ruta; do cp "$SALIDA/capturas/$c.png" "$ASSETS/"; done

paso "3/6 Voz (tomas guardadas de ElevenLabs)"
python3 "$AQUI/voz/armar_voz.py" "$SALIDA"

paso "4/6 Música original (MIDI → FluidSynth)"
python3 "$AQUI/musica/musica.py" "$SALIDA"
fluidsynth -ni -q -g 0.7 -r 48000 -o synth.reverb.room-size=0.75 -o synth.reverb.width=0.9 -o synth.reverb.level=0.55 \
  -F "$SALIDA/musica.wav" "$SF2" "$SALIDA/musica.mid"

paso "5/6 Escenas animadas (≈2-3 minutos)"
node "$AQUI/escenas/render.js" --linea "$SALIDA/linea.json" --video "$SALIDA/video_mudo.mp4"

paso "6/6 Mezcla y video final"
python3 "$AQUI/mezcla/mezclar.py" "$SALIDA"
ffmpeg -v error -y -i "$SALIDA/video_mudo.mp4" -i "$SALIDA/mezcla.wav" -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k \
  -ar 48000 -shortest -movflags +faststart "$SALIDA/TPDV_Academy_lanzamiento.mp4"
echo
echo "Listo: $SALIDA/TPDV_Academy_lanzamiento.mp4"
