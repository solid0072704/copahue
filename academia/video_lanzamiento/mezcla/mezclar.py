"""Mezcla final: voz + música con una curva de volumen (no un compresor).

Mientras habla la locutora, la música queda ~14 dB bajo la voz; en la entrada y en el cierre sube.
Después se normaliza a -16 LUFS (pico real -1.5 dB), el estándar para video en web y redes.

Uso: python3 mezclar.py <carpeta_salida>   (lee voz.wav, musica.wav y linea.json; escribe mezcla.wav)
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np

AQUI = Path(__file__).resolve().parent
SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else AQUI.parent / 'salida').resolve()
SR = 48000
BAJO_VOZ, ENTRADA, CIERRE = -14.0, -7.0, -6.0   # dB de la música respecto de la voz


def cargar(f, canales):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(f), '-ac', str(canales), '-ar', str(SR), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, canales).copy()


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)


L = json.loads((SALIDA / 'linea.json').read_text(encoding='utf-8'))
E, DUR = L['escenas'], L['duracion']
n = int(DUR * SR)
voz = cargar(SALIDA / 'voz.wav', 1)[:n, 0]
if len(voz) < n:
    voz = np.concatenate([voz, np.zeros(n - len(voz), np.float32)])
mus = cargar(SALIDA / 'musica.wav', 2)[:n]
if len(mus) < n:
    mus = np.vstack([mus, np.zeros((n - len(mus), 2), np.float32)])

voz_db = rms_db(np.concatenate([voz[int(e['inicio'] * SR):int(e['fin'] * SR)] for e in E]))
fin_voz = E[-1]['palabras'][-1][2] + 0.25
tramos = [(0, E[0]['inicio'], ENTRADA)]
for k, e in enumerate(E):
    tramos.append((e['inicio'], E[k + 1]['inicio'] if k + 1 < len(E) else fin_voz, BAJO_VOZ))
tramos.append((fin_voz, DUR, CIERRE))

ganancia_db = np.zeros(n, np.float32)
for a, b, rel in tramos:
    i, j = int(a * SR), int(b * SR)
    ganancia_db[i:j] = (voz_db + rel) - rms_db(mus[i:j])
w = int(0.5 * SR)  # transiciones suaves de ~0,5 s
pad = np.concatenate([np.full(w, ganancia_db[0]), ganancia_db, np.full(w, ganancia_db[-1])])
ganancia_db = np.convolve(pad, np.ones(w, np.float32) / w, mode='same')[w:-w]

fundido = np.ones(n, np.float32)
fi, fo = int(0.5 * SR), int(3.2 * SR)
fundido[:fi] = np.linspace(0, 1, fi)
fundido[-fo:] = np.linspace(1, 0, fo) ** 1.5
musica = mus * (10 ** (ganancia_db / 20))[:, None] * fundido[:, None]
for a, b, rel in tramos:
    i, j = int(a * SR), int(b * SR)
    print(f'{a:6.2f}-{b:6.2f} s  música {rms_db(musica[i:j]) - voz_db:+.1f} dB respecto de la voz')

mezcla = musica + voz[:, None]
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-',
                '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11:linear=true', '-ar', str(SR), str(SALIDA / 'mezcla.wav')],
               input=mezcla.astype(np.float32).tobytes(), check=True)
print(f'Mezcla → {SALIDA / "mezcla.wav"}')
