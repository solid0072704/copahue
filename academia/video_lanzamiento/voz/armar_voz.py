"""Arma la pista de voz del video a partir de las dos tomas de ElevenLabs (voz «Victoria», chilena).

- Escenas 1-4 y 6-9 salen de la toma 2 (dice bien «ventas»); la escena 5 sale de la toma 1
  (dice limpio «sin saltarte nada»).
- Cada escena se corta en el centro del silencio real entre frases (las marcas de tiempo de
  ElevenLabs vienen algo corridas, por eso se busca el silencio en el audio).
- Se iguala el volumen de cada tramo, se agrega aire entre escenas y se normaliza a -18 LUFS.

Salida: <salida>/voz.wav y <salida>/linea.json (inicio y fin de cada escena y el momento de
cada palabra, que usan las escenas animadas para sincronizarse con la voz).

Uso: python3 armar_voz.py <carpeta_salida>
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np

AQUI = Path(__file__).resolve().parent
SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else AQUI.parent / 'salida').resolve()
SALIDA.mkdir(parents=True, exist_ok=True)
SR = 48000
ENTRADA, AIRE, COLA = 1.6, 0.7, 3.6   # segundos: antes de la voz, entre escenas y al final


def cargar(f):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(f), '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def silencio_mas_largo(a, desde, hasta, umbral=-40):
    """(duración, centro) del silencio más largo entre desde y hasta (s), con umbral en dB bajo el pico."""
    hop, win = int(0.005 * SR), int(0.02 * SR)
    seg = a[int(desde * SR):int(hasta * SR)]
    env = np.array([np.sqrt((seg[k:k + win] ** 2).mean()) for k in range(0, max(1, len(seg) - win), hop)])
    db = 20 * np.log10(env + 1e-9) - 20 * np.log10(np.abs(a).max())
    mejor, k, q = (0, None), 0, db < umbral
    while k < len(q):
        if q[k]:
            j = k
            while j < len(q) and q[j]:
                j += 1
            if j - k > mejor[0]:
                mejor = (j - k, k)
            k = j
        else:
            k += 1
    if mejor[1] is None:
        return 0, None
    return mejor[0] * hop / SR, desde + (mejor[1] + mejor[0] / 2) * hop / SR + win / 2 / SR


def corte(a, fin_anterior, inicio_siguiente):
    largo, centro = silencio_mas_largo(a, fin_anterior - 0.25, inicio_siguiente + 0.15)
    assert centro is not None and largo >= 0.2, f'Sin silencio entre {fin_anterior} y {inicio_siguiente}'
    return centro


def rms_voz(a):
    f = a[:len(a) // 480 * 480].reshape(-1, 480)
    r = np.sqrt((f ** 2).mean(1))
    r = r[r > r.max() * 0.1]
    return np.sqrt((r ** 2).mean())


P = json.loads((AQUI / 'palabras.json').read_text(encoding='utf-8'))
v1, v2 = cargar(AQUI / 'victoria1.mp3'), cargar(AQUI / 'victoria2.mp3')
w2 = P['v2']
idx, b = [], 0
for palabra in ['Te', 'Todo', 'Recorres', 'Cada', 'Y', 'Tu', 'Al', 'Entra', 'Academia']:
    while w2[b][0] != palabra:
        b += 1
    idx.append(b)
    b += 1

tramos = []
for k in range(9):
    if k == 4:  # escena 5 desde la toma 1
        ws, audio = P['v1_e5'], v1
        ini = corte(v1, P['v1_e5_antes'], ws[0][1])
        fin = corte(v1, ws[-1][2], P['v1_e5_despues'])
    else:
        i, j = idx[k], (idx[k + 1] if k < 8 else len(w2))
        ws, audio = w2[i:j], v2
        ini = 0.0 if k == 0 else corte(v2, w2[i - 1][2], ws[0][1])
        fin = len(v2) / SR if k == 8 else corte(v2, ws[-1][2], w2[j][1])
    tramos.append((audio[int(ini * SR):int(fin * SR)].copy(), [[w, s - ini, e - ini] for w, s, e in ws]))

ref = np.median([rms_voz(a) for a, _ in tramos])
pista, t, linea = [np.zeros(int(ENTRADA * SR), np.float32)], ENTRADA, []
for n, (a, ws) in enumerate(tramos):
    a = a * (ref / rms_voz(a))
    fade = int(0.012 * SR)
    a[:fade] *= np.linspace(0, 1, fade)
    a[-fade:] *= np.linspace(1, 0, fade)
    linea.append({'escena': n + 1, 'inicio': round(t, 3), 'fin': round(t + len(a) / SR, 3),
                  'palabras': [[w, round(t + s, 3), round(t + e, 3)] for w, s, e in ws]})
    pista.append(a.astype(np.float32))
    t += len(a) / SR
    if n < 8:
        pista.append(np.zeros(int(AIRE * SR), np.float32))
        t += AIRE
pista.append(np.zeros(int(COLA * SR), np.float32))
voz = np.concatenate(pista)

subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-',
                '-af', 'loudnorm=I=-18:TP=-3:LRA=11', '-ar', str(SR), str(SALIDA / 'voz.wav')],
               input=voz.tobytes(), check=True)
(SALIDA / 'linea.json').write_text(json.dumps({'duracion': round(len(voz) / SR, 3), 'escenas': linea},
                                              ensure_ascii=False, indent=1), encoding='utf-8')
print(f'Voz: {len(voz) / SR:.2f} s → {SALIDA / "voz.wav"}')
