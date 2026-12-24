"""Música original para el video: Re mayor, 72 BPM, tranquila y melódica con un crecimiento hacia el cierre.
Piano (arpegios y melodía), cuerdas (colchón), cello (bajo) y celesta (brillo final).

Uso: python3 musica.py <carpeta_salida>   → <salida>/musica.mid (luego FluidSynth lo convierte en WAV)."""
import sys
from pathlib import Path
import mido
SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'salida').resolve()
SALIDA.mkdir(parents=True, exist_ok=True)
TPB = 480; BPM = 72
mid = mido.MidiFile(ticks_per_beat=TPB)
N = {'C':0,'C#':1,'D':2,'D#':3,'E':4,'F':5,'F#':6,'G':7,'G#':8,'A':9,'A#':10,'B':11}
def nota(s):
    nombre, oct_ = s[:-1], int(s[-1]); return 12*(oct_+1) + N[nombre]
eventos = {}  # canal -> lista (tick, tipo, nota, vel)
def tocar(canal, ini_beats, dur_beats, n, vel):
    eventos.setdefault(canal, [])
    a = int(ini_beats*TPB); b = int((ini_beats+dur_beats)*TPB)
    eventos[canal].append((a, 'on', nota(n) if isinstance(n,str) else n, vel))
    eventos[canal].append((b, 'off', nota(n) if isinstance(n,str) else n, 0))
# Acordes por compás (bajo, voces del colchón, arpegio)
acordes = [
 ('D2', ['D3','A3','E4','F#4'], ['D3','A3','E4','F#4']),       # 1 D(add9)
 ('C#2',['C#3','E3','A3','E4'], ['A2','E3','A3','C#4']),       # 2 A/C#
 ('B1', ['B2','F#3','B3','D4'], ['B2','F#3','B3','D4']),       # 3 Bm
 ('G1', ['G2','D3','B3','D4'], ['G2','D3','G3','B3']),         # 4 G
 ('D2', ['D3','A3','D4','F#4'], ['D3','A3','D4','F#4']),       # 5 D
 ('A1', ['A2','E3','A3','C#4'], ['A2','E3','A3','C#4']),       # 6 A
 ('B1', ['B2','F#3','B3','D4'], ['B2','F#3','B3','D4']),       # 7 Bm
 ('G1', ['G2','D3','B3','D4'], ['G2','D3','G3','B3']),         # 8 G
 ('E2', ['E3','G3','B3','D4'], ['E3','B3','D4','G4']),         # 9 Em7
 ('G1', ['G2','D3','B3','D4'], ['G2','D3','G3','B3']),         # 10 G
 ('F#1',['F#2','D3','A3','D4'], ['F#2','D3','A3','D4']),       # 11 D/F#
 ('A1', ['A2','E3','A3','C#4'], ['A2','E3','A3','C#4']),       # 12 A
 ('B1', ['B2','F#3','B3','D4'], ['B2','F#3','B3','D4']),       # 13 Bm
 ('G1', ['G2','D3','B3','D4'], ['G2','D3','G3','B3']),         # 14 G
 ('F#1',['F#2','D3','A3','D4'], ['F#2','D3','A3','D4']),       # 15 D/F#
 ('G1', ['G2','D3','B3','F#4'], ['G2','D3','B3','F#4']),       # 16 Gmaj7
 ('A1', ['A2','D3','E3','A3'], ['A2','E3','A3','D4']),         # 17 Asus4 (→ A en la 2.ª mitad)
 ('D1', ['D3','A3','D4','F#4'], ['D2','A2','D3','F#3']),       # 18 D final
]
# Melodía (piano, desde el compás 5): (compás, pulso inicial, duración, nota)
melodia = [
 (5,0,2,'A4'),(5,2,1,'F#5'),(5,3,1,'E5'),
 (6,0,3,'E5'),(6,3,1,'C#5'),
 (7,0,1,'D5'),(7,1,1,'F#5'),(7,2,2,'B5'),
 (8,0,2,'A5'),(8,2,1,'G5'),(8,3,1,'F#5'),
 (9,0,2,'E5'),(9,2,1,'G5'),(9,3,1,'B5'),
 (10,0,3,'A5'),(10,3,1,'D5'),
 (11,0,2,'F#5'),(11,2,1,'A5'),(11,3,1,'D6'),
 (12,0,3,'C#6'),
 (13,0,1.5,'D6'),(13,1.5,0.5,'C#6'),(13,2,2,'B5'),
 (14,0,1,'A5'),(14,1,1,'B5'),(14,2,2,'D6'),
 (15,0,3,'F#5'),(15,3,1,'A5'),
 (16,0,2,'B5'),(16,2,1,'A5'),(16,3,1,'G5'),
 (17,0,2,'A5'),(17,2,1,'G5'),(17,3,1,'E5'),
 (18,0,8,'F#5'),
]
PIANO, CUERDAS, CELLO, CELESTA = 0, 1, 2, 3
programas = {PIANO: 0, CUERDAS: 49, CELLO: 42, CELESTA: 8}
for c, (bajo, colchon, arp) in enumerate(acordes):
    b0 = c*4; compas = c+1
    final = compas == 18
    crec = min(1.0, 0.55 + 0.03*compas)  # crece de a poco
    # Colchón de cuerdas
    vel_c = int(38 + 3*compas) if not final else 70
    dur = 8 if final else 4
    for n in colchon: tocar(CUERDAS, b0, dur, n, min(vel_c, 82))
    if compas == 17:  # Asus4 → A: la 4.ª (D3) resuelve a C#3
        eventos[CUERDAS] = [e for e in eventos[CUERDAS] if not (e[0] >= b0*TPB and e[2] == nota('D3'))]
        tocar(CUERDAS, b0, 2, 'D3', vel_c); tocar(CUERDAS, b0+2, 2, 'C#3', vel_c)
    # Bajo (cello) desde el compás 5
    if compas >= 5:
        tocar(CELLO, b0, 8 if final else 4, bajo, 52 + 2*min(compas, 15) if not final else 66)
    # Arpegio del piano: corcheas suaves; en el compás final, un acorde abierto
    if final:
        for i, n in enumerate(arp): tocar(PIANO, b0 + i*0.12, 8, n, 52)
        tocar(PIANO, b0 + 0.6, 8, 'A4', 44); tocar(PIANO, b0 + 0.75, 8, 'D5', 44)
    else:
        patron = [arp[0], arp[1], arp[2], arp[3], arp[2], arp[1], arp[2], arp[3]]
        if compas == 17: patron = ['A2','E3','A3','D4','A3','E3','A3','C#4']
        for i, n in enumerate(patron):
            v = int((34 if compas <= 4 else 40) + (6 if i % 2 == 0 else 0) + 2*min(compas-1, 12)*0.6)
            tocar(PIANO, b0 + i*0.5, 0.9, n, v)
# Melodía
for compas, p, d, n in melodia:
    v = 58 + (6 if compas >= 13 else 0)
    tocar(PIANO, (compas-1)*4 + p, d, n, v)
# Celesta: brillo sutil en el cierre (compases 13-18)
for compas, p, n in [(13,0,'F#6'),(14,2,'D6'),(15,0,'A6'),(16,2,'B6'),(17,0,'A6'),(18,0,'D7'),(18,0.5,'A6'),(18,1,'F#6')]:
    tocar(CELESTA, (compas-1)*4 + p, 2, n, 34)
# Escribir pistas
pista0 = mido.MidiTrack(); mid.tracks.append(pista0)
pista0.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(BPM), time=0))
for canal, evs in eventos.items():
    tr = mido.MidiTrack(); mid.tracks.append(tr)
    tr.append(mido.Message('program_change', channel=canal, program=programas[canal], time=0))
    tr.append(mido.Message('control_change', channel=canal, control=91, value=90 if canal != CELLO else 70, time=0))  # reverb
    tr.append(mido.Message('control_change', channel=canal, control=7, value={PIANO:100, CUERDAS:88, CELLO:78, CELESTA:70}[canal], time=0))
    evs.sort(key=lambda e: (e[0], 0 if e[1]=='off' else 1))
    ahora = 0
    for tick, tipo, n, vel in evs:
        msg = mido.Message('note_on' if tipo=='on' else 'note_off', channel=canal, note=n, velocity=vel, time=tick-ahora)
        tr.append(msg); ahora = tick
mid.save(str(SALIDA / 'musica.mid'))
print('duración MIDI (s):', round(mid.length, 2))
