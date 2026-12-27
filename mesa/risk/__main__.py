"""python -m mesa.risk            rompe cada revisión a propósito; escribe reports/guard_pruebas.md
python -m mesa.risk --huella   muestra la huella y si coincide con la sellada
python -m mesa.risk --sellar   guarda la huella (solo con el OK de la persona dueña)
"""
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .guard import Cuenta, Orden, Posicion, Precio, autorizar
from .huella import SELLO, huella, intacta

AHORA = 1_800_000_000.0
DIA = datetime.fromtimestamp(AHORA, timezone.utc).date().isoformat()
# Cuenta de US$1.000. Compra a 100 con stop en 95: 1 unidad pierde US$5.
ORDEN = Orden("prueba", "BTC", 1, 1.0, 100.0, 95.0)
CUENTA = Cuenta(1000.0, 1000.0, 1000.0, DIA, AHORA, ())
PRECIO = Precio("BTC", 100.0, AHORA)
SEIS = tuple(Posicion(f"M{i}", 1, 1.0, 100.0, 95.0) for i in range(6))
MITAD = CUENTA._replace(valor=950.0, inicio_dia=950.0)
CUARTO = CUENTA._replace(valor=900.0, inicio_dia=900.0)

# (caso, orden, cuenta, precio, hay KILL, inicio del motivo esperado; None = debe pasar)
CASOS = [
    ("Orden correcta: pierde US$5 al stop", ORDEN, CUENTA, PRECIO, False, None),
    ("Existe el archivo KILL", ORDEN, CUENTA, PRECIO, True, "1 "),
    ("Perdería US$5,05 al stop", ORDEN._replace(cantidad=1.01), CUENTA, PRECIO, False, "2 "),
    ("Repetir una compra ya hecha", ORDEN, CUENTA._replace(
        posiciones=(Posicion("BTC", 1, 1.0, 100.0, 95.0),)), PRECIO, False, "2 "),
    ("Sin stop", ORDEN._replace(stop=None), CUENTA, PRECIO, False, "3 "),
    ("Stop al lado equivocado", ORDEN._replace(stop=105.0), CUENTA, PRECIO, False, "3 "),
    ("La cuenta perdió 2% hoy", ORDEN._replace(cantidad=.9), CUENTA._replace(valor=980.0), PRECIO,
     False, "4 "),
    ("La cuenta cayó 15% desde su máximo", ORDEN._replace(cantidad=.1),
     CUENTA._replace(valor=850.0, inicio_dia=850.0), PRECIO, False, "5 "),
    ("Séptima posición: riesgo total de 3,5%", ORDEN, CUENTA._replace(posiciones=SEIS), PRECIO, False, "6 "),
    ("Precio de hace 60 segundos", ORDEN, CUENTA, PRECIO._replace(momento=AHORA - 60), False, "7 "),
    ("Posición mayor que la cuenta, con stop muy cercano", ORDEN._replace(cantidad=11.0, stop=99.9),
     CUENTA, PRECIO, False, "8 "),
    ("Caída de 5%: arriesga la mitad", ORDEN._replace(cantidad=.47), MITAD, PRECIO, False, None),
    ("Caída de 5%: arriesga más de la mitad", ORDEN._replace(cantidad=.48), MITAD, PRECIO, False, "2 "),
    ("Caída de 10%: arriesga un cuarto", ORDEN._replace(cantidad=.22), CUARTO, PRECIO, False, None),
    ("Caída de 10%: arriesga más de un cuarto", ORDEN._replace(cantidad=.23), CUARTO, PRECIO, False, "2 "),
    ("Cerrar una posición aunque el día vaya en −3%", ORDEN._replace(lado=-1, stop=None),
     CUENTA._replace(valor=970.0, posiciones=(Posicion("BTC", 1, 1.0, 100.0, 95.0),)), PRECIO, False, None),
    ("Dato inválido: cantidad que no es un número", ORDEN._replace(cantidad=float("nan")), CUENTA, PRECIO,
     False, "datos"),
]


def correr_caso(caso):
    _, orden, cuenta, precio, hay_kill, esperado = caso
    with tempfile.TemporaryDirectory() as carpeta:
        kill = Path(carpeta) / "KILL"
        if hay_kill:
            kill.touch()
        d = autorizar(orden, cuenta, precio, AHORA, kill, Path(carpeta) / "guard.csv")
    bien = d.aprobada if esperado is None else len(d.motivos) == 1 and d.motivos[0].startswith(esperado)
    return d, bien


def main():
    if "--sellar" in sys.argv:
        SELLO.write_text(huella() + "\n", encoding="utf-8")
    if "--sellar" in sys.argv or "--huella" in sys.argv:
        print(huella(), "coincide con la sellada" if intacta() else "NO coincide con la sellada")
        return 0 if intacta() else 1
    filas, fallas = [], 0
    for caso in CASOS:
        decision, bien = correr_caso(caso)
        fallas += not bien
        filas.append(f"| {caso[0]} | {'Pasa' if decision.aprobada else 'Bloqueada'} | "
                     f"{'; '.join(decision.motivos) or '-'} | {'Sí' if bien else '**NO**'} |")
    texto = "\n".join(["# Pruebas del Guard", "",
                       "Cada caso rompe una sola cosa, sobre una cuenta inventada de US$1.000.", "",
                       f"**{len(CASOS) - fallas} de {len(CASOS)} casos respondieron como debían.**", "",
                       "| Caso | Respuesta | Motivo | ¿Era lo esperado? |", "|---|---|---|---|", *filas, ""])
    (SELLO.parent / "reports" / "guard_pruebas.md").write_text(texto, encoding="utf-8")
    print(texto)
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
