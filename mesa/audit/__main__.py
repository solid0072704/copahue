"""python -m mesa.audit            revisa la mesa; escribe reports/auditoria.md y brief.md
python -m mesa.audit --fallas   simula las 7 fallas; escribe reports/fallas.md
"""
import json
import math
import sys
from datetime import datetime, timezone

from ..alloc.__main__ import cargar_reglas
from ..lab import __main__ as lab
from ..risk import guard, huella
from .fallas import simular
from .revisar import comparar_con_la_prueba, numero, revisiones

REPORTES = lab.MESA / "reports"


def leer(nombre):
    ruta = REPORTES / nombre
    return lab.leer(ruta) if ruta.exists() else []


def cargar():
    papel = REPORTES / "cuenta_papel.json"
    motor = json.loads((lab.MESA / "engine" / "config.json").read_text(encoding="utf-8"))
    config = json.loads((lab.LAB / "config.json").read_text(encoding="utf-8"))
    return {"regime": leer("regime.csv"), "plan": leer("allocation.csv"), "winners": leer("winners.csv"),
            "veredictos": leer("veredictos.csv"), "fills": leer("fills.csv"), "guard": leer("guard.csv"),
            "cuenta": leer("cuenta.csv"), "trials": leer("trials.csv"), "inicial": motor["cuenta_inicial"],
            "papel": json.loads(papel.read_text(encoding="utf-8")) if papel.exists()
            else {"efectivo": motor["cuenta_inicial"], "posiciones": {}},
            "huella": huella.intacta(), "kill": guard.KILL.exists(), "config_lab": config,
            "costo_supuesto_pct": config["costo_por_lado"] * 100}


def esperado(d):
    """Media y volatilidad diarias que tuvo en la prueba el reparto de hoy."""
    partes = {(f["regla"], f["version"]): numero(f["parte_final_pct"]) / 100 for f in d["plan"]
              if f["regla"] != "EFECTIVO" and numero(f["parte_final_pct"]) > 0}
    if not partes:
        return None
    modulos, datos, dias = cargar_reglas(d["winners"]), lab.cargar(), {}
    for g in d["winners"]:
        clave = g["regla"], g["version"]
        if clave in partes and modulos.get(clave):
            r = lab.probar(modulos[clave].reglas(lab.universo(modulos[clave], datos)), g["desde"], g["hasta"],
                           d["config_lab"])
            for dia, x in r.retornos.items():
                dias[dia] = dias.get(dia, 0.0) + partes[clave] * x
    if len(dias) < 2:
        return None
    media = sum(dias.values()) / len(dias)
    return media, math.sqrt(sum((x - media) ** 2 for x in dias.values()) / (len(dias) - 1))


def dolares(x):
    return f"{'-' if x < 0 else '+' if x > 0 else ''}US${abs(x):.2f}"


def informe_manana(d, malas, hoy, comparacion):
    valores = [float(f["valor"]) for f in d["cuenta"]] or [d["inicial"]]
    previo = valores[-2] if len(valores) > 1 else d["inicial"]
    versiones = {(t["regla"], t["version"]) for t in d["trials"] if not t["motor"].startswith("error")
                 and t["tipo"] == "revision"}
    nuevas = {t["regla"] for t in d["trials"] if t["corrida_utc"][:10] == hoy and t["tipo"] == "revision"
              and not t["motor"].startswith("error")}
    suben = [f["regla"] for f in d["plan"] if f["regla"] != "EFECTIVO"
             and numero(f["propuesta_pct"]) > numero(f["parte_aprobada_pct"]) + 1e-3]
    if d["kill"]:
        pregunta = "La mesa está detenida por el archivo KILL. ¿Quieres que revisemos juntos por qué?"
    elif malas:
        pregunta = f"Falló la revisión «{malas[0][0]}». ¿Quieres que la investigue?"
    elif suben:
        pregunta = f"¿Apruebas subir el dinero de {', '.join(suben)}?"
    else:
        pregunta = "Ninguna. Hoy no necesito una decisión tuya."
    return "\n".join([
        "# Informe de la mañana", "", f"Fecha: {hoy}. Todo el dinero es ficticio.", "",
        f"- **Resultado:** {dolares(valores[-1] - previo)} desde la lectura anterior; "
        f"{dolares(valores[-1] - d['inicial'])} desde el inicio. La cuenta vale US${valores[-1]:.2f}.",
        f"- **Posiciones abiertas:** {len(d['papel']['posiciones'])}.",
        f"- **Qué se probó hoy:** {', '.join(sorted(nuevas)) or 'nada nuevo'}. "
        f"En total, {len(versiones)} reglas con prueba completa y {len(d['winners'])} aprobadas.",
        f"- **Qué falló:** {'; '.join(f'{n}: {t}' for n, _, t in malas) or 'nada'}.",
        f"- **¿Sigue funcionando?** {comparacion}", "", "## Pregunta para ti", "", pregunta, ""])


def main():
    if "--fallas" in sys.argv:
        filas = simular()
        texto = "\n".join(["# Simulación de fallas", "", "Cada falla se provoca a propósito, con precios inventados.",
                           "", f"**La mesa resistió {sum(b for _, b, _ in filas)} de {len(filas)}.**", "",
                           "| Falla | ¿Resistió? | Qué pasó |", "|---|---|---|",
                           *(f"| {n} | {'Sí' if b else '**NO**'} | {t} |" for n, b, t in filas), ""])
        (REPORTES / "fallas.md").write_text(texto, encoding="utf-8")
        print(texto)
        return 0 if all(b for _, b, _ in filas) else 1
    hoy, d = datetime.now(timezone.utc).date().isoformat(), cargar()
    filas = revisiones(d, hoy)
    malas = [f for f in filas if not f[1]]
    _, comparacion = comparar_con_la_prueba(d["cuenta"], d["fills"], esperado(d))
    texto = "\n".join(["# Auditoría", "", f"Fecha: {hoy}. **{len(filas) - len(malas)} de {len(filas)} "
                       "revisiones bien.**", "", "| Revisión | Resultado | Detalle |", "|---|---|---|",
                       *(f"| {n} | {'Bien' if b else '**FALLA**'} | {t} |" for n, b, t in filas), "",
                       "## ¿Rinde como en la prueba?", "", comparacion, ""])
    (REPORTES / "auditoria.md").write_text(texto, encoding="utf-8")
    informe = informe_manana(d, malas, hoy, comparacion)
    (REPORTES / "brief.md").write_text(informe, encoding="utf-8")
    print(texto + "\n" + informe)
    return 1 if malas else 0


if __name__ == "__main__":
    sys.exit(main())
