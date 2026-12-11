"""Compara el sistema con fotos reales de referencia (ver fotos_reales/LEEME.md).

El valor real sale del nombre de cada foto:
  fotos_reales/trimming/trimming_80_20_1.jpg  -> CL 80
  fotos_reales/marmoleo/bms6_ojo_2.jpg        -> BMS 6, ojo de bife

Uso:
  python optimizacion/fotos_reales.py             # trimming y marmoleo
  python optimizacion/fotos_reales.py trimming    # solo uno
"""
import re
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import marmoleo as mm  # noqa: E402
import trimming as tr  # noqa: E402

CARPETA = RAIZ / "fotos_reales"


def fotos(sub: str):
    d = CARPETA / sub
    return sorted(p for p in d.iterdir() if p.suffix.lower() in mm.EXTENSIONES) if d.is_dir() else []


def evaluar_trimming():
    print("\nTRIMMING")
    errores = []
    for p in fotos("trimming"):
        m = re.search(r"(\d{1,3})_(\d{1,3})", p.stem)
        if not m or int(m.group(1)) + int(m.group(2)) != 100:
            print(f"  {p.name}: el nombre no tiene <magro>_<grasa> que sumen 100, la salteo")
            continue
        real = int(m.group(1))
        r = tr.procesar_trimming(mm.cargar(p))
        if not r.ok:
            print(f"  {p.name}: falló ({r.mensaje})")
            continue
        err = r.cl - real
        errores.append(err)
        print(f"  {p.name:32s} CL real {real:3d} | medido {r.cl:5.1f} | error {err:+5.1f} "
              f"| grasa visible {r.pct_grasa_area:4.1f} %")
    if errores:
        e = np.array(errores)
        print(f"  {len(e)} fotos | error medio {np.abs(e).mean():.1f} puntos de CL | sesgo {e.mean():+.1f} "
              f"({'ve menos grasa de la real' if e.mean() > 0 else 've más grasa de la real'})")
    else:
        print("  No hay fotos en fotos_reales/trimming/")


def evaluar_marmoleo():
    print("\nMARMOLEO")
    difs = []
    for p in fotos("marmoleo"):
        m = re.search(r"bms(\d{1,2})", p.stem, re.IGNORECASE)
        if not m:
            print(f"  {p.name}: el nombre no tiene bms<N>, la salteo")
            continue
        real = int(m.group(1))
        corte = "ojo_bife" if "ojo" in p.stem.lower() else "bife_chorizo"
        r = mm.procesar(mm.cargar(p), mm.Opciones(corte=corte))
        if not r.ok:
            print(f"  {p.name}: falló ({r.mensaje})")
            continue
        difs.append(r.bms - real)
        print(f"  {p.name:32s} BMS real {real:2d} | medido {r.bms:2d} ({r.pct:4.1f} %) | dif {r.bms - real:+d} "
              f"| calidad real {mm.calidad_por_bms(real)} medida {r.calidad}")
    if difs:
        d = np.array(difs)
        print(f"  {len(d)} fotos | BMS exacto {100 * np.mean(d == 0):.0f} % | a ±1 {100 * np.mean(np.abs(d) <= 1):.0f} % "
              f"| sesgo {d.mean():+.1f}")
    else:
        print("  No hay fotos en fotos_reales/marmoleo/")


if __name__ == "__main__":
    pedido = sys.argv[1:] or ["trimming", "marmoleo"]
    if "trimming" in pedido:
        evaluar_trimming()
    if "marmoleo" in pedido:
        evaluar_marmoleo()
