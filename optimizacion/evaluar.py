"""
Evalúa un juego de parámetros contra casos sintéticos con la respuesta conocida.

  python optimizacion/evaluar.py                               # parámetros actuales
  python optimizacion/evaluar.py --params candidato.json       # {"marmoleo": {...}, "trimming": {...}}
  python optimizacion/evaluar.py --set marmoleo.carne_a_min=10 --set trimming.sombra_L=22
  python optimizacion/evaluar.py --conjunto validacion --modulo trimming --detalle

Imprime un JSON con el error absoluto medio (MAE, en puntos de %) de cada módulo, el % de
bifes con el BMS correcto, el peor caso y 'puntaje' = mae_marmoleo + mae_trimming
(menor es mejor). Los casos se guardan en caché en optimizacion/_cache.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import marmoleo as mm  # noqa: E402
import trimming as tr  # noqa: E402
import sinteticos  # noqa: E402

CONJUNTOS = {"entrenamiento": range(0, 16), "validacion": range(1000, 1012)}
CACHE = Path(__file__).resolve().parent / "_cache"
PENALIDAD_FALLA = 25.0   # puntos de error si el análisis no encuentra el músculo o el producto


def caso(tipo: str, semilla: int):
    """Genera (o lee de caché) un caso: imagen, valor real y descripción."""
    CACHE.mkdir(exist_ok=True)
    png, meta = CACHE / f"{tipo}_{semilla}.png", CACHE / f"{tipo}_{semilla}.json"
    if png.exists() and meta.exists():
        d = json.loads(meta.read_text(encoding="utf-8"))
        return cv2.imread(str(png)), d["real"], d["desc"]
    img, real, desc = (sinteticos.bife if tipo == "bife" else sinteticos.bolo)(semilla)
    tmp = png.with_suffix(f".{os.getpid()}.png")
    cv2.imwrite(str(tmp), img)
    os.replace(tmp, png)
    meta.write_text(json.dumps({"real": real, "desc": desc}, ensure_ascii=False), encoding="utf-8")
    return img, real, desc


def evaluar(conjunto: str, modulos: list[str], detalle: bool) -> dict:
    out, casos = {}, []
    t0 = time.time()
    if "marmoleo" in modulos:
        errores, aciertos = [], 0
        for s in CONJUNTOS[conjunto]:
            img, real, desc = caso("bife", s)
            r = mm.procesar(img, mm.Opciones(letra="A"))
            medido = r.pct if r.ok else None
            err = abs(medido - real) if r.ok else PENALIDAD_FALLA
            errores.append(err)
            aciertos += int(r.ok and r.bms == mm.bms_por_pct(real))
            casos.append({"modulo": "marmoleo", "semilla": s, "desc": desc, "real": round(real, 2),
                          "medido": None if medido is None else round(medido, 2), "error": round(err, 2),
                          "ok": r.ok})
        out["mae_marmoleo"] = round(float(np.mean(errores)), 3)
        out["max_error_marmoleo"] = round(float(np.max(errores)), 2)
        out["acierto_bms_%"] = round(100.0 * aciertos / len(errores), 1)
    if "trimming" in modulos:
        errores = []
        for s in CONJUNTOS[conjunto]:
            img, real, desc = caso("bolo", s)
            r = tr.procesar_trimming(img)
            medido = r.pct_grasa_area if r.ok else None
            err = abs(medido - real) if r.ok else PENALIDAD_FALLA
            errores.append(err)
            casos.append({"modulo": "trimming", "semilla": s, "desc": desc, "real": round(real, 2),
                          "medido": None if medido is None else round(medido, 2), "error": round(err, 2),
                          "ok": r.ok})
        out["mae_trimming"] = round(float(np.mean(errores)), 3)
        out["max_error_trimming"] = round(float(np.max(errores)), 2)
    out["puntaje"] = round(out.get("mae_marmoleo", 0.0) + out.get("mae_trimming", 0.0), 3)
    out["peor_caso"] = max(casos, key=lambda c: c["error"])
    out["segundos"] = round(time.time() - t0, 1)
    if detalle:
        out["casos"] = casos
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", help="JSON con {'marmoleo': {...}, 'trimming': {...}}")
    ap.add_argument("--set", action="append", default=[], help="modulo.clave=valor (se puede repetir)")
    ap.add_argument("--conjunto", choices=list(CONJUNTOS), default="entrenamiento")
    ap.add_argument("--modulo", choices=["marmoleo", "trimming", "ambos"], default="ambos")
    ap.add_argument("--detalle", action="store_true", help="incluye el resultado de cada caso")
    args = ap.parse_args()

    valores = {"marmoleo": {}, "trimming": {}}
    if args.params:
        d = json.loads(Path(args.params).read_text(encoding="utf-8"))
        for m in valores:
            valores[m].update(d.get(m, {}))
    for s in args.set:
        clave, valor = s.split("=", 1)
        modulo, nombre = clave.split(".", 1)
        valores[modulo][nombre] = float(valor)
    desconocidas = [f"{m}.{k}" for m, mod in (("marmoleo", mm), ("trimming", tr))
                    for k in valores[m] if k not in mod.PARAMETROS_DEFECTO]
    if desconocidas:
        sys.exit(f"Parámetros desconocidos: {', '.join(desconocidas)}")
    mm.configurar(valores["marmoleo"])
    tr.configurar(valores["trimming"])

    modulos = ["marmoleo", "trimming"] if args.modulo == "ambos" else [args.modulo]
    res = evaluar(args.conjunto, modulos, args.detalle)
    res["parametros"] = {"marmoleo": dict(mm.P), "trimming": dict(tr.TP)}
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
