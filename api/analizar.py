"""
Función serverless (Vercel, runtime Python): categoría de marmoleo de un bife.

  POST /api/analizar?corte=bife_chorizo&letra=A&largo_cm=18&ancho_max_mm=4&sensibilidad=0
       cuerpo: la imagen (JPEG/PNG) tal cual
  GET  /api/analizar?ejemplo=1      -> analiza un bife sintético de ejemplo
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import marmoleo as mm  # noqa: E402
from web_comun import crear_handler, jpg, num, pasos_json, si  # noqa: E402


def opciones(params) -> mm.Opciones:
    corte = params.get("corte", ["bife_chorizo"])[0]
    letra = params.get("letra", [""])[0].upper()
    return mm.Opciones(
        corte=corte if corte in mm.CORTES else "bife_chorizo",
        largo_cm=num(params, "largo_cm", None, 1, 60),
        ancho_max_mm=num(params, "ancho_max_mm", None, 0.5, 30),
        solo_musculo_principal=si(params, "principal", True),
        letra=letra if letra in mm.LETRAS else None,
        balance_blancos=si(params, "balance", False),
        excluir_brillos=si(params, "brillos", True),
        umbral=num(params, "umbral", None, -100, 120),
        sensibilidad=num(params, "sensibilidad", 0.0, -30, 30),
    )


def analizar(img_bgr, op: mm.Opciones) -> dict:
    r = mm.procesar(img_bgr, op)
    if not r.ok:
        return {"ok": False, "mensaje": r.mensaje, "pasos": pasos_json(r.pasos)}
    return {
        "ok": True,
        "categoria": r.categoria, "letra": r.letra, "calidad": r.calidad, "bms": r.bms,
        "pct": round(r.pct, 2), "pct_bruto": round(r.pct_bruto, 2),
        "n_vetas": r.n_vetas, "ancho_medio_mm": round(r.ancho_medio_mm, 2),
        "ancho_max_veta_mm": round(r.ancho_max_veta_mm, 2), "textura": r.textura,
        "distribucion": r.distribucion, "area_cm2": round(r.area_cm2, 1),
        "mm_por_px": round(r.mm_por_px, 4), "escala_estimada": r.escala_estimada,
        "umbral": round(r.umbral, 1), "umbral_auto": round(r.umbral_auto, 1), "px_brillo": r.px_brillo,
        "bms_limites": [[b, (None if l == float("inf") else l)] for b, l in mm.BMS_LIMITES],
        "resultado": jpg(r.superposicion, lado=1000, calidad=85),
        "pasos": pasos_json(r.pasos),
    }


class handler(crear_handler(analizar, mm.imagen_ejemplo, opciones, mm.cargar)):
    pass
