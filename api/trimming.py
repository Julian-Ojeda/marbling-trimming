"""
Función serverless (Vercel, runtime Python): proporción magro / grasa de un bolo de recortes.

  POST /api/trimming?peso_kg=27.2&sensibilidad=0&fondo=1
       cuerpo: la imagen (JPEG/PNG) tal cual
  GET  /api/trimming?ejemplo=1      -> analiza una bandeja sintética de ejemplo
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import marmoleo as mm  # noqa: E402
import trimming as tr  # noqa: E402
from web_comun import crear_handler, jpg, num, pasos_json, si  # noqa: E402


def opciones(params) -> tr.OpcionesTrimming:
    return tr.OpcionesTrimming(
        peso_kg=num(params, "peso_kg", None, 0.01, 5000),
        detectar_fondo=si(params, "fondo", True),
        balance_blancos=si(params, "balance", False),
        excluir_brillos=si(params, "brillos", True),
        umbral=num(params, "umbral", None, -100, 120),
        sensibilidad=num(params, "sensibilidad", 0.0, -30, 30),
    )


def analizar(img_bgr, op: tr.OpcionesTrimming) -> dict:
    r = tr.procesar_trimming(img_bgr, op)
    if not r.ok:
        return {"ok": False, "mensaje": r.mensaje, "pasos": pasos_json(r.pasos)}
    redondo = lambda x, d=2: None if x is None else round(x, d)
    return {
        "ok": True,
        "cl": round(r.cl, 1), "grasa_quimica": round(r.grasa_quimica, 1),
        "especificacion": r.especificacion, "siguiente": r.siguiente, "falta": round(r.falta, 1),
        "pct_grasa_area": round(r.pct_grasa_area, 2), "pct_magro_area": round(r.pct_magro_area, 2),
        "pct_grasa_peso": round(r.pct_grasa_peso, 2), "pct_magro_peso": round(r.pct_magro_peso, 2),
        "kg_magro": redondo(r.kg_magro), "kg_grasa": redondo(r.kg_grasa),
        "fondo_detectado": r.fondo_detectado, "px_sombra": r.px_sombra, "px_brillo": r.px_brillo,
        "umbral": round(r.umbral, 1), "umbral_auto": round(r.umbral_auto, 1),
        "especificaciones": tr.ESPECIFICACIONES,
        "resultado": jpg(r.superposicion, lado=1000, calidad=85),
        "pasos": pasos_json(r.pasos),
    }


class handler(crear_handler(analizar, tr.imagen_ejemplo_trimming, opciones, mm.cargar)):
    pass
