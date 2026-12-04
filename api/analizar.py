"""
Función serverless (Vercel, runtime Python) que analiza una foto de bife.

  POST /api/analizar?corte=bife_chorizo&letra=A&largo_cm=18&ancho_max_mm=4
       cuerpo: la imagen (JPEG/PNG) tal cual
  GET  /api/analizar?ejemplo=1      -> analiza un bife sintético de ejemplo

Responde JSON con la categoría, las medidas y las imágenes de cada paso.
"""
import base64
import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import marmoleo as mm  # noqa: E402

MAX_BYTES = 4_000_000  # Vercel limita el cuerpo del pedido a 4,5 MB


def _num(params, clave, defecto=None, lo=None, hi=None):
    try:
        v = float(params.get(clave, [""])[0].replace(",", "."))
    except (ValueError, AttributeError):
        return defecto
    if lo is not None and hi is not None and not lo <= v <= hi:
        return defecto
    return v


def _si(params, clave, defecto):
    v = params.get(clave, [None])[0]
    return defecto if v is None else v in ("1", "true", "si", "sí")


def _jpg(rgb, lado=720, calidad=82):
    h, w = rgb.shape[:2]
    k = min(1.0, lado / max(h, w))
    if k < 1:
        rgb = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, calidad])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def opciones(params) -> mm.Opciones:
    corte = params.get("corte", ["bife_chorizo"])[0]
    letra = params.get("letra", [""])[0].upper()
    return mm.Opciones(
        corte=corte if corte in mm.CORTES else "bife_chorizo",
        largo_cm=_num(params, "largo_cm", None, 1, 60),
        ancho_max_mm=_num(params, "ancho_max_mm", 4.0, 0.5, 30),
        solo_musculo_principal=_si(params, "principal", True),
        letra=letra if letra in mm.LETRAS else None,
        balance_blancos=_si(params, "balance", False),
        excluir_brillos=_si(params, "brillos", True),
        umbral=_num(params, "umbral", None, -100, 120),
        sensibilidad=_num(params, "sensibilidad", 0.0, -30, 30),
    )


def analizar(img_bgr: np.ndarray, op: mm.Opciones) -> dict:
    r = mm.procesar(img_bgr, op)
    pasos = [{"titulo": t, "texto": x, "img": _jpg(im, lado=480, calidad=78)} for t, im, x in r.pasos]
    if not r.ok:
        return {"ok": False, "mensaje": r.mensaje, "pasos": pasos}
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
        "resultado": _jpg(r.superposicion, lado=1000, calidad=85),
        "pasos": pasos,
    }


class handler(BaseHTTPRequestHandler):
    def _responder(self, codigo, datos):
        cuerpo = json.dumps(datos, ensure_ascii=False).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        params = parse_qs(urlparse(self.path).query)
        if params.get("ejemplo"):
            return self._responder(200, analizar(mm.imagen_ejemplo(), opciones(params)))
        self._responder(200, {"ok": True, "mensaje": "Enviá la foto por POST a /api/analizar"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return self._responder(400, {"ok": False, "mensaje": "No llegó ninguna imagen."})
        if n > MAX_BYTES:
            return self._responder(413, {"ok": False, "mensaje": "La imagen es demasiado grande (máx. 4 MB)."})
        datos = self.rfile.read(n)
        try:
            img = mm.cargar(datos)
        except Exception:
            return self._responder(400, {"ok": False, "mensaje": "No se pudo leer la imagen. Probá con JPG o PNG."})
        try:
            self._responder(200, analizar(img, opciones(parse_qs(urlparse(self.path).query))))
        except Exception as e:  # el detalle queda en los logs de Vercel
            print("error analizando:", repr(e), file=sys.stderr)
            self._responder(500, {"ok": False, "mensaje": "Error al procesar la imagen."})
