"""Partes comunes de las funciones serverless (api/analizar.py y api/trimming.py)."""
import base64
import json
import sys
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

import cv2

MAX_BYTES = 4_000_000  # Vercel limita el cuerpo del pedido a 4,5 MB


def num(params, clave, defecto=None, lo=None, hi=None):
    """Número de la query string; si falta, no es número o está fuera de rango, el defecto."""
    try:
        v = float(params.get(clave, [""])[0].replace(",", "."))
    except (ValueError, AttributeError):
        return defecto
    if lo is not None and hi is not None and not lo <= v <= hi:
        return defecto
    return v


def si(params, clave, defecto):
    v = params.get(clave, [None])[0]
    return defecto if v is None else v in ("1", "true", "si", "sí")


def jpg(rgb, lado=720, calidad=82):
    """Imagen RGB -> data URL JPEG, achicada a 'lado' px."""
    h, w = rgb.shape[:2]
    k = min(1.0, lado / max(h, w))
    if k < 1:
        rgb = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, calidad])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def pasos_json(pasos):
    return [{"titulo": t, "texto": x, "img": jpg(im, lado=480, calidad=78)} for t, im, x in pasos]


def responder(h: BaseHTTPRequestHandler, codigo: int, datos: dict):
    cuerpo = json.dumps(datos, ensure_ascii=False).encode("utf-8")
    h.send_response(codigo)
    h.send_header("Content-Type", "application/json; charset=utf-8")
    h.send_header("Cache-Control", "no-store")
    h.send_header("Content-Length", str(len(cuerpo)))
    h.end_headers()
    h.wfile.write(cuerpo)


def crear_handler(analizar, ejemplo, opciones, cargar):
    """Arma el handler HTTP de una función.
    analizar(img_bgr, op) -> dict · ejemplo() -> img_bgr · opciones(params) -> op · cargar(bytes) -> img_bgr"""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            params = parse_qs(urlparse(self.path).query)
            if params.get("ejemplo"):
                return responder(self, 200, analizar(ejemplo(), opciones(params)))
            responder(self, 200, {"ok": True, "mensaje": "Enviá la foto por POST"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return responder(self, 400, {"ok": False, "mensaje": "No llegó ninguna imagen."})
            if n > MAX_BYTES:
                return responder(self, 413, {"ok": False, "mensaje": "La imagen es demasiado grande (máx. 4 MB)."})
            datos = self.rfile.read(n)
            try:
                img = cargar(datos)
            except Exception:
                return responder(self, 400, {"ok": False, "mensaje": "No se pudo leer la imagen. Probá con JPG o PNG."})
            try:
                responder(self, 200, analizar(img, opciones(parse_qs(urlparse(self.path).query))))
            except Exception as e:  # el detalle queda en los logs de Vercel
                print("error analizando:", repr(e), file=sys.stderr)
                responder(self, 500, {"ok": False, "mensaje": "Error al procesar la imagen."})

    return Handler
