"""Prueba la versión web en tu compu, igual que en Vercel.

    python servidor_local.py      ->  abrir http://localhost:8000
"""
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)

from api.analizar import handler as Api  # noqa: E402


class Local(Api, SimpleHTTPRequestHandler):
    """Sirve public/ como archivos estáticos y /api/analizar con la misma función de Vercel."""

    def do_GET(self):
        if self.path.startswith("/api/analizar"):
            return Api.do_GET(self)
        return SimpleHTTPRequestHandler.do_GET(self)

    def do_POST(self):
        if self.path.startswith("/api/analizar"):
            return Api.do_POST(self)
        self.send_error(404)


if __name__ == "__main__":
    puerto = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    servidor = ThreadingHTTPServer(("127.0.0.1", puerto), partial(Local, directory=os.path.join(RAIZ, "public")))
    print(f"Abrí http://localhost:{puerto}  (Ctrl+C para cortar)")
    servidor.serve_forever()
