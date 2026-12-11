"""Prueba la versión web en tu compu, igual que en Vercel.

    python servidor_local.py      ->  abrir http://localhost:8000  (marmoleo)
                                       y http://localhost:8000/trimming.html
"""
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)

from api.analizar import handler as Marmoleo  # noqa: E402
from api.trimming import handler as Trimming  # noqa: E402

RUTAS = {"/api/analizar": Marmoleo, "/api/trimming": Trimming}


class Local(SimpleHTTPRequestHandler):
    """Sirve public/ como archivos estáticos y /api/* con las mismas funciones de Vercel."""

    def _api(self):
        return RUTAS.get(urlparse(self.path).path)

    def do_GET(self):
        api = self._api()
        return api.do_GET(self) if api else super().do_GET()

    def do_POST(self):
        api = self._api()
        return api.do_POST(self) if api else self.send_error(404)


if __name__ == "__main__":
    puerto = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    servidor = ThreadingHTTPServer(("127.0.0.1", puerto), partial(Local, directory=os.path.join(RAIZ, "public")))
    print(f"Abrí http://localhost:{puerto}  (Ctrl+C para cortar)")
    servidor.serve_forever()
