"""
Proporción magro / grasa de un bolo de recortes (trimming) a partir de una foto.

Pipeline (reutiliza los pasos de carga y color de marmoleo.py):
  1-4. Carga, redimensionado, balance de blancos, suavizado y CIELAB
  5. Fondo: se toma el color del borde de la foto como "fondo" (bandeja, mesa, cinta)
     y se separa el producto por distancia de color (ΔE). Si el borde ya es carne,
     el producto llena la foto y se usa entera.
  6. Se excluyen sombras y huecos muy oscuros entre piezas, y los brillos.
  7. Umbral grasa/magro: Otsu sobre el índice L* − 2·a*.
  8. % de área → % en peso (densidades) → grasa química estimada → CL (chemical lean)
     → especificación comercial que cumple (ej. 80 CL = 80/20).

Uso por línea de comandos:
  python trimming.py foto.jpg [--peso 27.2]     -> imprime el resultado y guarda foto_resultado.png
  python trimming.py carpeta_con_fotos          -> procesa todas y genera resultados_trimming.csv
"""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from marmoleo import (EXTENSIONES, _cargar_parametros, a_lab, balance_blancos, cargar,
                      detectar_brillos, gris, indice_grasa, mascara, redimensionar)

# --------------------------------------------------------------------------- parámetros ajustables
# Valores de fábrica; parametros.json (sección "trimming") los pisa si existe.
PARAMETROS_DEFECTO = {
    "fondo_marco": 0.04,          # ancho del marco del borde donde se mide el color del fondo
    "carne_en_marco_max": 0.3,    # si más de esta fracción del marco es carne, no hay fondo visible
    "fondo_dE_min": 12.0,         # distancia de color mínima para separar producto de fondo
    "fondo_margen": 4.0,          # se suma al percentil 95 de la distancia dentro del marco
    "fondo_sombra_croma": 8.0,    # sombras sobre el fondo: más oscuras y con croma menor a esto
    "min_componente": 0.002,      # descarta manchas de producto menores a esta fracción de la foto
    "sombra_L": 18.0,             # L* menor a esto = sombra o hueco entre piezas (se excluye)
    "indice_k": 2.0,              # índice de grasa = L* − k·a*
    "otsu_sep_min": 30.0,         # separación mínima entre grupos para confiar en Otsu
    "umbral_fijo": 20.0,          # umbral cuando el histograma tiene un solo pico
}
TP = dict(PARAMETROS_DEFECTO)


def configurar(valores: dict):
    TP.update({k: type(PARAMETROS_DEFECTO[k])(v) for k, v in valores.items() if k in PARAMETROS_DEFECTO})


_cargar_parametros("trimming", configurar)

# --------------------------------------------------------------------------- conversión a CL
# Valores típicos APROXIMADOS. Calibrar con análisis de laboratorio (Soxhlet, NIR o rayos X)
# de bolos fotografiados: es lo que convierte la estimación visual en un CL confiable.
DENSIDAD_MAGRO = 1.06   # g/cm³, músculo
DENSIDAD_GRASA = 0.92   # g/cm³, tejido adiposo
LIPIDOS_GRASA = 0.80    # fracción de grasa química en el tejido graso del recorte (≈ 0,7-0,9)
LIPIDOS_MAGRO = 0.03    # grasa intramuscular del magro (≈ 0,02-0,05)

# Especificaciones comerciales de recorte por CL (80 CL = 80 % magro químico = "80/20")
ESPECIFICACIONES = [50, 60, 65, 70, 75, 80, 85, 90, 95]


@dataclass
class OpcionesTrimming:
    lado_max: int = 1000
    balance_blancos: bool = False
    suavizar: bool = True
    excluir_brillos: bool = True
    detectar_fondo: bool = True          # False = el producto llena toda la foto
    umbral: float | None = None          # None = automático (Otsu)
    sensibilidad: float = 0.0            # + = cuenta más grasa
    peso_kg: float | None = None         # peso del bolo, para pasar a kg
    recorte: tuple = (0.0, 1.0, 0.0, 1.0)


@dataclass
class ResultadoTrimming:
    ok: bool = False
    mensaje: str = ""
    pct_grasa_area: float = 0.0      # superficie visible
    pct_magro_area: float = 0.0
    pct_grasa_peso: float = 0.0      # tejido graso en peso (corrigiendo densidades)
    pct_magro_peso: float = 0.0
    grasa_quimica: float = 0.0       # % de grasa química estimada
    cl: float = 0.0                  # chemical lean estimado = 100 - grasa química
    especificacion: int | None = None   # mayor CL comercial que cumple
    siguiente: int | None = None        # próxima especificación
    falta: float = 0.0                  # puntos de CL que faltan para la siguiente
    kg_magro: float | None = None
    kg_grasa: float | None = None
    fondo_detectado: bool = False
    px_producto: int = 0
    px_grasa: int = 0
    px_magro: int = 0
    px_sombra: int = 0
    px_brillo: int = 0
    umbral: float = 0.0
    umbral_auto: float = 0.0
    pasos: list = field(default_factory=list)
    superposicion: np.ndarray | None = None


# --------------------------------------------------------------------------- 5. fondo

def separar_fondo(L, a, b, zona):
    """Devuelve (producto, distancia, umbral) o (None, None, None) si el producto llena la foto.
    El fondo se estima con la mediana del color en un marco del 4 % alrededor de la zona."""
    ys, xs = np.nonzero(zona)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = max(4, int(TP["fondo_marco"] * min(y1 - y0, x1 - x0)))
    marco = np.zeros(zona.shape, bool)
    marco[y0:y1, x0:x1] = True
    marco[y0 + m:y1 - m, x0 + m:x1 - m] = False

    carne_en_marco = ((a > 12) & (a > 0.8 * b))[marco].mean()
    if carne_en_marco > TP["carne_en_marco_max"]:
        return None, None, None

    Lf, af, bf = (float(np.median(c[marco])) for c in (L, a, b))
    dist = np.sqrt((L - Lf) ** 2 + (a - af) ** 2 + (b - bf) ** 2)
    umbral = max(TP["fondo_dE_min"], float(np.percentile(dist[marco], 95)) + TP["fondo_margen"])
    producto = (dist > umbral) & zona
    # sombras sobre el fondo: más oscuras que el fondo y sin color -> siguen siendo fondo
    producto &= ~((L < Lf) & (np.hypot(a, b) < TP["fondo_sombra_croma"]))
    k3 = np.ones((3, 3), np.uint8)
    producto = cv2.morphologyEx(producto.astype(np.uint8), cv2.MORPH_OPEN, k3)
    producto = cv2.morphologyEx(producto, cv2.MORPH_CLOSE, k3)
    # descartar manchitas sueltas (< 0,2 % de la zona)
    n, etq, stats, _ = cv2.connectedComponentsWithStats(producto, connectivity=8)
    grandes = stats[:, cv2.CC_STAT_AREA] >= TP["min_componente"] * zona.sum()
    grandes[0] = False
    return grandes[etq], dist, umbral


# --------------------------------------------------------------------------- 7. umbral

def umbral_grasa_magro(valores: np.ndarray) -> float:
    """Otsu sobre el índice. En un recorte suele haber mucho de las dos cosas, así que
    Otsu funciona bien. Si el histograma tiene un solo pico (todo magro o todo grasa),
    se usa un corte fijo de 20 en el índice, a mitad de camino entre carne y grasa típicas."""
    v = np.clip(valores.astype(np.float64), -160, 130)
    hist, bordes = np.histogram(v, bins=290, range=(-160, 130))
    centros = (bordes[:-1] + bordes[1:]) / 2
    p = hist.astype(np.float64)
    w0 = np.cumsum(p)
    w1 = w0[-1] - w0
    s0 = np.cumsum(p * centros)
    m0 = s0 / np.maximum(w0, 1)
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    i = int(np.argmax((w0 * w1 * (m0 - m1) ** 2)[:-1]))
    return float(bordes[i + 1]) if m1[i] - m0[i] >= TP["otsu_sep_min"] else TP["umbral_fijo"]


# --------------------------------------------------------------------------- 8. CL

def a_cl(pct_grasa_area: float):
    """Área visible -> peso de tejido -> grasa química -> CL."""
    fa = pct_grasa_area / 100.0
    fp = fa * DENSIDAD_GRASA / (fa * DENSIDAD_GRASA + (1 - fa) * DENSIDAD_MAGRO)
    quimica = 100.0 * (fp * LIPIDOS_GRASA + (1 - fp) * LIPIDOS_MAGRO)
    return 100.0 * fp, quimica, 100.0 - quimica


def especificacion(cl: float):
    cumple = [e for e in ESPECIFICACIONES if cl >= e]
    faltan = [e for e in ESPECIFICACIONES if cl < e]
    sig = faltan[0] if faltan else None
    return (cumple[-1] if cumple else None), sig, (sig - cl if sig else 0.0)


# --------------------------------------------------------------------------- visualización

def superponer_trimming(img, producto, grasa, excluido):
    """Fondo oscurecido, grasa en cian, magro con su color, excluido (sombras y brillos)
    en violeta, contorno del producto en amarillo."""
    out = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    out[~producto] *= 0.3
    out[grasa] = out[grasa] * 0.25 + np.array([0, 200, 255], np.float32) * 0.75
    out[excluido & producto] = out[excluido & producto] * 0.3 + np.array([150, 60, 200], np.float32) * 0.7
    interior = cv2.erode(producto.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out[producto & ~interior] = [255, 210, 63]
    return out.astype(np.uint8)


# --------------------------------------------------------------------------- pipeline

def procesar_trimming(img_bgr: np.ndarray, op: OpcionesTrimming | None = None) -> ResultadoTrimming:
    op = op or OpcionesTrimming()
    r = ResultadoTrimming()
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    img = redimensionar(img_bgr, op.lado_max)
    h, w = img.shape[:2]
    r.pasos.append(("1. Original redimensionada", rgb(img), f"{w}×{h} px."))
    if op.balance_blancos:
        img = balance_blancos(img)
        r.pasos.append(("2. Balance de blancos", rgb(img), "Lo más claro de la foto se lleva a blanco neutro."))
    if op.suavizar:
        img = cv2.bilateralFilter(img, d=5, sigmaColor=30, sigmaSpace=5)
        r.pasos.append(("3. Suavizado bilateral", rgb(img), "Quita ruido sin borrar los bordes entre grasa y magro."))

    L, a, b = a_lab(img)
    r.pasos.append(("4. Canal a* (rojo)", gris(a, -5, 60), "El magro se ve claro (rojo); la grasa y el fondo, oscuros."))

    x0, x1, y0, y1 = op.recorte
    zona = np.zeros((h, w), bool)
    zona[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
    if zona.sum() < 1000:
        r.mensaje = "La zona a analizar es demasiado chica. Ampliá los recortes."
        return r

    # 5. fondo
    producto, dist, umbral_fondo = (None, None, None)
    if op.detectar_fondo:
        producto, dist, umbral_fondo = separar_fondo(L, a, b, zona)
    if producto is None:
        producto = zona.copy()
        r.pasos.append(("5. Producto", mascara(producto),
                        "El borde de la foto ya es carne: se toma que el producto llena la foto."))
    else:
        r.fondo_detectado = True
        r.pasos.append(("5a. Distancia al color del fondo", gris(dist, 0, umbral_fondo * 3),
                        f"Claro = distinto del fondo. El fondo se estimó con el borde de la foto. Corte: ΔE {umbral_fondo:.0f}."))
        r.pasos.append(("5b. Producto", mascara(producto),
                        "Lo que no es fondo. Los huecos entre piezas que muestran la bandeja quedan afuera."))
    if producto.sum() < 0.01 * zona.sum():
        r.mensaje = ("No se encontró producto en la foto. Probá con un fondo que contraste (bandeja gris o azul), "
                     "o desactivá 'Detectar fondo' si el recorte llena la foto.")
        return r

    # 6. sombras, huecos oscuros y brillos
    sombra = L < TP["sombra_L"]
    brillos = detectar_brillos(img, a, b) if op.excluir_brillos else np.zeros_like(sombra)
    excluido = (sombra | brillos) & producto
    valido = producto & ~excluido
    r.px_sombra = int((sombra & producto).sum())
    r.px_brillo = int((brillos & producto).sum())

    # 7. umbral grasa / magro
    indice = indice_grasa(L, a, TP["indice_k"])
    r.umbral_auto = umbral_grasa_magro(indice[valido])
    r.umbral = r.umbral_auto - op.sensibilidad if op.umbral is None else float(op.umbral)
    grasa = valido & (indice > r.umbral)
    magro = valido & ~grasa
    vis = gris(indice, -60, 100)
    vis[~producto] //= 4
    r.pasos.append(("6. Índice de grasa  L* − 2·a*", vis,
                    f"Blanco = graso, oscuro = magro. Umbral {'automático' if op.umbral is None else 'manual'}: {r.umbral:.0f}."))
    r.pasos.append(("7. Grasa detectada", mascara(grasa),
                    f"Sombras excluidas: {r.px_sombra} px. Brillos excluidos: {r.px_brillo} px."))

    # 8. proporciones y CL
    r.px_producto = int(valido.sum())
    r.px_grasa = int(grasa.sum())
    r.px_magro = int(magro.sum())
    r.pct_grasa_area = 100.0 * r.px_grasa / max(r.px_producto, 1)
    r.pct_magro_area = 100.0 - r.pct_grasa_area
    r.pct_grasa_peso, r.grasa_quimica, r.cl = a_cl(r.pct_grasa_area)
    r.pct_magro_peso = 100.0 - r.pct_grasa_peso
    r.especificacion, r.siguiente, r.falta = especificacion(r.cl)
    if op.peso_kg and op.peso_kg > 0:
        r.kg_grasa = op.peso_kg * r.pct_grasa_peso / 100.0
        r.kg_magro = op.peso_kg - r.kg_grasa

    r.superposicion = superponer_trimming(img, producto, grasa, excluido)
    r.pasos.append(("8. Resultado", r.superposicion,
                    f"Grasa {r.pct_grasa_area:.1f} % de la superficie → {r.pct_grasa_peso:.1f} % en peso → "
                    f"CL {r.cl:.0f}. Cian: grasa. Violeta: excluido. Amarillo: contorno del producto."))
    r.ok = True
    return r


# --------------------------------------------------------------------------- imagen de ejemplo

def _pieza(rng, cx, cy, radio, n=12):
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = radio * rng.uniform(0.6, 1.15, n)
    return np.stack([cx + rad * np.cos(ang), cy + rad * 0.8 * np.sin(ang)], 1).astype(np.int32)


def imagen_ejemplo_trimming(semilla: int = 11, devolver_verdad: bool = False,
                            fondo=(178, 172, 166), n_piezas: int = 38, prob_grasa: float = 0.3):
    """Bandeja con recortes sintéticos (NO es una foto real). fondo en BGR: por defecto
    acero inoxidable. Con devolver_verdad=True también devuelve el % real de grasa."""
    rng = np.random.default_rng(semilla)
    h, w = 720, 960
    img = np.empty((h, w, 3), np.float32)
    img[:] = fondo
    img += np.linspace(-12, 12, w, dtype=np.float32)[None, :, None]
    img += rng.normal(0, 3, (h, 1, 1)).astype(np.float32)        # cepillado horizontal
    producto = np.zeros((h, w), bool)
    grasa = np.zeros((h, w), bool)
    magro_col = np.array((48, 42, 158), np.float32)
    grasa_col = np.array((198, 222, 238), np.float32)

    lleno = n_piezas > 80   # muchas piezas: el bolo llena la foto
    for _ in range(n_piezas):
        cx, cy = (rng.uniform(0, w), rng.uniform(0, h)) if lleno else (rng.uniform(150, 810), rng.uniform(140, 580))
        poly = _pieza(rng, cx, cy, rng.uniform(35, 80))
        # sombra que cae sobre lo que ya hay abajo
        sombra = np.zeros((h, w), np.uint8)
        cv2.fillPoly(sombra, [poly + [7, 9]], 255)
        sombra = cv2.GaussianBlur(sombra, (0, 0), 6).astype(np.float32) / 255.0
        img *= 1 - 0.35 * sombra[..., None]

        pieza = np.zeros((h, w), np.uint8)
        cv2.fillPoly(pieza, [poly], 255)
        pieza = pieza > 0
        g = np.zeros((h, w), np.uint8)
        if rng.random() < prob_grasa:   # pieza de grasa con alguna veta de carne
            g[pieza] = 255
            for _ in range(int(rng.integers(0, 3))):
                p = poly[rng.integers(len(poly))]
                cv2.line(g, (int(cx), int(cy)), (int(p[0]), int(p[1])), 0, int(rng.integers(3, 8)))
        else:                           # pieza de magro con borde de grasa y marmoleo
            k = int(rng.integers(3, 7))
            ini = int(rng.integers(len(poly)))
            borde = np.array([poly[(ini + j) % len(poly)] for j in range(k)], np.int32)
            cv2.polylines(g, [borde], False, 255, int(rng.integers(8, 22)))
            for _ in range(int(rng.integers(5, 25))):
                cv2.circle(g, (int(cx + rng.normal(0, 18)), int(cy + rng.normal(0, 14))), int(rng.integers(1, 3)), 255, -1)
        g = (g > 0) & pieza
        color = np.where(g[..., None], grasa_col, magro_col) + rng.normal(0, 5, (h, w, 1)).astype(np.float32)
        img[pieza] = color[pieza] * (0.92 + 0.08 * rng.random())
        producto |= pieza
        grasa[pieza] = g[pieza]

    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)
    if devolver_verdad:
        return img, 100.0 * grasa[producto].mean()
    return img


# --------------------------------------------------------------------------- línea de comandos

def _fmt(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def main(args):
    if not args:
        print(__doc__)
        return 1
    peso = None
    if "--peso" in args:
        i = args.index("--peso")
        peso = float(args[i + 1].replace(",", "."))
        args = args[:i] + args[i + 2:]
    rutas = []
    for a in args:
        p = Path(a)
        rutas += sorted(q for q in p.iterdir() if q.suffix.lower() in EXTENSIONES) if p.is_dir() else [p]
    filas = []
    for p in rutas:
        if p.stem.endswith("_resultado"):
            continue
        r = procesar_trimming(cargar(p), OpcionesTrimming(peso_kg=peso))
        if not r.ok:
            print(f"{p.name}: {r.mensaje}")
            continue
        salida = p.with_name(p.stem + "_resultado.png")
        cv2.imwrite(str(salida), cv2.cvtColor(r.superposicion, cv2.COLOR_RGB2BGR))
        kg = f", magro {_fmt(r.kg_magro)} kg / grasa {_fmt(r.kg_grasa)} kg" if r.kg_magro is not None else ""
        print(f"{p.name}: CL {_fmt(r.cl, 0)} ({_fmt(r.cl, 0)}/{_fmt(100 - r.cl, 0)}), cumple "
              f"{str(r.especificacion) + ' CL' if r.especificacion else 'ninguna especificación'}, "
              f"grasa visible {_fmt(r.pct_grasa_area)} %{kg} -> {salida.name}")
        filas.append([p.name, _fmt(r.cl), r.especificacion or "", _fmt(r.pct_grasa_area), _fmt(r.pct_grasa_peso),
                      _fmt(r.grasa_quimica), "" if r.kg_magro is None else _fmt(r.kg_magro, 2),
                      "" if r.kg_grasa is None else _fmt(r.kg_grasa, 2)])
    if len(rutas) > 1 and filas:
        destino = (Path(args[0]) if Path(args[0]).is_dir() else Path(args[0]).parent) / "resultados_trimming.csv"
        with open(destino, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.writer(f, delimiter=";")
            wr.writerow(["archivo", "cl_estimado", "especificacion_cumple", "grasa_area_%", "grasa_peso_%",
                         "grasa_quimica_%", "magro_kg", "grasa_kg"])
            wr.writerows(filas)
        print(f"Tabla guardada en {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
