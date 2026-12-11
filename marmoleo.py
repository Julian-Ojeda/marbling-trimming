"""
Categoría de marmoleo (estilo japonés: BMS 1-12 -> calidad 1-5, ej. A3 / A5)
a partir de una foto de bife de chorizo u ojo de bife.

Pipeline (cada paso es una función de este archivo):
  1. Carga respetando la orientación del celular (EXIF) y redimensionado
  2. Balance de blancos (opcional)
  3. Suavizado de ruido con filtro bilateral
  4. Conversión a CIELAB
  5. Segmentación del músculo: zona roja más grande, con los agujeros (vetas) rellenos
  6. Detección de brillos (se excluyen de la medición)
  7. Umbral grasa/carne: Otsu sobre un índice de "blancura" (L* - 2·a*)
  8. Ancho de cada veta con la transformada de distancia
  9. Filtro intramuscular: las vetas muy anchas o que entran desde el borde son grasa
     intermuscular (entre músculos) y se descartan; opcionalmente se queda solo con el
     músculo principal (el "ojo")
 10. % de grasa intramuscular -> BMS -> número de calidad (1-5) -> categoría

Uso por línea de comandos:
  python marmoleo.py foto.jpg              -> imprime la categoría y guarda foto_resultado.png
  python marmoleo.py carpeta_con_fotos     -> procesa todas y genera resultados.csv
"""
from __future__ import annotations

import csv
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# --------------------------------------------------------------------------- parámetros ajustables
# Valores del algoritmo que se pueden optimizar sin tocar el código. Los valores de acá son
# los de fábrica; parametros.json (sección "marmoleo") los pisa si existe.
PARAMETROS_DEFECTO = {
    "carne_a_min": 12.0,          # a* mínimo para considerar un píxel como carne
    "carne_ab": 0.8,              # la carne debe cumplir a* > carne_ab · b* (descarta madera)
    "cierre_frac": 0.01,          # radio del cierre que tapa canales de grasa al borde (fracción de la foto)
    "erosion_borde_px": 5,        # cuánto se recorta el borde del músculo (px)
    "indice_k": 2.0,              # índice de grasa = L* − k·a*
    "otsu_sep_min": 30.0,         # separación mínima entre grupos para confiar en Otsu
    "carne_percentil": 20.0,      # percentil que se toma como referencia de "carne"
    "offset_sin_separacion": 36.0,  # umbral = referencia + esto cuando Otsu no separa
    "offset_minimo": 21.0,        # el umbral nunca queda más cerca de la carne que esto
    "brillo_saturacion": 250,     # un canal >= esto = posible brillo
    "brillo_croma": 12.0,         # ...y croma menor a esto
    "ancho_max_mm": 4.0,          # franjas más anchas = candidatas a grasa intermuscular
    "inter_largo_factor": 5.0,    # largo >= factor · ancho -> franja alargada (intermuscular)
    "inter_borde_factor": 0.6,    # fracción del ancho máximo para lo que entra desde el borde
    "inter_densidad_max": 0.35,   # si alrededor de la franja hay más grasa que esto, es marmoleo denso
}
P = dict(PARAMETROS_DEFECTO)


def configurar(valores: dict):
    """Cambia parámetros (solo claves conocidas)."""
    P.update({k: type(PARAMETROS_DEFECTO[k])(v) for k, v in valores.items() if k in PARAMETROS_DEFECTO})


def _cargar_parametros(seccion: str, destino_configurar):
    ruta = Path(__file__).with_name("parametros.json")
    try:
        destino_configurar(json.loads(ruta.read_text(encoding="utf-8")).get(seccion, {}))
    except (OSError, ValueError):
        pass


_cargar_parametros("marmoleo", configurar)

# --------------------------------------------------------------------------- escalas

# BMS (Beef Marbling Standard, Japón) según el % del área del músculo que es grasa
# intramuscular visible. PROVISORIO Y SIN CALIBRAR: no hay una tabla oficial que
# traduzca % de área a BMS (el BMS se asigna comparando con patrones fotográficos).
# Ajustar estos límites con bifes clasificados por un evaluador.
# (BMS, límite superior del % de grasa intramuscular)
BMS_LIMITES = [
    (1, 5.0), (2, 8.0), (3, 11.0), (4, 15.0), (5, 19.0), (6, 23.0),
    (7, 27.0), (8, 31.0), (9, 35.0), (10, 40.0), (11, 45.0), (12, float("inf")),
]

# Número de calidad por marmoleo según el estándar japonés (JMGA):
# BMS 1 -> 1, BMS 2 -> 2, BMS 3-4 -> 3, BMS 5-7 -> 4, BMS 8-12 -> 5.
# Ojo: en Japón la calidad final es la MENOR entre marmoleo, color y brillo de la carne,
# firmeza y textura, y color de la grasa. Acá solo se estima el marmoleo.
def calidad_por_bms(bms: int) -> int:
    return 1 if bms <= 1 else 2 if bms == 2 else 3 if bms <= 4 else 4 if bms <= 7 else 5


# La letra (A, B, C) es el rendimiento de la canal: sale de datos de la res entera
# (peso, área del ojo, espesor de costilla y de grasa subcutánea), no de una foto del bife.
LETRAS = ("A", "B", "C")

# Largo típico del músculo (lado mayor), para estimar la escala si no se midió con regla.
CORTES = {
    "bife_chorizo": {"nombre": "Bife de chorizo", "largo_tipico_cm": 18.0},
    "ojo_bife": {"nombre": "Ojo de bife", "largo_tipico_cm": 14.0},
}

EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Opciones:
    corte: str = "bife_chorizo"
    largo_cm: float | None = None        # largo real de la zona de carne (lado mayor), medido con regla
    ancho_max_mm: float | None = None    # None = el de parametros.json (franjas más anchas = intermuscular)
    solo_musculo_principal: bool = True  # descarta músculos secundarios separados por grasa
    letra: str | None = None             # 'A', 'B' o 'C' si se conoce el rendimiento de la canal
    lado_max: int = 1000                 # resolución de trabajo (lado mayor, en px)
    balance_blancos: bool = False
    suavizar: bool = True
    excluir_brillos: bool = True
    umbral: float | None = None          # None = automático (Otsu)
    sensibilidad: float = 0.0            # baja el umbral automático: + = cuenta más grasa
    recorte: tuple = (0.0, 1.0, 0.0, 1.0)  # zona a analizar: x0, x1, y0, y1 (fracción 0-1)


@dataclass
class Resultado:
    ok: bool = False
    mensaje: str = ""
    # categoría
    categoria: str = ""            # "A3", o "3" si no hay letra
    letra: str | None = None
    calidad: int = 0               # 1-5
    bms: int = 0                   # 1-12
    # marmoleo
    pct: float = 0.0               # % intramuscular (después del filtro)
    pct_bruto: float = 0.0         # % de toda la grasa blanca dentro del músculo (antes del filtro)
    px_excluida: int = 0           # grasa intermuscular descartada
    n_vetas: int = 0
    ancho_medio_mm: float = 0.0    # ancho medio de veta, ponderado por área
    ancho_max_veta_mm: float = 0.0 # veta intramuscular más ancha
    textura: str = ""
    distribucion: str = ""
    cv_distribucion: float = 0.0
    # escala y áreas
    mm_por_px: float = 0.0
    escala_estimada: bool = True
    area_cm2: float = 0.0
    px_musculo: int = 0
    px_grasa: int = 0
    px_brillo: int = 0
    umbral: float = 0.0
    umbral_auto: float = 0.0
    pasos: list = field(default_factory=list)  # [(título, imagen RGB, explicación)]
    indice: np.ndarray | None = None           # índice de grasa dentro del músculo (histograma)
    superposicion: np.ndarray | None = None    # imagen final RGB


# --------------------------------------------------------------------------- 1. carga

def cargar(origen) -> np.ndarray:
    """Abre una imagen (ruta, bytes o archivo) y la devuelve en BGR, el formato de OpenCV.
    exif_transpose gira la foto según cómo se sostuvo el celular."""
    if isinstance(origen, (bytes, bytearray)):
        origen = io.BytesIO(origen)
    im = ImageOps.exif_transpose(Image.open(origen)).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def redimensionar(img: np.ndarray, lado_max: int) -> np.ndarray:
    h, w = img.shape[:2]
    k = lado_max / max(h, w)
    if k >= 1:
        return img
    return cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- 2. color

def balance_blancos(img: np.ndarray) -> np.ndarray:
    """'White patch': lleva el percentil 99 de cada canal a blanco puro.
    Supone que en la foto hay algo blanco (grasa, plato, papel)."""
    f = img.astype(np.float32)
    ref = np.maximum(np.percentile(f.reshape(-1, 3), 99, axis=0), 1)
    return np.clip(f * (255.0 / ref), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- 4. CIELAB

def a_lab(img: np.ndarray):
    """CIELAB en unidades reales: L* 0-100 (luminosidad), a* (+rojo / -verde),
    b* (+amarillo / -azul). La carne tiene a* alto; la grasa, a* bajo y L* alto."""
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return lab[..., 0], lab[..., 1], lab[..., 2]


# --------------------------------------------------------------------------- 5. músculo

def mayor_componente(mask: np.ndarray):
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if n <= 1:
        return np.zeros(mask.shape, bool), 0
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return etiquetas == i, int(stats[i, cv2.CC_STAT_AREA])


def rellenar_agujeros(mask: np.ndarray) -> np.ndarray:
    """Rellena todo lo que queda encerrado por el contorno exterior (las vetas)."""
    m = mask.astype(np.uint8) * 255
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, contornos, -1, 255, thickness=cv2.FILLED)
    return out > 0


def segmentar_musculo(L, a, b, zona):
    """1) píxeles 'carne': rojos (a* > 12) y más rojos que amarillos (descarta madera);
    2) cierre morfológico grande (~2 % de la foto): tapa los canales de grasa que salen
       al borde, si no las vetas que llegan a la grasa de cobertura quedarían afuera;
    3) componente más grande; 4) rellenar agujeros para que las vetas queden dentro;
    5) erosionar el borde, donde la carne se mezcla con la grasa de cobertura."""
    carne = (a > P["carne_a_min"]) & (a > P["carne_ab"] * b) & (L > 10) & zona
    k = 2 * round(P["cierre_frac"] * max(L.shape)) + 1
    cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    carne_c = cv2.morphologyEx(carne.astype(np.uint8), cv2.MORPH_CLOSE, cierre) > 0
    comp, area = mayor_componente(carne_c & zona)
    if area < 0.03 * zona.sum():
        return carne, None
    musculo = rellenar_agujeros(comp)
    e = max(1, int(P["erosion_borde_px"]))
    musculo = cv2.erode(musculo.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))) > 0
    return carne, musculo


def largo_px(mask: np.ndarray) -> float:
    """Lado mayor del rectángulo mínimo que encierra la máscara."""
    contornos, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contornos, key=cv2.contourArea)
    (_, (w, h), _) = cv2.minAreaRect(c)
    return float(max(w, h, 1.0))


# --------------------------------------------------------------------------- 6. brillos

def detectar_brillos(img: np.ndarray, a, b) -> np.ndarray:
    """Reflejos: píxeles saturados (algún canal >= 250) y casi sin color.
    Se excluyen porque se verían blancos como la grasa."""
    saturado = img.max(axis=2) >= P["brillo_saturacion"]
    sin_color = np.hypot(a, b) < P["brillo_croma"]
    br = (saturado & sin_color).astype(np.uint8)
    return cv2.dilate(br, np.ones((3, 3), np.uint8)) > 0


# --------------------------------------------------------------------------- 7. umbral

def indice_grasa(L, a, k: float | None = None):
    """Cuanto más alto, más blanco y menos rojo: la grasa da valores altos."""
    return L - (P["indice_k"] if k is None else k) * a


def umbral_otsu(valores: np.ndarray) -> float:
    """Otsu: busca el corte que mejor separa el histograma en dos grupos.
    Si casi no hay grasa, Otsu partiría la carne en dos; en ese caso se usa un corte
    fijo por encima de la carne. Como referencia de 'carne' se usa el percentil 20
    (no la mediana), que sigue siendo carne aunque la grasa pase del 50 % (A5)."""
    v = np.clip(valores.astype(np.float64), -160, 130)
    hist, bordes = np.histogram(v, bins=290, range=(-160, 130))
    centros = (bordes[:-1] + bordes[1:]) / 2
    p = hist.astype(np.float64)
    w0 = np.cumsum(p)
    w1 = w0[-1] - w0
    s0 = np.cumsum(p * centros)
    m0 = s0 / np.maximum(w0, 1)
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    varianza = w0 * w1 * (m0 - m1) ** 2
    i = int(np.argmax(varianza[:-1]))
    t = float(bordes[i + 1])
    carne = float(np.percentile(v, P["carne_percentil"]))
    if m1[i] - m0[i] < P["otsu_sep_min"]:
        t = carne + P["offset_sin_separacion"]
    return max(t, carne + P["offset_minimo"])


# --------------------------------------------------------------------------- 8. ancho de vetas

def vetas(grasa: np.ndarray):
    """Separa la grasa en vetas (manchas conectadas) y mide el ancho de cada una.
    Ancho = diámetro del círculo más grande que entra en la veta, con la
    transformada de distancia (distancia de cada píxel de grasa a la carne)."""
    g = grasa.astype(np.uint8)
    n, etq, stats, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
    dist = cv2.distanceTransform(g, cv2.DIST_L2, 5)
    radio = np.zeros(n, np.float32)
    sel = g.ravel() > 0
    np.maximum.at(radio, etq.ravel()[sel], dist.ravel()[sel])
    ancho_px = np.maximum(2 * radio - 1, 1)
    ancho_px[0] = 0
    return etq, stats[:, cv2.CC_STAT_AREA].astype(np.int64), ancho_px


# --------------------------------------------------------------------------- 9. filtro intramuscular

def disco(diametro_px: float):
    d = max(3, int(round(diametro_px)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def grasa_intermuscular(grasa: np.ndarray, musculo: np.ndarray, ancho_max_px: float) -> np.ndarray:
    """Marca la grasa que NO es marmoleo, píxel a píxel (no veta entera):
    - Apertura morfológica con un círculo del ancho máximo: quedan solo las partes de la
      grasa donde entra ese círculo (las partes anchas). Las vetas finas desaparecen,
      aunque estén pegadas a una franja ancha.
    - Una parte ancha es grasa intermuscular si es alargada (largo >= 5 anchos) o si
      toca el borde del músculo. Si es ancha pero compacta, es un grumo de marmoleo
      grueso y se cuenta.
    - Para lo que entra desde el borde alcanza con una fracción del ancho máximo.
    - Una franja entre músculos está rodeada de magro. Si alrededor hay mucha grasa
      (marmoleo muy denso, tipo A4/A5), la zona ancha es marmoleo y se cuenta."""
    g = grasa.astype(np.uint8)
    h, w = grasa.shape
    borde = musculo & ~(cv2.erode(musculo.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    excluir = np.zeros(grasa.shape, bool)
    for diametro, solo_borde in ((ancho_max_px, False), (P["inter_borde_factor"] * ancho_max_px, True)):
        ancha = cv2.morphologyEx(g, cv2.MORPH_OPEN, disco(diametro))
        n, etq, stats, _ = cv2.connectedComponentsWithStats(ancha, connectivity=8)
        if n <= 1:
            continue
        toca = np.zeros(n, bool)
        toca[np.unique(etq[borde & (ancha > 0)])] = True
        largo = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        es_inter = toca if solo_borde else (toca | (largo >= P["inter_largo_factor"] * diametro))
        es_inter[0] = False
        # densidad de grasa en un anillo alrededor de cada candidata (recortando a su caja)
        r = int(round(diametro))
        for i in np.nonzero(es_inter)[0]:
            x, y, cw, ch = stats[i, :4]
            ya, yb, xa, xb = max(0, y - r), min(h, y + ch + r), max(0, x - r), min(w, x + cw + r)
            comp = etq[ya:yb, xa:xb] == i
            anillo = (cv2.dilate(comp.astype(np.uint8), disco(2 * r + 1)) > 0) & ~comp & musculo[ya:yb, xa:xb]
            if anillo.any() and grasa[ya:yb, xa:xb][anillo].mean() > P["inter_densidad_max"]:
                es_inter[i] = False
        excluir |= es_inter[etq]
    # recuperar el borde difuso de las franjas descartadas
    excluir = (cv2.dilate(excluir.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & grasa
    return excluir


# --------------------------------------------------------------------------- 10. categoría

def bms_por_pct(pct: float) -> int:
    for bms, limite in BMS_LIMITES:
        if pct < limite:
            return bms
    return 12


def medir_distribucion(grasa, musculo):
    """Coeficiente de variación del % de grasa en una grilla 3x3 sobre el músculo."""
    ys, xs = np.nonzero(musculo)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    total = musculo.sum()
    fr = []
    for i in range(3):
        for j in range(3):
            sl = (slice(y0 + (y1 - y0) * i // 3, y0 + (y1 - y0) * (i + 1) // 3),
                  slice(x0 + (x1 - x0) * j // 3, x0 + (x1 - x0) * (j + 1) // 3))
            m = musculo[sl]
            if m.sum() > total / 30:
                fr.append(grasa[sl][m].mean())
    f = np.array(fr)
    return float(f.std() / f.mean()) if len(f) and f.mean() > 0 else 0.0


# --------------------------------------------------------------------------- visualización

NARANJA = np.array([255, 140, 0], np.float32)
CIAN = np.array([0, 200, 255], np.float32)


def superponer(img, musculo_final, grasa, excluida, brillos):
    """Fuera del músculo: oscurecido. Grasa intramuscular: cian. Grasa intermuscular
    descartada: naranja. Brillos: magenta. Contorno del músculo analizado: amarillo."""
    out = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    out[~musculo_final] *= 0.35
    out[excluida] = out[excluida] * 0.25 + NARANJA * 0.75
    out[grasa] = out[grasa] * 0.25 + CIAN * 0.75
    out[brillos] = [255, 0, 255]
    interior = cv2.erode(musculo_final.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out[musculo_final & ~interior] = [255, 210, 63]
    return out.astype(np.uint8)


def mapa_anchos(etq, ancho_mm, mascara_grasa, tope_mm):
    """Cada veta pintada según su ancho (azul = fina, rojo = ancha)."""
    nivel = np.clip(ancho_mm / max(tope_mm, 1e-6), 0, 1) * 255
    colores = cv2.applyColorMap(nivel.astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0, ::-1]
    out = np.full(etq.shape + (3,), 25, np.uint8)
    out[mascara_grasa] = colores[etq[mascara_grasa]]
    return out


def gris(x, lo=None, hi=None):
    """Lleva un canal a 0-255 para poder mirarlo como imagen."""
    lo = np.percentile(x, 1) if lo is None else lo
    hi = np.percentile(x, 99) if hi is None else hi
    g = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2RGB)


def mascara(m):
    return cv2.cvtColor(m.astype(np.uint8) * 255, cv2.COLOR_GRAY2RGB)


# --------------------------------------------------------------------------- pipeline

def procesar(img_bgr: np.ndarray, op: Opciones | None = None) -> Resultado:
    op = op or Opciones()
    r = Resultado()
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    corte = CORTES.get(op.corte, CORTES["bife_chorizo"])

    img = redimensionar(img_bgr, op.lado_max)
    h, w = img.shape[:2]
    r.pasos.append(("1. Original redimensionada", rgb(img),
                    f"{w}×{h} px. Se lleva el lado mayor a {op.lado_max} px: procesa rápido y "
                    "todas las fotos quedan con resolución comparable."))

    if op.balance_blancos:
        img = balance_blancos(img)
        r.pasos.append(("2. Balance de blancos", rgb(img),
                        "Lo más claro de la foto se lleva a blanco neutro para compensar luz cálida o fría."))

    if op.suavizar:
        img = cv2.bilateralFilter(img, d=5, sigmaColor=30, sigmaSpace=5)
        r.pasos.append(("3. Suavizado bilateral", rgb(img),
                        "Quita el ruido del sensor pero respeta los bordes, así no se borran las vetas finas."))

    L, a, b = a_lab(img)
    r.pasos.append(("4a. Canal L* (luminosidad)", gris(L, 0, 100),
                    "La grasa es lo más claro. Pero un brillo o una zona muy iluminada también."))
    r.pasos.append(("4b. Canal a* (rojo)", gris(a, -5, 60),
                    "La carne se ve clara (muy roja); la grasa y el fondo, oscuros. Con este canal se encuentra el músculo."))

    x0, x1, y0, y1 = op.recorte
    zona = np.zeros((h, w), bool)
    zona[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
    if zona.sum() < 1000:
        r.mensaje = "La zona a analizar es demasiado chica. Ampliá los recortes."
        return r

    carne, musculo = segmentar_musculo(L, a, b, zona)
    r.pasos.append(("5a. Píxeles de carne", mascara(carne),
                    "Rojos y más rojos que amarillos (a* > 12 y a* > 0,8·b*). Las vetas quedan como agujeros negros."))
    if musculo is None:
        r.mensaje = ("No se encontró el músculo. Probá con otra foto (luz pareja, fondo que no sea rojo) "
                     "o limitá la zona a analizar alrededor del bife.")
        return r
    r.pasos.append(("5b. Músculo segmentado", mascara(musculo),
                    "La zona roja más grande, con los agujeros rellenos y el borde recortado 2 px. "
                    "La grasa de cobertura queda afuera porque toca el exterior."))

    # escala: mm por píxel, medida con regla o estimada con el largo típico del corte
    largo_cm = op.largo_cm if op.largo_cm and op.largo_cm > 0 else corte["largo_tipico_cm"]
    r.escala_estimada = not (op.largo_cm and op.largo_cm > 0)
    r.mm_por_px = largo_cm * 10.0 / largo_px(musculo)

    brillos = detectar_brillos(img, a, b) & musculo if op.excluir_brillos else np.zeros_like(musculo)
    r.px_brillo = int(brillos.sum())
    valido = musculo & ~brillos

    indice = indice_grasa(L, a)
    r.umbral_auto = umbral_otsu(indice[valido])
    r.umbral = r.umbral_auto - op.sensibilidad if op.umbral is None else float(op.umbral)
    grasa0 = valido & (indice > r.umbral)
    r.pct_bruto = 100.0 * grasa0.sum() / max(valido.sum(), 1)

    vis_indice = gris(indice, -60, 100)
    vis_indice[~musculo] //= 4
    r.pasos.append(("6. Índice de grasa  L* − 2·a*", vis_indice,
                    f"Blanco = graso, oscuro = carne. Umbral {'automático' if op.umbral is None else 'manual'}: "
                    f"{r.umbral:.0f}."))
    r.pasos.append(("7. Toda la grasa dentro del músculo", mascara(grasa0),
                    f"Píxeles por encima del umbral: {r.pct_bruto:.1f} % del músculo. Todavía incluye "
                    "grasa entre músculos, que no es marmoleo."))

    # 8. ancho de cada veta
    etq, areas, ancho_px = vetas(grasa0)
    ancho_mm = ancho_px * r.mm_por_px
    ancho_max = op.ancho_max_mm if op.ancho_max_mm and op.ancho_max_mm > 0 else P["ancho_max_mm"]
    r.pasos.append(("8. Ancho de cada veta", mapa_anchos(etq, ancho_mm, grasa0, ancho_max * 1.5),
                    f"Azul = fina, rojo = ancha (escala hasta {ancho_max * 1.5:.1f} mm). "
                    f"1 px = {r.mm_por_px:.2f} mm ({'estimado' if r.escala_estimada else 'medido'})."))

    # 9. filtro intramuscular: partes anchas y alargadas, o anchas que entran desde el borde
    excluida = grasa_intermuscular(grasa0, musculo, ancho_max / r.mm_por_px)

    musculo_final = valido & ~excluida
    if op.solo_musculo_principal and excluida.any():
        separador = cv2.dilate(excluida.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        principal, area = mayor_componente(valido & ~separador)
        # solo se separa si el músculo principal sigue siendo la mayor parte del corte
        if area >= 0.4 * musculo_final.sum():
            musculo_final = principal
    grasa = grasa0 & musculo_final
    excluida_vis = grasa0 & ~grasa          # todo lo descartado (intermuscular + otros músculos)
    r.px_excluida = int(excluida_vis.sum())
    r.pasos.append(("9. Filtro intramuscular", superponer(img, musculo, grasa, excluida_vis, np.zeros_like(musculo)),
                    f"Naranja = descartado: franjas de más de {ancho_max:g} mm de ancho que son alargadas "
                    "o entran desde el borde (grasa entre músculos)"
                    + (" y músculos secundarios." if op.solo_musculo_principal else ".")
                    + " Cian = marmoleo que se cuenta."))

    # 10. medidas y categoría
    r.px_musculo = int(musculo_final.sum())
    r.px_grasa = int(grasa.sum())
    if r.px_musculo < 500:
        r.mensaje = "Después del filtro quedó muy poco músculo. Subí el ancho máximo o desactivá 'solo músculo principal'."
        return r
    r.pct = 100.0 * r.px_grasa / r.px_musculo
    r.area_cm2 = r.px_musculo * (r.mm_por_px / 10.0) ** 2

    etq2, areas2, ancho2 = vetas(grasa)
    min_px = max(3, round(r.px_musculo * 4e-5))
    validas = np.nonzero(areas2 >= min_px)[0]
    validas = validas[validas > 0]
    r.n_vetas = int(len(validas))
    if len(validas):
        anchos = ancho2[validas] * r.mm_por_px
        r.ancho_medio_mm = float(np.average(anchos, weights=areas2[validas]))
        r.ancho_max_veta_mm = float(anchos.max())
    r.textura = ("—" if not r.n_vetas else "Finas" if r.ancho_medio_mm < 1.0
                 else "Medias" if r.ancho_medio_mm < 2.0 else "Gruesas")
    r.cv_distribucion = medir_distribucion(grasa, musculo_final)
    r.distribucion = ("—" if r.pct < 1 else "Pareja" if r.cv_distribucion < 0.35
                      else "Algo despareja" if r.cv_distribucion < 0.7 else "Concentrada")

    r.bms = bms_por_pct(r.pct)
    r.calidad = calidad_por_bms(r.bms)
    r.letra = op.letra.upper() if op.letra and op.letra.upper() in LETRAS else None
    r.categoria = f"{r.letra or ''}{r.calidad}"

    r.indice = indice[musculo_final]
    r.superposicion = superponer(img, musculo_final, grasa, excluida_vis, brillos & musculo)
    r.pasos.append(("10. Resultado", r.superposicion,
                    f"Marmoleo {r.pct:.1f} % → BMS {r.bms} → calidad {r.calidad}. Cian: intramuscular. "
                    "Naranja: descartado. Amarillo: músculo analizado."))
    r.ok = True
    return r


# --------------------------------------------------------------------------- imagen de ejemplo

def imagen_ejemplo(semilla: int = 7) -> np.ndarray:
    """Bife sintético (NO es una foto real) para probar sin tener una foto.
    Incluye marmoleo fino y una franja ancha de grasa intermuscular."""
    rng = np.random.default_rng(semilla)
    h, w = 680, 960
    madera = np.array((70, 120, 175), np.float32)  # BGR
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = madera.astype(np.uint8)
    for _ in range(80):
        y = int(rng.integers(0, h))
        fase = rng.uniform(0, 6)
        pts = np.array([[x, y + int(8 * np.sin(x / 90 + fase))] for x in range(0, w + 40, 40)], np.int32)
        cv2.polylines(img, [pts], False, tuple(int(c) for c in madera * rng.uniform(0.8, 0.95)), 1, cv2.LINE_AA)

    sombra = np.zeros((h, w), np.uint8)
    cv2.ellipse(sombra, (495, 365), (350, 225), 0, 0, 360, 255, -1)
    sombra = cv2.GaussianBlur(sombra, (0, 0), 15)
    img = (img * (1 - 0.35 * sombra[..., None] / 255.0)).astype(np.uint8)

    cv2.ellipse(img, (480, 340), (345, 222), 0, 0, 360, (205, 225, 240), -1, cv2.LINE_AA)  # grasa de cobertura

    musc = np.zeros((h, w), np.uint8)
    cv2.ellipse(musc, (488, 372), (300, 170), 0, 0, 360, 255, -1, cv2.LINE_AA)
    carne = np.full((h, w, 3), (42, 32, 150), np.float32) + rng.normal(0, 6, (h, w, 1))

    vetas_m = np.zeros((h, w), np.uint8)
    for _ in range(320):
        centro = (int(rng.uniform(190, 790)), int(rng.uniform(200, 550)))
        ejes = (int(rng.uniform(1, 4.5)), int(rng.uniform(1, 2.5)))
        cv2.ellipse(vetas_m, centro, ejes, float(rng.uniform(0, 180)), 0, 360, 255, -1)
    for _ in range(30):
        p = np.array([rng.uniform(200, 780), rng.uniform(210, 540)])
        pts = [p.copy()]
        for _ in range(4):
            p = p + rng.normal(0, 1, 2) * [30, 12]
            pts.append(p.copy())
        cv2.polylines(vetas_m, [np.array(pts, np.int32)], False, 255, int(rng.integers(1, 3)), cv2.LINE_AA)
    # grasa intermuscular: franja ancha (~5 mm) dentro del músculo
    cv2.polylines(vetas_m, [np.array([[740, 330], [690, 360], [650, 420], [640, 480]], np.int32)],
                  False, 255, 16, cv2.LINE_AA)
    v = cv2.GaussianBlur(vetas_m, (3, 3), 0)[..., None] / 255.0
    carne = carne * (1 - v) + np.array((210, 230, 242), np.float32) * v

    m = musc[..., None] / 255.0
    return np.clip(img * (1 - m) + carne * m, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- línea de comandos

def _fmt(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def main(args):
    if not args:
        print(__doc__)
        return 1
    rutas = []
    for a in args:
        p = Path(a)
        rutas += sorted(q for q in p.iterdir() if q.suffix.lower() in EXTENSIONES) if p.is_dir() else [p]
    filas = []
    for p in rutas:
        if p.stem.endswith("_resultado"):
            continue
        r = procesar(cargar(p))
        if not r.ok:
            print(f"{p.name}: {r.mensaje}")
            continue
        salida = p.with_name(p.stem + "_resultado.png")
        cv2.imwrite(str(salida), cv2.cvtColor(r.superposicion, cv2.COLOR_RGB2BGR))
        print(f"{p.name}: categoría {r.categoria} (BMS {r.bms}), marmoleo {_fmt(r.pct)} %, "
              f"{r.n_vetas} vetas, ancho medio {_fmt(r.ancho_medio_mm)} mm -> {salida.name}")
        filas.append([p.name, r.categoria, r.bms, _fmt(r.pct, 2), r.n_vetas, _fmt(r.ancho_medio_mm, 2),
                      r.textura, r.distribucion, _fmt(r.pct_bruto - r.pct, 2)])
    if len(rutas) > 1 and filas:
        destino = (Path(args[0]) if Path(args[0]).is_dir() else Path(args[0]).parent) / "resultados.csv"
        with open(destino, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.writer(f, delimiter=";")
            wr.writerow(["archivo", "categoria", "bms", "marmoleo_%", "vetas", "ancho_medio_mm",
                         "textura", "distribucion", "grasa_excluida_%"])
            wr.writerows(filas)
        print(f"Tabla guardada en {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
