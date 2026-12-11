"""
Casos sintéticos con la respuesta conocida, para evaluar y optimizar parámetros.

No reemplazan fotos reales: sirven para comparar configuraciones entre sí y detectar
errores del algoritmo. Cuando haya fotos con datos de laboratorio, se agregan como
otro conjunto de casos y el mismo evaluador las usa.
"""
from __future__ import annotations

import cv2
import numpy as np

from trimming import imagen_ejemplo_trimming

GRASA_BLANCA = (205, 225, 240)    # BGR
GRASA_AMARILLA = (150, 210, 235)  # grasa de animales a pasto
FONDOS = {
    "acero": (178, 172, 166),
    "cinta_azul": (165, 105, 35),
    "bandeja_blanca": (236, 238, 240),
    "mesa_oscura": (45, 45, 50),
}


def variar(img: np.ndarray, rng) -> np.ndarray:
    """Simula condiciones de foto: luz más fuerte o débil, tinte cálido o frío, ruido y JPEG."""
    f = img.astype(np.float32) * rng.uniform(0.8, 1.15)
    f *= np.array([rng.uniform(0.92, 1.06), 1.0, rng.uniform(0.94, 1.08)], np.float32)
    f += rng.normal(0, rng.uniform(0, 5), f.shape).astype(np.float32)
    img = np.clip(f, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


NIVELES = {  # (líneas de veta, puntos de grasa) por nivel de marmoleo
    "bajo": ((0, 15), (50, 300)),
    "medio": ((30, 120), (300, 900)),
    "alto": ((150, 280), (1200, 2600)),
    "muy_alto": ((300, 450), (3000, 5000)),
}


def bife(semilla: int):
    """Bife de chorizo sintético. Devuelve (imagen BGR, % intramuscular real, descripción)."""
    rng = np.random.default_rng(semilla)
    nivel = str(rng.choice(list(NIVELES)))
    (l0, l1), (p0, p1) = NIVELES[nivel]
    franja = bool(rng.random() < 0.5)
    brillos = bool(rng.random() < 0.4)
    color_grasa = GRASA_AMARILLA if rng.random() < 0.4 else GRASA_BLANCA

    h, w = 680, 960
    img = np.full((h, w, 3), (70, 120, 175), np.uint8)
    cv2.ellipse(img, (480, 340), (345, 222), 0, 0, 360, color_grasa, -1, cv2.LINE_AA)
    musc = np.zeros((h, w), np.uint8)
    cv2.ellipse(musc, (488, 372), (300, 170), 0, 0, 360, 255, -1)
    base = np.array((45, 40, 160), np.float32) * rng.uniform(0.75, 1.1, 3).astype(np.float32)
    carne = base + rng.normal(0, 6, (h, w, 1)).astype(np.float32)

    v = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(l0, l1 + 1))):
        p = np.array([rng.uniform(170, 800), rng.uniform(190, 560)])
        pts, ang = [p.copy()], rng.uniform(0, np.pi)
        for _ in range(6):
            ang += rng.normal(0, .5)
            p = p + 18 * np.array([np.cos(ang), np.sin(ang)])
            pts.append(p.copy())
        cv2.polylines(v, [np.array(pts, np.int32)], False, 255, int(rng.integers(1, 4)), cv2.LINE_AA)
    for _ in range(int(rng.integers(p0, p1 + 1))):
        cv2.ellipse(v, (int(rng.uniform(180, 800)), int(rng.uniform(195, 555))),
                    (int(rng.uniform(1, 5)), int(rng.uniform(1, 3))), float(rng.uniform(0, 180)), 0, 360, 255, -1)
    franja_m = np.zeros((h, w), np.uint8)
    if franja:
        pts = np.array([[740, 330], [690, 360], [650, 420], [640, 480]], np.int32) + rng.integers(-40, 40, 2)
        cv2.polylines(v, [pts], False, 255, int(rng.integers(16, 26)), cv2.LINE_AA)
        cv2.polylines(franja_m, [pts], False, 255, 30)
    vm = cv2.GaussianBlur(v, (3, 3), 0)
    f = vm[..., None] / 255.0
    carne = carne * (1 - f) + np.array(color_grasa, np.float32) * f
    m = musc > 0
    img[m] = np.clip(carne[m], 0, 255).astype(np.uint8)

    brillo_m = np.zeros((h, w), np.uint8)
    if brillos:
        for _ in range(int(rng.integers(3, 9))):
            cv2.ellipse(brillo_m, (int(rng.uniform(250, 720)), int(rng.uniform(250, 500))),
                        (int(rng.integers(4, 12)), int(rng.integers(2, 6))), float(rng.uniform(0, 180)), 0, 360, 255, -1)
        img[brillo_m > 0] = 255

    valido = m & (franja_m == 0) & (cv2.dilate(brillo_m, np.ones((5, 5), np.uint8)) == 0)
    real = 100.0 * ((vm > 127) & valido).sum() / valido.sum()
    desc = f"{nivel}, {'con' if franja else 'sin'} franja, {'con' if brillos else 'sin'} brillos, grasa {'amarilla' if color_grasa == GRASA_AMARILLA else 'blanca'}"
    return variar(img, rng), real, desc


def bolo(semilla: int):
    """Bolo de recortes sintético. Devuelve (imagen BGR, % de grasa real en superficie, descripción)."""
    rng = np.random.default_rng(semilla)
    fondo = str(rng.choice(list(FONDOS) + ["lleno"]))
    n_piezas = 140 if fondo == "lleno" else int(rng.integers(20, 50))
    prob_grasa = float(rng.uniform(0.1, 0.55))
    img, real = imagen_ejemplo_trimming(semilla=semilla + 7, devolver_verdad=True,
                                        fondo=FONDOS.get(fondo, FONDOS["acero"]),
                                        n_piezas=n_piezas, prob_grasa=prob_grasa)
    return variar(img, rng), real, f"fondo {fondo}, {n_piezas} piezas"
