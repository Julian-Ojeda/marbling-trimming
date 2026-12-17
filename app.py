"""App local de marmoleo. Ejecutar con:  python -m streamlit run app.py"""
import csv
import io
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import streamlit as st

import marmoleo as mm

ICONO = Path(__file__).with_name("public") / "marca" / "codewave-mark.png"
st.set_page_config(page_title="Medidor de marmoleo · CodeWave",
                   page_icon=str(ICONO) if ICONO.exists() else None, layout="wide")


def imagen(img, **kw):
    """st.image ocupando todo el ancho (el parámetro cambió entre versiones de Streamlit)."""
    try:
        st.image(img, width="stretch", **kw)
    except Exception:
        st.image(img, use_container_width=True, **kw)


def coma(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


@st.cache_data
def ejemplo():
    return mm.imagen_ejemplo()


# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header("1. Foto")
    fuente = st.radio("Origen", ["Subir archivo", "Sacar con la cámara", "Imagen de ejemplo"])
    archivo = None
    if fuente == "Subir archivo":
        archivo = st.file_uploader("Foto del bife", type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"])
    elif fuente == "Sacar con la cámara":
        archivo = st.camera_input("Foto del bife")

    st.header("2. Corte y categoría")
    corte = st.selectbox("Corte", list(mm.CORTES), format_func=lambda k: mm.CORTES[k]["nombre"])
    letra = st.selectbox("Rendimiento de la canal (letra)", ["Sin dato", "A", "B", "C"],
                         help="La letra sale de datos de la res entera, no de la foto del bife.")
    largo = st.number_input("Largo del músculo medido con regla (cm, 0 = sin medir)", 0.0, 60.0, 0.0, 0.5,
                            help="Lado más largo de la zona roja. Sirve para pasar píxeles a milímetros.")

    sens = st.slider("Sensibilidad", -20, 20, 0,
                     help="Más a la derecha cuenta más grasa. Usalo si las vetas finas no se marcan en cian.")

    st.header("3. Filtro intramuscular")
    ancho_max = st.number_input("Ancho máximo de veta (mm)", 0.5, 30.0, float(mm.P["ancho_max_mm"]), 0.5,
                                help="Las vetas más anchas se consideran grasa entre músculos y se descartan.")
    principal = st.checkbox("Solo el músculo principal", True)

    st.header("4. Preprocesamiento")
    bb = st.checkbox("Balance de blancos", False)
    suav = st.checkbox("Suavizar ruido (filtro bilateral)", True)
    brillos = st.checkbox("Excluir brillos", True)
    st.caption("Zona a analizar (si el bife no se detecta bien):")
    rx = st.slider("Horizontal (%)", 0, 100, (0, 100))
    ry = st.slider("Vertical (%)", 0, 100, (0, 100))
    auto = st.checkbox("Umbral automático (Otsu)", True)
    manual = st.slider("Umbral manual", -60, 100, 30, disabled=auto)

# ------------------------------------------------------------------ imagen
st.title("Medidor de marmoleo")

if archivo is not None:
    try:
        img = mm.cargar(archivo.getvalue())
        nombre = Path(archivo.name).stem if fuente == "Subir archivo" else "foto_camara"
    except Exception as e:
        st.error(f"No se pudo abrir la imagen ({e}). Si es HEIC, exportala como JPG.")
        st.stop()
else:
    img, nombre = ejemplo(), "ejemplo"
    st.info("Imagen de ejemplo generada por el programa (no es una foto real). "
            "Subí una foto o sacala con la cámara desde la barra lateral.")

op = mm.Opciones(corte=corte, letra=None if letra == "Sin dato" else letra,
                 largo_cm=largo or None, ancho_max_mm=ancho_max, solo_musculo_principal=principal,
                 balance_blancos=bb, suavizar=suav, excluir_brillos=brillos,
                 umbral=None if auto else float(manual), sensibilidad=float(sens),
                 recorte=(rx[0] / 100, rx[1] / 100, ry[0] / 100, ry[1] / 100))
r = mm.procesar(img, op)

if not r.ok:
    st.error(r.mensaje)
    cols = st.columns(3)
    for i, (titulo, im, texto) in enumerate(r.pasos):
        with cols[i % 3]:
            st.markdown(f"**{titulo}**")
            imagen(im)
            st.caption(texto)
    st.stop()

# ------------------------------------------------------------------ categoría
izq, der = st.columns([3, 2], gap="large")
with izq:
    imagen(r.superposicion)
    st.caption("Cian: marmoleo · Naranja: grasa entre músculos (descartada) · Amarillo: músculo analizado · "
               "Magenta: brillos")

with der:
    st.markdown(
        f"<div style='font-size:96px;font-weight:800;line-height:1;color:#0b4266'>{r.categoria}</div>",
        unsafe_allow_html=True)
    st.markdown(f"### BMS {r.bms} · calidad {r.calidad}")
    if not r.letra:
        st.caption("Sin letra de rendimiento: elegila en la barra lateral si la conocés.")
    st.caption("Límites de % por BMS provisorios (sin calibrar). La calidad japonesa completa también "
               "considera color de la carne, firmeza y color de la grasa.")

    with st.expander("Detalle de la medición"):
        a, b = st.columns(2)
        a.metric("Marmoleo intramuscular", f"{coma(r.pct)} %")
        b.metric("Grasa antes del filtro", f"{coma(r.pct_bruto)} %")
        a.metric("Vetas", r.n_vetas)
        b.metric("Ancho medio de veta", f"{coma(r.ancho_medio_mm)} mm")
        a.metric("Tamaño de vetas", r.textura)
        b.metric("Distribución", r.distribucion)
        st.caption(f"Área del músculo {coma(r.area_cm2, 0)} cm² · escala {coma(r.mm_por_px, 2)} mm/px "
                   f"({'estimada' if r.escala_estimada else 'medida'}) · umbral {coma(r.umbral, 0)}")
        fig, ax = plt.subplots(figsize=(6, 2.4))
        ax.hist(r.indice, bins=150, color="#8e1626")
        ax.axvline(r.umbral, color="#009cce", lw=2, label=f"umbral = {r.umbral:.0f}")
        ax.set_xlabel("Índice L* − 2·a*  (izq.: carne · der.: grasa)")
        ax.set_yscale("log")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ------------------------------------------------------------------ paso a paso
st.header("Paso a paso del procesamiento")
for i in range(0, len(r.pasos), 3):
    cols = st.columns(3)
    for col, (titulo, im, texto) in zip(cols, r.pasos[i:i + 3]):
        with col:
            st.markdown(f"**{titulo}**")
            imagen(im)
            st.caption(texto)

# ------------------------------------------------------------------ muestras
st.header("Muestras guardadas")
st.caption("Se guardan mientras esta pestaña esté abierta. Descargá el CSV para conservarlas.")
if "muestras" not in st.session_state:
    st.session_state.muestras = []

c1, c2, c3 = st.columns([3, 1, 1], vertical_alignment="bottom")
nombre_muestra = c1.text_input("Nombre de la muestra", value=nombre)
if c2.button("Guardar muestra", type="primary"):
    st.session_state.muestras.append({
        "Muestra": nombre_muestra, "Corte": mm.CORTES[corte]["nombre"], "Categoría": r.categoria,
        "BMS": r.bms, "Marmoleo %": round(r.pct, 2), "Vetas": r.n_vetas,
        "Ancho medio mm": round(r.ancho_medio_mm, 2), "Grasa descartada %": round(r.pct_bruto - r.pct, 2),
    })
ok, png = cv2.imencode(".png", cv2.cvtColor(r.superposicion, cv2.COLOR_RGB2BGR))
c3.download_button("Descargar imagen", png.tobytes(), f"{nombre_muestra}_resultado.png", "image/png")

if st.session_state.muestras:
    st.dataframe(st.session_state.muestras, hide_index=True)
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=list(st.session_state.muestras[0].keys()), delimiter=";")
    wr.writeheader()
    for fila in st.session_state.muestras:
        wr.writerow({k: (str(v).replace(".", ",") if isinstance(v, float) else v) for k, v in fila.items()})
    d1, d2 = st.columns([1, 4])
    d1.download_button("Descargar CSV", buf.getvalue().encode("utf-8-sig"), "muestras_marmoleo.csv", "text/csv")
    if d2.button("Borrar lista"):
        st.session_state.muestras = []
        st.rerun()
