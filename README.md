# Medidor de marmoleo

Estima la categoría de marmoleo (estilo japonés: BMS 1–12 → calidad 1–5, por ejemplo **A3**)
a partir de una foto de bife de chorizo u ojo de bife.

Pasos del procesamiento: aísla el músculo, mide el ancho de cada veta y descarta la grasa entre
músculos (intermuscular). Con el % de grasa intramuscular que queda, calcula la categoría.

> **Estado:** prototipo. Los límites de % por BMS son provisorios y hay que calibrarlos con bifes
> clasificados por un evaluador. La letra (A/B/C) es el rendimiento de la canal: no sale de la
> foto, se carga a mano.

## Estructura

| Archivo | Qué es |
|---|---|
| `marmoleo.py` | Todo el procesamiento de imagen (OpenCV + NumPy). Una función por paso. |
| `api/analizar.py` | Función serverless de Vercel: recibe la foto y devuelve la categoría en JSON. |
| `public/index.html` | Página web: sacar o subir la foto y ver el resultado y el paso a paso. |
| `app.py` | Versión local con Streamlit (no corre en Vercel). |
| `servidor_local.py` | Levanta la versión web en tu compu, igual que en Vercel. |

## Usarlo en tu compu

```bash
pip install -r requirements-app.txt

python servidor_local.py              # versión web  -> http://localhost:8000
python -m streamlit run app.py        # versión Streamlit -> http://localhost:8501
python marmoleo.py carpeta_de_fotos   # procesa una carpeta y genera resultados.csv
```

## Publicarlo en Vercel

1. Subir este repo a GitHub.
2. En [vercel.com](https://vercel.com) → **Add New → Project** → importar el repo.
3. Framework: **Other**. No hace falta comando de build. Vercel lee `vercel.json` y `requirements.txt`.
4. **Deploy.**

Límites a tener en cuenta en Vercel:
- La página achica la foto a 1000 px antes de enviarla, porque Vercel acepta hasta 4,5 MB por pedido.
- El primer análisis después de un rato sin uso tarda unos segundos, porque la función tiene que arrancar.

## Calibración (pendiente)

Los límites están en `BMS_LIMITES` dentro de `marmoleo.py`. Para calibrarlos:

1. Fotografiar entre 50 y 100 bifes con la misma luz.
2. Anotar el BMS que le asigna un evaluador a cada uno.
3. Ajustar los límites para que coincidan.

Según la bibliografía, sumar la gruesura de las vetas (ancho medio, veta mayor) además del %
mejora mucho la predicción. Por eso el sistema mide el ancho de cada veta.
