# Marmoleo y trimming

Desarrollado por **CodeWave**, EBT de la UNAHUR.

Dos herramientas de análisis de imagen para carne vacuna:

- **Marmoleo:** estima la categoría de marmoleo (estilo japonés: BMS 1–12 → calidad 1–5, por
  ejemplo **A3**) a partir de una foto de bife de chorizo u ojo de bife. Aísla el músculo, mide
  el ancho de cada veta y descarta la grasa entre músculos (intermuscular).
- **Trimming:** estima la proporción magro/grasa de un bolo de recortes, su **CL** (chemical
  lean, por ejemplo 80/20), qué especificación comercial cumple y, con el peso del bolo,
  cuántos kg hay de magro y de grasa.

> **Estado:** prototipo.
> - Marmoleo: los límites de % por BMS son provisorios y hay que calibrarlos con bifes
>   clasificados por un evaluador. La letra (A/B/C) es el rendimiento de la canal: no sale de
>   la foto, se carga a mano.
> - Trimming: la foto solo ve la superficie del bolo. El paso de % visible a CL usa densidades
>   y contenido de grasa típicos (`DENSIDAD_*` y `LIPIDOS_*` en `trimming.py`), que hay que
>   calibrar con análisis de laboratorio (Soxhlet, NIR o rayos X).

## Estructura

| Archivo | Qué es |
|---|---|
| `marmoleo.py` | Procesamiento del bife (OpenCV + NumPy). Una función por paso. |
| `trimming.py` | Procesamiento del bolo de recortes. Reutiliza la carga y el color de `marmoleo.py`. |
| `parametros.json` | Umbrales y tamaños del algoritmo. Se pueden ajustar sin tocar el código. |
| `api/analizar.py`, `api/trimming.py` | Funciones serverless de Vercel: reciben la foto y devuelven JSON. |
| `web_comun.py` | Partes comunes de las dos funciones. |
| `public/` | Páginas web (`index.html` marmoleo, `trimming.html`) y estilo compartido. |
| `app.py` | Versión local de marmoleo con Streamlit (no corre en Vercel). |
| `servidor_local.py` | Levanta la versión web en tu compu, igual que en Vercel. |
| `optimizacion/` | Evaluador con casos sintéticos para comparar y optimizar parámetros. |

## Usarlo en tu compu

```bash
pip install -r requirements-app.txt

python servidor_local.py                      # web -> http://localhost:8000 (marmoleo) y /trimming.html
python -m streamlit run app.py                # versión Streamlit de marmoleo -> http://localhost:8501
python marmoleo.py carpeta_de_fotos           # procesa una carpeta y genera resultados.csv
python trimming.py carpeta_de_fotos --peso 27 # idem para recortes -> resultados_trimming.csv
```

## Publicarlo en Vercel

1. Subir este repo a GitHub.
2. En [vercel.com](https://vercel.com) → **Add New → Project** → importar el repo.
3. Framework: **Other**. No hace falta comando de build. Vercel lee `vercel.json` y `requirements.txt`.
4. **Deploy.**

Límites a tener en cuenta en Vercel:
- La página achica la foto a 1000 px antes de enviarla, porque Vercel acepta hasta 4,5 MB por pedido.
- El primer análisis después de un rato sin uso tarda unos segundos, porque la función tiene que arrancar.

## Optimización de parámetros

`optimizacion/evaluar.py` mide el error de un juego de parámetros contra casos sintéticos con la
respuesta conocida. Los casos varían la luz, el tinte, el ruido, el JPEG, los brillos, el color de
la grasa y el fondo. Hay dos conjuntos: **entrenamiento**, para buscar, y **validación**, para
comprobar que la mejora no sea solo para esos casos.

```bash
python optimizacion/evaluar.py                                  # parámetros actuales
python optimizacion/evaluar.py --set trimming.sombra_L=22       # probar un cambio
python optimizacion/evaluar.py --params candidato.json --conjunto validacion --detalle
```

Los casos sintéticos sirven para comparar configuraciones y encontrar errores, no reemplazan
fotos reales. Cuando haya fotos con datos de laboratorio, se agregan como otro conjunto.

Resultado de la primera optimización (error medio en puntos de %, antes → después):

| | Marmoleo entren. | Marmoleo valid. | Trimming entren. | Trimming valid. |
|---|---|---|---|---|
| Error medio | 4,93 → 1,25 | 1,85 → 1,14 | 11,51 → 7,95 | 6,35 → 4,80 |

Antes de aceptar un cambio también hay que mirar casos que el puntaje no cubre. Por ejemplo,
subir `ancho_max_mm` a 6 bajaba el error, pero dejaba de excluir la grasa entre músculos. Para eso se
agregó `inter_densidad_max`: una franja ancha rodeada de magro se excluye, y una zona ancha
rodeada de más grasa (marmoleo denso) se cuenta.

Las fotos reales encuentran problemas que las sintéticas no muestran. El optimizador bajó
`carne_ab` a 0,7 sin ganar precisión, y con ese valor una tabla de madera (a\*/b\* ≈ 0,71) pasaba
por carne. Se volvió a 0,8.

## Calibración (pendiente)

Las fotos reales con valor conocido van en `fotos_reales/` (el nombre y el formato están en
`fotos_reales/LEEME.md`). Git las ignora. `python optimizacion/fotos_reales.py` mide el error.

- **Marmoleo:** los límites están en `BMS_LIMITES` dentro de `marmoleo.py`. Hay que fotografiar
  entre 50 y 100 bifes con la misma luz, anotar el BMS que les asigna un evaluador y ajustar los
  límites. Según la bibliografía, sumar la gruesura de las vetas (ancho medio, veta mayor) al %
  mejora mucho la predicción; por eso el sistema mide el ancho de cada veta.
- **Trimming:** hay que fotografiar bolos que después vayan a laboratorio y ajustar `LIPIDOS_GRASA`
  y `LIPIDOS_MAGRO` (o una recta % visible → CL) hasta que el CL estimado coincida con el medido.
