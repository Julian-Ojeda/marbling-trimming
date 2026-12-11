# Fotos reales de referencia

Fotos con el valor real conocido, para medir el error del sistema y calibrarlo.
**Git las ignora:** quedan solo en esta compu y no se suben a GitHub.

## Trimming → `fotos_reales/trimming/`

Nombre: `trimming_<magro>_<grasa>_<número>.jpg`, con el CL que midió la planta (Anyl-Ray, FoodScan o laboratorio).

```
trimming_50_50_1.jpg
trimming_80_20_1.jpg
trimming_81_19_2.jpg      ← si el CL medido fue 81, poné 81, no la especificación
```

- Foto desde arriba, el bolo entero si se puede, sin film.
- Misma luz en todas las fotos.

## Marmoleo → `fotos_reales/marmoleo/`

Nombre: `bms<BMS>_<número>.jpg`, con el BMS (1–12) que le asignó el clasificador.
Si es ojo de bife, agregá `_ojo`; si no, se toma como bife de chorizo.

```
bms3_1.jpg
bms6_ojo_2.jpg
```

- El corte de frente, que ocupe la mayor parte de la foto.
- Mejor de 1000 px o más.

## Medir el error

```bash
python optimizacion/fotos_reales.py             # trimming y marmoleo
python optimizacion/fotos_reales.py trimming    # solo trimming
```

Formatos: JPG, PNG, WEBP, BMP o TIFF. Si sacás las fotos con iPhone en HEIC, configurá la
cámara en "Más compatible" o exportalas como JPG.
