# Evaluación externa de ChromaGRT después de RepoRT 0392

La prueba usa exclusivamente las particiones de entrenamiento y validación del
**fold CC 0** de `article-v1`. Son 25.553 observaciones de 137 condiciones para
entrenar y 3.175 de 13 condiciones para validar. El fold 0 es el primero del
manifiesto. Se entrena una instancia de ChromaGRT estándar, una de
`condition_shift` y una de Graphormer-RT. Las semillas originales son 42 para
ChromaGRT y 23 para Graphormer-RT. Los ejecutores originales conservan el
optimizador, calendario, parada y selección por validación de cada modelo.

## Procedencia y exclusiones

La entrada es la versión curada `curated_tanaka_20261007` de
`/home/abraham/projects/TFG_Yixi_report_all_rp`. Se contrastan el identificador
molecular, su directorio en la tabla RT original del fork, el manifiesto de
cohortes y el mapa de grupos. Se auditan además los registros previos a los
promedios para detectar grupos que mezclen ambos lados del corte. Se conservan
la deduplicación y el filtrado ya ejecutados por el fork. Las tablas incluyen
los registros recuperables anteriores al filtro de elución, con los criterios
de compatibilidad fijados durante la importación.

El audit compara gradientes tiempo–composición–caudal, composición de los
eluyentes, características físicas y nombres de columna normalizados con
todas las condiciones originales del artículo. Un campo físico ausente en
un posible equivalente deja la equivalencia abierta. Los candidatos ambiguos
entre grupos se apartan antes de calcular errores. El gradiente de `0437` se
reconstruyó usando evidencia de otro estudio y el fork lo documenta como
pendiente de confirmación en el estudio de origen. Se conserva en los
artefactos de trazabilidad y queda como incierto.

Se conserva el esquema de entradas original. Los tiempos de gradiente
preprocesados se comprueban en segundos y se convierten a minutos para
Graphormer-RT. Los RT se guardan en segundos y viajan en minutos en su CSV.
Se mantienen caudal en mL/min, longitud y diámetro interno en mm y tamaño
de partícula en µm. Los valores Tanaka y sus seis indicadores se verifican
contra el registro curado. Graphormer-RT recibe los valores medidos o el cero
de ausencia según su esquema original. Sus otros descriptores de columna se
resuelven con la tabla de referencia del proyecto. Los metadatos adicionales
del fork, incluidos el programa original, los registros documentales y las
estimaciones temporales derivadas de la distribución del RT, quedan como
información auxiliar. Las transformaciones ajustables usan el entrenamiento
original y el backend conserva las constantes deterministas.

El corte está documentado en el artículo y coincide con los identificadores
máximos del manifiesto original. Se reutilizan los tres checkpoints del fold 0
seleccionados por validación. Para ChromaGRT se comprueban hashes y configuración
del ajuste. Para Graphormer-RT se comprueba la configuración guardada y se
registra la confirmación del usuario sobre las particiones y el preprocesamiento.
El artículo ya
describe una revisión manual de calidad de directorios posteriores al corte,
incluidos `0437`, `0434` y `0435`. La prueba aporta condiciones excluidas del
entrenamiento original. La ausencia de cualquier inspección exploratoria
adicional fuera de los registros consultados sigue sin poder demostrarse.

## Ejecución

Desde la raíz, con el entorno `chromagrt` activado y el entorno de Graphormer-RT
`Yixi_tfg_graphortmer_oficial` disponible. Los artefactos ya preparados están en
`logs/independent_cc_assets_v1`. Para reconstruirlos, elige una ruta de salida
nueva y usa el mismo comando de preparación.

```bash
conda activate chromagrt
# Solo para reconstruir los artefactos en un directorio nuevo
python -m experiments.independent_cc.prepare --output logs/independent_cc_assets_rebuilt

ASSETS=logs/independent_cc_assets_v1
RESULTS=logs/independent_cc_results
python -m experiments.independent_cc.run reuse --assets "$ASSETS" --results "$RESULTS" \
  --graph-checkpoint logs/benchmarks/graphormer_rt_cc_corrected_20260923_033253/fold_0/checkpoint_best.pt
python -m experiments.independent_cc.run infer --assets "$ASSETS" --results "$RESULTS"
python -m experiments.independent_cc.run aggregate --assets "$ASSETS" --results "$RESULTS"
```

`reuse` registra el protocolo y copia los checkpoints con sus hashes. `fit`
queda disponible para volver a ajustar los modelos en otro directorio de
resultados. `infer` comprueba el protocolo
y los artefactos de entrenamiento. `aggregate` exige que los tres modelos
tengan predicciones para las mismas observaciones y genera MAE, RMSE, MRE,
MAE con igual peso por condición, deltas, victorias por condición y resultados
según solapamiento molecular. Los deltas se calculan como candidato menos
referencia. La sensibilidad compara `retained_matched` e `including_early` en
las mismas condiciones. El fichero `global.tsv` incluye la fracción de
observaciones de la condición mayor para valorar su peso.

La instantánea actual contiene **6.977 observaciones retenidas de 38 condiciones
y 40 directorios** en la evaluación principal. De ellas, 3.990 corresponden a
moléculas vistas en entrenamiento y 2.987 a moléculas nuevas. La condición más
grande aporta 1.326 observaciones, aproximadamente el 19 %. Hay 969 registros
de elución temprana compatibles en 12 condiciones y 13 directorios, sin
coincidencias confirmadas para la cohorte auxiliar y 1.953 observaciones de
`0437` apartadas por incertidumbre. La tabla `directories.tsv` recoge el
recuento por directorio y `protocol.json` fija rutas, revisiones y hashes.
