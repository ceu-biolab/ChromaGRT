# Ablaciones de ChromaGRT en CC

La matriz usa las 37.627 observaciones de RepoRT RP sin SMRT y los diez folds
CC de `article-v1`. Para el fold externo `k`, se valida en `(k+1) mod 10` y
se entrena en los otros ocho folds. La unidad de partición es el `cc_id` de la
curación. La auditoría comprueba las claves de cada observación y contrasta el
agrupamiento con las firmas de los metadatos y gradientes originales de RepoRT.

El artículo dice que dos exploraciones sobre los propios folds externos de CC
informaron el diseño de *condition-shift*. La evaluación de esta matriz sobre
esos folds es **retrospectiva**. Reordenar los folds del mismo corpus conserva
esa dependencia. Para una evaluación futura, fija las variantes y el
presupuesto antes de abrir el conjunto externo y usa una colección de
condiciones verdaderamente independiente del desarrollo.

## Matriz

Salvo donde se indica lo contrario, la referencia es `standard`. Todos los
modelos comparten el grafo molecular, los datos, AdamW, el calendario
ReduceLROnPlateau, el límite de 250 épocas, la parada a 30 épocas y la selección
del checkpoint por MAE de validación. Se conserva la semilla 42 del artículo y
se añaden 43 y 44 para estimar la variación entre entrenamientos.

| Variante | Cambio y contraste |
|---|---|
| `standard` | Estandarización ajustada con una fila por condición de entrenamiento, Tanaka, nodo global y FiLM. Referencia completa. |
| `deterministic` | Solo normalización determinista. Frente a `standard`, aísla el cambio de preprocesamiento, incluida la binarización de los eluyentes. |
| `tanaka_mask` | Solo máscara Tanaka al 50 %. Frente a `standard`, aísla el efecto de la máscara con estandarización. |
| `condition_shift` | Normalización determinista y máscara al 50 %. Frente a `standard`, mide el efecto conjunto. Frente a `deterministic` o `tanaka_mask`, mide el efecto de añadir el otro cambio. |
| `no_composition`, `no_static`, `no_gradient` | Retiran, respectivamente, composición, variables físicas/operativas o gradiente, con las mismas definiciones usadas en las ablaciones aleatorias. |
| `no_molecular_descriptors` | Retira masa monoisotópica y logP del vector de entrada. |
| `no_tanaka` | Retira los seis valores Tanaka y sus seis indicadores en entrenamiento, validación e inferencia. |
| `deterministic_no_tanaka` | Retira Tanaka con normalización determinista. Se compara con `deterministic` y `condition_shift` para distinguir retirada permanente de enmascaramiento. |
| `column_onehot` | Sustituye Tanaka por identidad categórica. Frente a `standard`, contrasta ambos tipos de información. Frente a `no_tanaka`, mide el aporte de la identidad por sí sola. |
| `global_node_only` | Elimina FiLM conservando todos los metadatos a través del nodo cromatográfico y la atención. Reutiliza la variante existente y conserva el promedio de los estados atómicos antes de la regresión. |
| `film_only` | Elimina el nodo global y conserva la modulación de la representación molecular agregada mediante FiLM. |
| `graphormer_shared` | Restringe las entradas cromatográficas al subconjunto compartido con el comparador y conserva el grafo, los descriptores moleculares y la arquitectura de ChromaGRT. |
| `condition_shift_no_film` | Frente a `condition_shift`, retira FiLM. El nodo global recibe todos los metadatos, con normalización determinista y máscara Tanaka al 50 %. |
| `condition_shift_graphormer_shared` | Frente a `condition_shift`, limita los metadatos cromatográficos al subconjunto compartido. Usa FiLM, normalización determinista y máscara al 50 % sobre los seis valores Tanaka. |

Los dos cambios de *condition-shift* forman cuatro configuraciones únicas.
El dropout global permanece en 0,05. La máscara elige cada observación de
entrenamiento independientemente y sustituye los seis valores por el token
de ausencia que corresponde a un cero sin escalar. En `tanaka_mask`, el
token es `(0 - media_train) / desviación_train` por descriptor. En
`condition_shift` es cero. Cuando el vector incluye los seis indicadores
de ausencia, la máscara también los pone a uno. En
`condition_shift_graphormer_shared` solo pone a cero los valores Tanaka.
Por tanto, su contraste incluye el efecto de retirar los indicadores de
ausencia junto con los demás cambios de representación. La máscara se apaga
en validación y test.

La matriz conserva las posiciones USP publicadas. Cuando un código solo
aparece fuera del entrenamiento del fold, la nueva evaluación lo asigna a la
posición desconocida. La imputación, el escalado y el vocabulario de columnas
usan exclusivamente el entrenamiento.

La identidad de columna es el nombre comercial en `column.name` de RepoRT,
normalizado por Unicode NFKC, mayúsculas/minúsculas y espacios. No incluye
dimensiones, temperatura, eluyentes, gradiente, `dir_id` ni `cc_id`.
El vocabulario se construye con el entrenamiento de cada fold. Los nombres
nuevos y los ausentes activan la misma categoría desconocida en el modelo.
Las tablas distinguen `seen`, `unseen` y `unrecorded`. La comparación refleja
generalización a nombres de producto, que pueden agrupar dimensiones distintas
de una misma columna. El modelo completo tiene 3.624.529 parámetros. Quitar
FiLM resta 131.584, y quitar el nodo global resta 65.800. La dimensión del
one-hot y el número de parámetros asociado dependen del fold.

`graphormer_shared` conserva USP (agrupando códigos fuera del vocabulario del
comparador), propiedades físicas y pH, el disolvente principal de cada
eluyente entre agua, metanol y acetonitrilo, presencia de los 15 aditivos
comunes, seis valores Tanaka, el porcentaje inicial y hasta tres puntos
tiempo–composición que selecciona el constructor de Graphormer-RT a partir
de las inflexiones. Se excluyen el tiempo inicial, el caudal por punto,
los puntos que descarta el constructor y los indicadores Tanaka. El
fabricante, el tamaño de poro y los descriptores HSM de Graphormer-RT carecen
de contraparte en el vector completo de ChromaGRT. El contraste mide el
aporte de las entradas adicionales de ChromaGRT sobre la información en
común. Las diferencias entre arquitecturas y objetivos se interpretan en la
comparación externa con Graphormer-RT.

## Ejecución

Desde la raíz, en el entorno `chromagrt`. Usa una reconstrucción con las
ausencias físicas originales, como `data_final` en este espacio. El plan
funciona con el manifiesto versionado. La auditoría rechaza copias que ya
contienen imputación global. Para reconstruir los insumos en otro equipo,
sigue el procedimiento de RepoRT del README principal y usa esa raíz.

```bash
DATA_ROOT=data_final
RUN_ROOT=logs/cc_ablations
python -m experiments.cc_ablations.run --phase plan
python -m experiments.cc_ablations.run --data-root "$DATA_ROOT" --phase verify

# Piloto de una época con el fold completo en un directorio propio.
python -m experiments.cc_ablations.run --data-root "$DATA_ROOT" \
  --results logs/cc_pilot --variants standard --folds 1 --seeds 42 --max-epochs 1

# Ajustar y congelar checkpoints. Esta fase puede ejecutarse sin el archivo de test.
python -m experiments.cc_ablations.run --data-root "$DATA_ROOT" --results "$RUN_ROOT" --phase fit
python -m experiments.cc_ablations.run --data-root "$DATA_ROOT" --results "$RUN_ROOT" --phase test

python -m experiments.cc_ablations.aggregate --results "$RUN_ROOT" --output "$RUN_ROOT/tables"
```

Usa `--variants`, `--folds` y `--seeds` para seleccionar trabajos. Repite el
mismo comando para recuperar el último checkpoint completo u omitir trabajos
ya terminados. `--phase all` ejecuta ambas fases. Para una prueba funcional se
pueden combinar `--max-epochs 1` y `--smoke-rows-per-condition 2` en otra raíz.
Para una versión independiente, `--asset-dir`, `--manifest`, `--condition-map`
y las rutas de metadatos brutos permiten aplicar la misma regla a datos
nuevos y predefinidos.

Cada carpeta de variante, semilla y fold guarda `run.json` con ajustes, hashes
de entradas e implementación y versiones del entorno. `fit.json` incluye el
vector efectivo, el vocabulario, el mejor MAE interno, los parámetros y el
tiempo. Se conservan el mejor checkpoint, el último, el preprocesamiento,
el registro de Lightning, `predictions.tsv` y `metrics.json`.

## Tablas y referencia Graphormer-RT

Las tablas incluyen resultados por fold, semilla, condición y disponibilidad
de la columna, y los contrastes predefinidos de `matrix.py`. El MAE y el MRE
globales ponderan por observación. El RMSE global se calcula a partir de todos
los errores cuadrados. Se conserva la desviación por fold ponderada del
artículo. Se reportan aparte la desviación muestral entre semillas de los
MAE globales y la desviación muestral entre condiciones de los MAE por
condición promediados entre semillas. El delta emparejado es el error
absoluto del candidato menos el de su referencia sobre la misma observación
y semilla. Un delta positivo indica mayor error. Usa `--allow-partial` para
inspeccionar resultados incompletos, con los folds evaluados indicados en
cada tabla.

Los últimos tiempos del gradiente no han sido validados como duraciones
totales de los métodos. Cuatro condiciones tienen algún RT posterior a
ese punto. Cuando se disponga de duraciones verificadas, pásalas mediante
`--method-durations` al ejecutor y, si se usa Graphormer-RT, al agregador.
El TSV puede cubrir parte de las condiciones y debe contener `cc_id` y
`duration_seconds`. Se promedia `100 × |predicción - RT| / duración` por
observación con duración y se reporta la cobertura.

El archivo histórico corregido de Graphormer-RT conserva los mismos folds CC
y predicciones de validación y test. Se verifican las observaciones, los RT y
el presupuesto del checkpoint. Su semilla histórica es 23 y su criterio
interno es MSE, con calendario y arquitectura propios. Sus tablas conservan
esa procedencia. Con una batería nueva de presupuesto completo se pueden
obtener deltas externos emparejados por observación contra la referencia
fija. Las desviaciones entre semillas de ChromaGRT se calculan con sus
propias variantes.

```bash
# Añade --results "$RUN_ROOT" para calcular los deltas con resultados completos.
python -m experiments.cc_ablations.aggregate --data-root "$DATA_ROOT" \
  --graphormer-results logs/benchmarks/graphormer_rt_cc_corrected_20260923_033253 \
  --output logs/cc_graphormer_reference

# Reentrenar en el entorno de Graphormer-RT, con los mismos manifiestos.
SCENARIO="$(realpath "$DATA_ROOT/benchmarks/article-v1/cc")"
# Genera graphormer_rt_fold_data si todavía no existe.
python -m src.benchmarks.graphormer_rt.data.build_fold_specific_metadata --asset-dir "$SCENARIO"
GRAPHORMER_RT_SEED=42 bash src/benchmarks/graphormer_rt/scripts/run_graphormer_rt_kfold_fold_imputed.sh "$SCENARIO"
```

El lanzador de Graphormer-RT acepta `GRAPHORMER_RT_CONDA_ENV` para indicar el
entorno e `GRAPHORMER_RT_EVAL_AFTER_TRAIN=0` para separar el ajuste.
Para evaluar después, en el entorno de Graphormer-RT, repite este ejemplo
para cada fold y conserva los directorios `eval_valid` y `eval_test`.

```bash
FOLD=fold_0
GRAPH_RUN_ROOT=/ruta/a/graphormer_resultados
for split in valid test; do
  python -m src.benchmarks.graphormer_rt.evaluate_report_rp \
    --checkpoint "$GRAPH_RUN_ROOT/$FOLD/checkpoint_best.pt" --seed 42 --split "$split" \
    --manifest "$SCENARIO/graphormer_rt_manifests/${FOLD}_graphormer_rt_manifest.csv" \
    --data-dir "$SCENARIO/graphormer_rt_fold_data/$FOLD" \
    --output-dir "$GRAPH_RUN_ROOT/$FOLD/eval_$split"
done
```

La batería ampliada requiere **480 entrenamientos** (16 variantes × 10 folds ×
3 semillas), o **160** con una semilla. Las dos variantes adicionales requieren
20 entrenamientos con una semilla. El lanzador puede reanudar los trabajos
compatibles de la matriz original desde el mismo directorio de resultados. Los
deltas de las dos variantes adicionales requieren las predicciones de
`condition_shift` para los mismos folds y semillas.

```bash
python -m experiments.cc_ablations.run \
  --data-root data_final --results logs/cc_ablations --seeds 42 \
  --variants condition_shift_no_film condition_shift_graphormer_shared --phase all
```

El piloto histórico de la matriz original
con `standard`, fold 1, semilla 42, y los conjuntos completos de ajuste y
validación tardó 47,7 s por época en una RTX 6000 Ada. Ese ritmo equivale a
unas 1.590 horas de GPU si los 480 trabajos llegan a 250 épocas. Como
orientación, las medianas de épocas de los diez trabajos históricos de
`standard` y `condition_shift` fueron 76,5 y 108,5, que a ese ritmo darían unas
485–690 horas si la matriz termina en ese intervalo de épocas.
