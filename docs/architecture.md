# Arquitectura

Este documento describe cómo está armado el código: qué módulo implementa cada capa, qué
contratos las unen y qué hay que tocar para cambiar una pieza. El porqué de cada decisión
está en [PLAN.md](PLAN.md); los resultados y cómo correrlo, en el [README](../README.md).

## Capas y módulos

Cada capa lee y escribe un artefacto con esquema fijo. Una capa solo conoce el artefacto de
la anterior, no su implementación.

| Capa | Módulo | Recibe | Entrega | Comando |
| --- | --- | --- | --- | --- |
| Recorte | `ingest/slice.py` | `data/raw/train.csv.7z` | `data/interim/train_slice.parquet` | `make data` |
| Limpieza y selección | `ingest/clean.py` | el recorte, `items.csv`, `stores.csv` | `data/clean/{sales,items,stores}.parquet`, `selection.json` | `make data` |
| Export tipo SAP | `ingest/sap_export.py` | un día de `sales.parquet` | `inbox/ventas_YYYY-MM-DD.csv` | `make export-demo` |
| Carga a BigQuery | `ingest/load_bq.py` | Parquet limpio y `holidays_events.csv` | tablas `sales_daily` (particionada por fecha), `items`, `stores`, `holidays_events` | `make load-bq` |
| Calidad | `quality/rules.py` | un export como `DataFrame` de texto | `LoadReport`: score, aceptada o no, motivos | dentro de `POST /ingest` |
| Features | `features/sql/features.sql`, `features/render.py`, `features/engine.py` | `sales_daily`, `items`, `stores`, `holidays_events` | tabla de features con el target `y_h` | `make features` |
| Modelo | `models/quantile.py`, `backtest.py`, `train.py`, `registry.py` | tabla de features | modelos `reabasto-demand-p50` … `-p95` en MLflow, alias `champion` | `make train` |
| Pronóstico | `models/forecaster.py`, `models/forecast_sim.py` | features del día y modelos `@champion` | `Forecast` por serie; `sim_forecasts.parquet` | `/plan/run`; `make forecast-sim` |
| Política | `policy/order_up_to.py` | `Forecast`, existencia y tránsito | `Proposal` | dentro de `/plan/run` |
| Simulación | `policy/data.py`, `engine.py`, `baseline.py`, `frontier.py`, `metrics.py`, `simulate.py` | venta limpia y `sim_forecasts.parquet` | `data/results/{summary.json,frontier.parquet,frontier.png}` | `make simulate` |
| Explicación | `llm/` | `Proposal` | `ExplanationOutcome` (explicación y un registro por intento) | `/plan/run`, `/plan/explain`, `make llm-eval` |
| Estado | `store/` | registros de la API | SQLite | se crea al arrancar la API |
| API | `api/` | HTTP con `X-API-Key` | JSON y CSV | `make api` |
| UI | app de Streamlit | la API | decisiones | `make app` |

Hay dos almacenes con trabajos distintos. SQLite guarda el estado operativo: cargas,
existencias, propuestas, explicaciones, decisiones y auditoría, con muchas escrituras
pequeñas. El historial analítico vive en Parquet (y en BigQuery si `ENGINE=bigquery`):
lecturas grandes por columnas para features y simulación.

## Contratos en `domain.py`

Los tipos que cruzan capas viven en `src/reabasto/domain.py`. Una capa que produce uno de
estos tipos y la capa que lo consume solo comparten esa definición.

| Contrato | Qué es | Lo produce | Lo consume |
| --- | --- | --- | --- |
| `SERIES_KEYS`, `FORECAST_KEYS`, `FORECAST_REQUIRED` | nombres de columnas de los frames de pronóstico: `date`, `store_nbr`, `item_nbr`, `horizon_days`, `q50`, `q90` (más cuantiles opcionales `q80`, `q85`, `q95`) | `models/forecast_sim.py` | `policy/data.py` (lo verifica y falla si no cuadra) |
| `quantile_column(alpha)` | 0.9 → `q90` | modelos | modelos, simulación |
| `risk_level(posicion, p50, p90)` | regla de riesgo: alto si la posición no cubre el P50, medio si no cubre el P90, bajo en otro caso | `Proposal.nivel_riesgo` | guardrail, orden de explicación |
| `Factor` | un factor del pronóstico: `feature`, `nombre` de negocio (de `features/glossary.yaml`), `direccion` (sube o baja) y `unidades` | `models/factors.py` | `Forecast`, `Proposal`, LLM |
| `Forecast` | P50 y P90 de la demanda del horizonte para una serie al cierre de `fecha`, con sus 3 factores y la versión del modelo | `ChampionForecaster` | política |
| `Proposal` | la propuesta completa: existencia, tránsito, posición, lead time, horizonte, P50, P90, nivel objetivo, cantidad, días de cobertura, diferencia contra el P50, factores y `nivel_riesgo` calculado | `policy.build_proposal` | SQLite, LLM, UI |
| `Explicacion` | `resumen`, `factores`, `nivel_riesgo`, `requiere_revision` | cliente LLM o plantilla | SQLite, UI |
| `LLMCallRecord` | un intento contra el modelo: versión del prompt, modelo, latencia, tokens, salida cruda, error y resultado del guardrail | `llm/explainer.py` | tabla `llm_calls` |
| `ExplanationOutcome` | la explicación final, su estado (`ok`, `retried`, `fallback`) y la lista de intentos | `llm/explainer.py` | `api/services/explanations.py` |

`Proposal` trae todos los números que la explicación puede citar, ya calculados y
redondeados a un decimal antes de derivar los demás. Así cada cifra se puede reconstruir
de las otras (`posicion = existencia + en_transito`,
`cantidad = max(0, nivel_objetivo − posicion)` redondeada por unidad) y el LLM nunca hace
cuentas. `Proposal.llm_payload()` es lo único que sale del proceso hacia un proveedor de
LLM.

La tabla de features tiene su propio contrato en `features/schema.py`: llaves, las 13
columnas de entrada en el orden de la firma de MLflow y el target `y_h`. `normalize()`
deja los mismos tipos sin importar qué motor produjo el frame.

## Puertos y quién los implementa

Los puertos son `Protocol` de Python: la capa que los usa declara qué necesita y la capa
que los implementa no hereda de nada. En los tests se pasan fakes con la misma forma.

| Puerto | Definido en | Implementación de producción | En los tests |
| --- | --- | --- | --- |
| `DemandForecaster` | `domain.py` | `models/forecaster.py: ChampionForecaster` (motor de features y modelos `@champion` de P50 y P90) | `FakeForecaster` en `tests/api/` |
| `InventorySource` | `domain.py` | `store/inventory.py: StoreInventorySource` (último `LABST` aceptado y pedidos decididos en tránsito) | la de producción sobre una base temporal, o una fija vía `inventory_factory` |
| `Explainer` | `domain.py` | `llm/explainer.py: ExplanationService` (cliente, guardrail, reintento y plantilla) | `FakeExplainer` en `tests/api/`; el servicio real con `FakeLLMClient` en `tests/test_explainer.py` |
| `ProposeFn` | `api/services/plan.py` | `policy.build_proposal` | `fake_propose` en `tests/api/` |
| `FeatureEngine` | `features/engine.py` | `DuckDBEngine` o `BigQueryEngine`, según `ENGINE` | `DuckDBEngine` sobre DataFrames; cliente de BigQuery falso |
| `LLMClient` | `llm/base.py` | `GatewayClient`, `BedrockClient` o `FakeLLMClient`, según `LLM_PROVIDER` | `httpx.MockTransport`, `botocore.stub.Stubber` |

## Raíz de composición: `api/deps.py`

`create_app()` (en `api/app.py`) arma un `Container` con la configuración y los puertos.
`api/deps.py` es el único lugar que sabe qué implementación concreta va en cada puerto.

- Los constructores de producción (`build_master_data`, `build_forecaster`,
  `build_propose`, `build_explainer`) importan sus módulos dentro de la función. El
  `Container` los llama la primera vez que un endpoint los pide y guarda el resultado.
  Por eso la API arranca, y `/health`, `/ingest` y `/proposals` responden, aunque no haya
  modelos entrenados.
- Si falta una pieza (no hay datos maestros en `data/clean/`, no hay alias `champion` en
  MLflow), el constructor lanza `IntegrationUnavailableError` y la API responde 503 con
  el motivo.
- Hay dos maneras de reemplazar un puerto: pasar la instancia a
  `create_app(forecaster=..., explainer=..., inventory_factory=..., ...)` o usar
  `app.dependency_overrides`. Los tests de `tests/api/` usan la primera.
- Cada request abre su propia conexión a SQLite (`get_conn`) y la cierra al terminar. Los
  servicios (`IngestService`, `PlanService`, `ExplanationService`, `ProposalService`,
  `OrderService`, `ReportService`) se construyen por request con esa conexión.
- `get_current_user` traduce el header `X-API-Key` a un usuario con `API_KEYS`. Todos los
  routers salvo `/health` dependen de él, y el usuario llega a la auditoría.

Como el `Container` guarda el forecaster y el explicador durante toda la vida del
proceso, un cambio de alias en MLflow o de `LLM_PROVIDER` se ve al reiniciar la API.

## Convención de tiempos

La comparten las features, el modelo, la política, la simulación, el inventario en
tránsito y el export de pedidos. Está escrita en el docstring de `domain.py`.

- Se decide al cierre del día t, con la venta de t ya conocida.
- Un pedido hecho al cierre de t pasa L días completos en tránsito y está disponible al
  inicio de t + L + 1.
- Con revisión diaria (R = 1), ese pedido debe cubrir la demanda de t + 1 a t + H, con
  H = L + R. Esa suma es el target `y_h`.

Ejemplo con GROCERY I (L = 7, H = 8): un pedido decidido al cierre del 2017-05-24 cubre
del 2017-05-25 al 2017-06-01 y llega al inicio del 2017-06-01. En el export de pedidos
aparece con `EINDT = 20170601`. Para DAIRY (L = 3, H = 4) el mismo pedido llega el
2017-05-28.

| Dónde | Cómo aplica la convención |
| --- | --- |
| `features.sql` | los rezagos y promedios usan ventas hasta t; los conteos de promoción, feriados y quincena miran t + 1 … t + H; `y_h` suma esos H días y queda NULL si falta alguno |
| `models/splits.py` | una fila solo entra a un tramo si t + H cae dentro del tramo: el hueco de H días evita que el entrenamiento vea ventas de validación |
| `policy/engine.py` | cada día llegan los pedidos con `t + L + 1` igual a hoy, se vende `min(demanda, existencia)` y al cierre se pide hasta S |
| `store/inventory.py` | un pedido está en tránsito al cierre de `day` si se decidió antes de `day` y llega después; los pedidos del mismo día son la salida del plan, no parte de la posición |
| `api/services/orders.py` | `EINDT = fecha + L + 1` |

Los lead times y la revisión viven solo en `config/assumptions.yaml`. `features/render.py`
inyecta la tabla `horizons` en la SQL al renderizarla, así H no está escrito en la SQL.

## Esquema de SQLite

`store/schema.sql` se aplica al arrancar la API (`init_db`), con `CREATE ... IF NOT
EXISTS`, en modo WAL y con llaves foráneas activas. No hay ORM: los repositorios de
`store/repository.py` escriben SQL explícito y devuelven modelos Pydantic de
`store/records.py`.

| Tabla | Una fila por | Restricciones que importan |
| --- | --- | --- |
| `schema_version` | versión aplicada del esquema | |
| `loads` | archivo recibido, aceptado o rechazado, con score, motivos y el reporte de cada regla | `sha256 UNIQUE`: hace idempotente a `/ingest` |
| `stock` | fila de `LABST` de una carga aceptada | referencia a `loads` |
| `proposals` | propuesta por (fecha, tienda, SKU); `payload` es un `Proposal` en JSON | `UNIQUE (fecha, tienda, sku)`, `cantidad >= 0`, estado en `pending`, `approved`, `adjusted`, `rejected` |
| `explanations` | explicación final de una propuesta y cómo se obtuvo | una por propuesta; se borra en cascada con ella |
| `llm_calls` | intento contra el modelo (un `LLMCallRecord` y el payload enviado) | referencia a `proposals` |
| `decisions` | decisión humana | `proposal_id UNIQUE`: una decisión por propuesta; `cantidad_final >= 0` |
| `audit_log` | cambio de estado: quién, cuándo, qué acción, sobre qué entidad y el detalle en JSON | solo inserciones |

`audit_log` tiene dos triggers, `audit_log_no_update` y `audit_log_no_delete`, que abortan
cualquier `UPDATE` o `DELETE` con un error. La regla vive en la base de datos y no en el
código de Python, así que ningún repositorio, script o consulta a mano puede reescribir la
historia sin borrar antes los triggers, y eso ya es un cambio de esquema visible. Un
registro de auditoría que se puede editar no prueba nada; uno que solo crece permite
reconstruir quién aprobó qué cantidad y con qué comentario. `AuditRepository` solo
expone `append` y `recent`.

Acciones que escriben en `audit_log`:

| Acción | Cuándo |
| --- | --- |
| `load.ingest` | cada archivo nuevo, aceptado o rechazado |
| `plan.run` | cada corrida de plan, con conteos y la versión del modelo |
| `proposal.approve`, `proposal.adjust`, `proposal.reject` | cada decisión, con cantidad propuesta, cantidad final y comentario |
| `proposal.explain` | cada explicación pedida a mano para una propuesta |
| `orders.export` | cada export de pedidos, con el número de líneas |

Las escrituras que van juntas usan `transaction()` (`BEGIN IMMEDIATE` … `COMMIT`). Por
ejemplo, una decisión marca la propuesta, inserta la decisión y agrega la fila de
auditoría en la misma transacción; si la propuesta ya no está pendiente, nada se escribe
y la API responde 409.

`/plan/run` también es idempotente por fecha: reescribe en su lugar las propuestas
pendientes (sus ids no cambian), nunca toca las decididas y borra las pendientes que ya
no tienen pronóstico.

## Flujo de una explicación

```mermaid
flowchart LR
  P["Proposal.llm_payload()"] --> C["LLMClient.explain<br/>(prompt + JSON + esquema)"]
  C -->|"no valida: LLMOutputError"| R{"¿quedan<br/>intentos?"}
  C -->|"error de red: LLMError"| R
  C -->|"valida"| G["guardrail<br/>números, fechas, nivel_riesgo"]
  G -->|"pasa"| OK["status ok / retried"]
  G -->|"falla"| R
  R -->|"sí, con feedback"| C
  R -->|"no"| T["plantilla determinística<br/>requiere_revision = true<br/>status fallback"]
```

1. El cliente manda el prompt versionado como mensaje de sistema y el payload de la
   propuesta como mensaje de usuario, y pide la salida con un esquema JSON
   (`response_format` en el gateway, una herramienta forzada en Bedrock).
2. Pydantic valida la respuesta. Si no valida, o si el modelo se cortó por `max_tokens`,
   el cliente lanza `LLMOutputError`. Un error de transporte (timeout, HTTP, throttling)
   es un `LLMError` simple.
3. El guardrail (`llm/guardrail.py`) extrae cada número del resumen y de los factores
   (miles, decimales con punto o coma, porcentajes, signos) y verifica que exista en el
   payload con tolerancia de redondeo. También revisa que las fechas sean `fecha` y que
   `nivel_riesgo` coincida con la regla de `domain.py`.
4. `ExplanationService` (`llm/explainer.py`) hace a lo más dos intentos. Tras un error de
   formato o del guardrail, el segundo intento lleva el feedback con lo que estuvo mal;
   tras un error de transporte, se reintenta sin feedback. Si el segundo intento también
   falla, usa `fallback_explanation`, una plantilla construida solo con números del
   payload que pasa el guardrail por construcción (un test lo verifica con 700
   propuestas aleatorias).
5. Cada intento, fallido o no, queda como fila en `llm_calls`.

### Dónde se pide una explicación

Un modelo local tarda unos 10 s por explicación y un día tiene hasta una propuesta por
serie (953 con pedido para el 2017-05-24), así que explicar todo dentro de `/plan/run` lo
bloquearía horas. `api/services/explanations.py` separa la explicación del plan:

| Endpoint | Qué explica |
| --- | --- |
| `POST /plan/run` | un lote acotado al final de la corrida: `PLAN_EXPLAIN_LIMIT` (20 por defecto, −1 = todas) o el `explain_limit` del request |
| `POST /plan/explain` | el siguiente lote pendiente de una fecha (`limit`, 20 por defecto) |
| `POST /proposals/{id}/explain` | una propuesta, a pedido (por ejemplo, al abrirla en la UI); también re-explica |

Solo se explican propuestas pendientes con `cantidad > 0`. El orden es el más riesgoso
primero (alto, medio, bajo) y, dentro del mismo riesgo, el pedido más grande. Cada
explicación se guarda en su propia transacción corta, así un LLM lento o caído no retiene
un lock de la base ni pierde el lote. Si se vuelve a correr el plan y los números de una
propuesta pendiente no cambiaron, conserva su explicación y no se llama al modelo otra
vez.

### Versiones de prompt y formatos de salida

Los prompts viven en `llm/prompts/explain_vN.md` y nunca se editan una vez publicados:
un cambio es un archivo nuevo. La versión registrada es el nombre del archivo más los
primeros 8 caracteres del SHA-256 de su contenido (por ejemplo `explain_v4@2075e0e8`).
`LLM_PROMPT` elige cuál usar.

El contrato de dominio siempre es `Explicacion`. Lo que cambia por prompt es la forma que
se le pide al modelo (`llm/schema.py`):

| Prompt | Forma pedida al modelo | Conversión |
| --- | --- | --- |
| `explain_v1` a `explain_v3` | `Explicacion` directamente | ninguna |
| `explain_v4` (por defecto) | `ExplicacionDosOraciones`: `pedido` y `motivo` como campos obligatorios, más `factores`, `nivel_riesgo` y `requiere_revision` | el cliente une `pedido` y `motivo` en `resumen` |

Con decodificación restringida por gramática, dos campos obligatorios garantizan dos
oraciones; la instrucción "escribe dos oraciones" en el texto del prompt no lo lograba
con el modelo de 9B. Las cifras de cada versión están en [llm_eval.md](llm_eval.md).

## Cómo cambiar un componente

| Cambio | Qué se toca | Qué no cambia |
| --- | --- | --- |
| Un modelo nuevo o con otros hiperparámetros | `models/quantile.py` (o un módulo nuevo que produzca las mismas columnas); `make train` registra versiones nuevas y mueve `@champion` solo si pasa la compuerta contra el baseline; reiniciar la API | la API carga `models:/reabasto-demand-pNN@champion`, nunca una ruta; la política, la simulación y el LLM solo ven `Forecast` o columnas `qNN`. Para volver atrás se mueve el alias a la versión anterior |
| Otro tipo de modelo | una clase que cumpla `DemandForecaster` y se arme en `build_forecaster` de `api/deps.py`; para la simulación, un `sim_forecasts.parquet` con `FORECAST_REQUIRED` | `PlanService`, la política, la simulación, el LLM y la UI |
| Otro proveedor de LLM | `LLM_PROVIDER` (`gateway`, `bedrock`, `fake`) y sus variables; otro endpoint compatible con OpenAI es solo `GATEWAY_BASE_URL` y `LLM_MODEL`; un proveedor nuevo es una clase con `explain(propuesta, feedback=None) -> LLMResult` registrada en `llm/__init__.py: get_client` | el prompt, el guardrail, el reintento, la plantilla, `llm_calls`, la API |
| Otro prompt | un archivo `explain_vN.md` nuevo y, si pide otra forma de salida, una entrada en `llm/schema.py`; `LLM_PROMPT=explain_vN` | `Explicacion` y todo lo que la consume |
| Otro motor SQL | `ENGINE=duckdb` o `ENGINE=bigquery`; un motor nuevo cumple `FeatureEngine` y se agrega a `make_engine` | `features.sql` es la única fuente; el render solo cambia nombres de tablas y el dialecto; `normalize()` iguala los tipos, así el modelo no sabe qué motor corrió |
| Otro ERP de origen | el mapeo de campos del export ([sap_mapping.md](sap_mapping.md)) | las reglas de calidad y el resto del flujo leen los nombres estándar |
| Otros supuestos de costos o lead time | `config/assumptions.yaml` | el código; `make features`, `make train`, `make forecast-sim` y `make simulate` los vuelven a leer |

Un cambio de lead time cambia H, y con eso el target del modelo: hay que reconstruir
features y reentrenar. `policy/data.py: check_forecasts` falla si los pronósticos de
simulación traen un `horizon_days` distinto de L + R.
