# Reporte del Proyecto: House Purchase Predictor

**Fecha:** 6 de diciembre de 2026  
**URL en producción (West US):** `https://web.blackfield-24da2d78.westus.azurecontainerapps.io/`  
**API de inferencia (West US):** `https://inference.blackfield-24da2d78.westus.azurecontainerapps.io/`  
**Grupo de recursos Azure:** `web_app` (Suscripción: `Azure for Students`)

---

## 1. Resumen del Modelo y Estadísticas de Precisión

### 1.1 Dataset y Preprocesamiento
- **Dataset:** `data/global_house_purchase_dataset.csv` con **200,000 registros** y 23 variables de entrada (más `property_id` descartado y variable objetivo `decision`).
  - Clase `0` (*NO BUY*): **153,932** (`76.97%`)
  - Clase `1` (*BUY*): **46,068** (`23.03%`)
- **División de datos:**
  - **Entrenamiento (`X_train`):** 140,000 muestras (`70%`, 32,247 positivas)
  - **Validación (`X_val`):** 20,000 muestras (`10%`, 4,607 positivas)
  - **Prueba (`X_test`):** 40,000 muestras (`20%`, 9,214 positivas / 30,786 negativas)
- **Transformaciones (`data/preprocessor.joblib`):** `log1p` + `StandardScaler` en 5 variables numéricas sesgadas, `StandardScaler` en 14 numéricas y `OneHotEncoder` en 4 categóricas (`country`, `city`, `property_type`, `furnishing_status`), generando **81 features** de entrada.

### 1.2 Arquitectura Seleccionada (`models/best_params.json`)
Optimizada con Optuna (`src/train.py`):
- **Tipo:** MLP en Keras (`models/best_model.keras`)
- **Capas ocultas:** 4 capas densas (`192 → 160 → 64 → 256` unidades)
- **Activación:** `swish` | **BatchNorm:** `false` | **Dropout:** `0.5`
- **Regularización L2:** `2.845 × 10⁻⁵` | **Learning rate (Adam):** `3.294 × 10⁻⁴` | **Batch size:** `32`
- **Umbral óptimo de decisión (maximización de F1 en validación):** `0.546932`

### 1.3 Métricas en Conjunto de Prueba (`40,000` muestras)

| Métrica | Valor |
| :--- | :--- |
| **Accuracy (Exactitud)** | **99.9475%** (`0.999475`) |
| **Precision (Precisión)** | **99.8590%** (`0.998590`) |
| **Recall (Sensibilidad)** | **99.9132%** (`0.999132`) |
| **F1-Score** | **99.8861%** (`0.998861`) |
| **ROC-AUC** | **0.999999** |
| **PR-AUC** | **0.999997** |
| **Test Loss (`binary_crossentropy`)** | **0.009851** |

#### Matriz de Confusión (`models/plots/confusion_matrix.png`)

| Real \ Predicción | Predicho: No Buy (`0`) | Predicho: Buy (`1`) |
| :--- | :---: | :---: |
| **Real: No Buy (`0`)** | **30,773** (VN) | **13** (FP) |
| **Real: Buy (`1`)** | **8** (FN) | **9,206** (VP) |

- Solo **21 errores totales** sobre 40,000 propiedades evaluadas (`0.0525%` de error).

---

## 2. Problemas Encontrados y Soluciones Aplicadas

### 2.1 Incompatibilidad de tipos en componentes `shadcn/ui` (`@base-ui/react`) y Next.js 16.5
- **Problema:** Al compilar `web/`, TypeScript falló en `Select.onValueChange` (devuelve `string | null`) y `Slider.onValueChange` (devuelve `number | readonly number[]`), y Next.js 16.5 con `cacheComponents: true` rechazó `export const runtime` y `export const dynamic` en `route.ts`.
- **Solución:** Se adaptaron los manejadores en `web/src/components/prediction-form.tsx` para validar `null` y arreglos, y se eliminaron las directivas incompatibles de `web/src/app/api/predict/route.ts`.

### 2.2 Inferencia acoplada a un subproceso local de Python
- **Problema:** Inicialmente `/api/predict` ejecutaba `../venv/bin/python ../src/predict_worker.py` mediante `child_process.spawn`. Al empaquetar `web/` con `output: 'standalone'` para Azure App Service (`F1 Free`), ni el entorno `venv/` ni los modelos existen en el contenedor web.
- **Solución:** Se extrajo la inferencia a un servicio HTTP independiente en FastAPI (`src/inference_server.py`) con `Dockerfile`, `requirements.txt` y `docker-compose.yml` coordinando `web` (`322 MB`) e `inference` (`2.61 GB`).

### 2.3 Bloqueo de ACR Tasks en la suscripción `Azure for Students`
- **Problema:** Al ejecutar `az containerapp compose create` contra un `docker-compose.yml` con sección `build:`, Azure intentó compilar en la nube con ACR Tasks y devolvió `TasksOperationsNotAllowed`.
- **Solución:** Se compilaron ambas imágenes localmente con `docker compose build`, se subieron manualmente a `ca0f356d1de4acr.azurecr.io` con `docker compose push` y se desplegó en `az containerapp compose create` usando exclusivamente las referencias `image:`.

### 2.4 Parámetros por defecto en Azure Container Apps Express (`westus`)
- **Problema 1 (`AppLogsConfiguration`):** `az containerapp env create` falló con `ExpressAzureMonitorLogDestNotSupported` porque el destino por defecto `azure-monitor` no está permitido en entornos Express.
  - **Solución:** Se creó `houseprices-env` en `westus` pasando `--logs-destination none`.
- **Problema 2 (Memoria insuficiente para TensorFlow):** `az containerapp compose create` ignoró `deploy.resources.limits` y asignó `0.25 vCPU` y `0.5 GiB` de RAM a `inference`, insuficiente para cargar TensorFlow/Keras de forma estable.
  - **Solución:** Se actualizó `inference` con `az containerapp update` a `1.0 vCPU`, `2.0 GiB` de RAM y `min-replicas 1`.
- **Problema 3 (`fetch failed` entre contenedores por TLS obligatorio):** `az containerapp ingress update --allow-insecure true` falló con `ExpressAllowInsecureNotSupported` (los entornos Express solo permiten tráfico HTTPS en el ingress), haciendo que `http://inference` fallara desde `web`.
  - **Solución:** Se configuró `INFERENCE_SERVICE_URL=https://inference.blackfield-24da2d78.westus.azurecontainerapps.io` en `web`, logrando respuestas `200 OK` en `/api/predict` para casos *BUY* y *NO BUY*.

---

## 3. Costo Estimado Mensual en Línea (Región `West US`)

Los costos están calculados con base en las tarifas estándar vigentes de **Azure Container Apps (Plan Consumption)** y **Azure Container Registry (tier Basic)** para un mes de **730 horas (2,628,000 segundos)**.

### Tarifas de Referencia Utilizadas
- **Azure Container Apps (Consumption):**
  - vCPU inactivo (*idle*): **$0.000003 / vCPU-seg** (`~$0.0108 / vCPU-hora`)
  - vCPU activo (*active*): **$0.000024 / vCPU-seg** (`~$0.0864 / vCPU-hora`)
  - Memoria RAM: **$0.000003 / GiB-seg** (`~$0.0108 / GiB-hora`)
  - Peticiones HTTP: **$0.40 / millón** (después de los 2M gratuitos)
  - **Free Grant mensual por suscripción:** `180,000 vCPU-s`, `360,000 GiB-s` y `2,000,000` peticiones.
- **Azure Container Registry (`Basic`):** **$0.167 USD/día** (`~$5.01 USD/mes`, incluye 10 GB; las 2 imágenes ocupan `~2.93 GB` en total).

### Desglose por Recurso Activo en `web_app` (Estado Final Optimizado)

Se configuró `inference` con `minReplicas = 0` (*scale-to-zero*) y se eliminaron los recursos previos sin uso (`houseprices`, `ASP-webapp-a59e`, `inference-env` y `workspace-webappZdee`).

| Recurso | Especificación Actual | Costo Mensual Estimado (USD) |
| :--- | :--- | :---: |
| **Container App `inference`** (`West US`) | `1.0 vCPU`, `2.0 GiB` RAM, `minReplicas = 0` (*scale-to-zero*) | **~$0.00** *(1)* |
| **Container App `web`** (`West US`) | `0.25 vCPU`, `0.5 GiB` RAM, `minReplicas = 0` (*scale-to-zero*) | **~$0.00** *(1)* |
| **ACR `ca0f356d1de4acr`** (`Canada Central`) | Tier `Basic`, ~2.93 GB usados de 10 GB | **~$5.01** |
| **Environment `houseprices-env`** (`West US`) | Express (`--logs-destination none`) | **$0.00** |
| **TOTAL ESTIMADO (Configuración final)** | **Scale-to-zero en ambos contenedores** | **~$5 USD / mes** *(2)* |

*(1) Con tráfico bajo/moderado (ej. uso demostrativo o portafolio), el cómputo activo de `web` e `inference` queda cubierto dentro del Free Grant mensual (`180,000 vCPU-s`, `360,000 GiB-s`, `2M requests`). Tras periodos de inactividad, la primera petición a `inference` presenta un cold start (~10–14 s).*  
*(2) Mientras cuentes con saldo promocional en tu suscripción **Azure for Students**, este consumo se descuenta de tu crédito. Si en el futuro necesitas evitar cold starts fijando `minReplicas = 1` en `inference`, el costo estimado subiría a **~$27 – $29 USD / mes**.*
