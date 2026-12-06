**Declaración de uso de IA generativa**  
*Es **obligatorio** aunque no hayas usado IA (en ese caso, escribe "No se utilizó IA generativa en este proyecto" en la sección 1 y deja el resto en blanco).*  
*La declaración sigue el modelo de 6 campos de la UNED/ACRL AID Framework.*  

**Estudiante**  
- **Nombre y apellidos**:  Raúl Badillo Lora
- **Repositorio (URL)**: https://github.com/az-rbl/house_prices  
- **Fecha de entrega**: 2026-12-06  
- **Asignatura**:  Redes Neuronales Artificiales

**1. Herramientas utilizadas**  

| **Herramienta** | **Modalidad** | **Versión / Modelo** | **Plan (Free/Pro/etc.)** |
|---|---|---|---|
| Antigravity CLI (Google Antigravity) | Agente autónomo | Gemini (Hydrogen) | Free |

***Modalidad*** *: Agente autónomo (Cursor Composer, Claude Code) / Chat (web o IDE) / Autocompletado (tab-tab) / Mixto*  

**2. Propósito del uso**  
Describe brevemente para qué utilizaste la IA en cada fase del proyecto:  

| **Fase del proyecto** | **Propósito (ej. debuggear, generar tests, explicar concepto, refactorizar)** |
|---|---|
| Análisis exploratorio del dataset | Inspección de rangos numéricos, distribución de clases y categorías (`country`, `city`, `property_type`, `furnishing_status`) en `global_house_purchase_dataset.csv` para construir el formulario web. |
| Implementación del forward pass | No aplicado en esta sesión (la arquitectura MLP en Keras ya estaba implementada en `src/train.py` y guardada en `models/best_model.keras`). |
| Implementación del backward pass | No aplicado en esta sesión (entrenamiento previo en `src/train.py`). |
| Diseño del optimizador | No aplicado en esta sesión (`Adam` y búsqueda de hiperparámetros con Optuna ya estaban implementados en `src/train.py`). |
| Experimentos y hyperparámetros | Lectura e integración de `models/best_params.json` (`optimal_threshold = 0.546932`) y métricas de evaluación en el servicio de inferencia y reporte técnico. |
| Redacción del reporte | Generación del reporte de precisión del modelo, incidencias técnicas de despliegue y estimación de costos mensuales en Azure (`project_report.md`), además de este documento. |
| Tests | Pruebas de compilación (`npm run lint`, `npm run build`) y verificación end-to-end mediante `curl` en local, en `docker compose` y en los endpoints públicos de Azure Container Apps. |
| Otro: Desarrollo web, contenerización y despliegue en Azure | Creación de la app Next.js con componentes `shadcn/ui`, desacoplamiento de la inferencia a un servicio FastAPI (`src/inference_server.py`), orquestación con `docker-compose.yml` y despliegue/optimización en Azure Container Apps (`westus`, grupo `web_app`) vía `az` CLI. |

**3. Prompts o instrucciones proporcionadas**  
Lista 3–5 prompts representativos (no hace falta todos). Si usaste agente autónomo, describe las instrucciones iniciales que le diste.  

1. *"Make a nextjs app that has an input form with and returns a buy or no buy preddiction. Use shadcn for the components."*
2. *"plan/ Some stuf i have noticed that need fixing: it is setup to run locally, i am trying to run from azure bt the inference worker is not setup in a service. lets try and fix that"*
3. *"I think it would work better if the deployement of both the web frontend and the inference api was coordinated by a single docker compose file"*
4. *"Deploy to azure the website using the az cli, use us west as location and the work group web_app"*
5. *"Elabora un reporte del proyecto indicando resumen de estadísiticas de presición, problemas que se presentaron, costo estimado por mes si se mantuviera la app en línea."*

**4. Uso del contenido generado**  
Para 2 tareas donde usaste IA, indica cómo integraste el output:  

| **Tarea** | **Herramienta** | **Output de la IA** | **Mi intervención** |
|---|---|---|---|
| Frontend Next.js + API de inferencia en Docker Compose | Antigravity CLI | Generación de `prediction-form.tsx`, `/api/predict/route.ts`, `src/inference_server.py`, `Dockerfile`, `web/Dockerfile` y `docker-compose.yml`. | Revisé la arquitectura propuesta, habilité `output: 'standalone'` en `next.config.ts`, renombré el `Dockerfile` de inferencia y solicité unificar ambos servicios en un solo `docker-compose.yml` para producción. |
| Despliegue y optimización de costos en Azure (`westus`) | Antigravity CLI | Ejecución de comandos `az`, compilación/push a ACR, diagnóstico de restricciones Express (HTTPS obligatorio, `--logs-destination none`, RAM 2.0 GiB) y cálculo de costos. | Definí la región (`westus`) y grupo (`web_app`), aprobé el cambio a `minReplicas = 0` (*scale-to-zero*) y la eliminación de recursos previos sin uso (`houseprices`, `ASP-webapp-a59e`, `inference-env`, `workspace-webappZdee`). |

***Mi intervención*** *: describe qué hiciste después de recibir el output de la IA.*  

**5. Revisión y edición**  
Indica qué porcentaje del código generado por IA revisaste o modificaste antes de incluirlo en el repo:  
- [x] Revisé todo el código generado por IA y lo modifiqué según el contexto  
- [ ] Revisé la mayoría y no fue necesario modificarlo.  
- [ ] No revisé la mayor parte del código generado.  
- [ ] No usé IA (N/A)  

**6. Limitaciones y consideraciones éticas**  
Menciona cualquier limitación que identificaste en el uso de la IA y las consideraciones éticas que tuviste en cuenta (3–5 líneas):  

La primera versión propuesta por la IA acoplaba la API de Next.js a un subproceso local de Python (`venv`), lo que impedía desplegarla en la nube sin refactorizar hacia FastAPI y Docker; también se presentaron errores iniciales de tipado con `@base-ui/react` (`shadcn/ui`) y directivas de Next.js 16.5 que requirieron verificación con `npm run build`. En Azure, las restricciones reales de la suscripción (`Azure for Students` sin ACR Tasks, entornos Express sin tráfico HTTP plano y límite inicial de `0.5 GiB` de RAM para TensorFlow) obligaron a iterar y validar cada endpoint en producción. En el plano ético, se verificaron todas las métricas directamente contra `models/best_params.json` y los splits reales del dataset, se excluyeron credenciales del repositorio y se documenta con transparencia la participación de la IA.

**7. Costo de IA**  
**Análisis cuantitativo de la conversación** *(estimación basada únicamente en los mensajes visibles del usuario y la IA en esta sesión de 8 turnos, sin caching ni razonamiento interno ni salidas de herramientas)*:

## Métricas de la conversación

| Métrica | Símbolo | Estimación |
|---|---:|---:|
| Tokens del usuario | T_usuario | 220 |
| Tokens de la IA | T_IA | 2,710 |
| Tamaño textual total | T_text | 2,930 |
| Carga computacional estimada | T_compute | 13,965 |
| Factor de reprocesamiento | R | 4.77 |
| Costo monetario estimado | C_estimado | 0.04 USD |

## Parámetros de costo asumidos

| Parámetro | Símbolo | Valor asumido |
|---|---:|---:|
| Precio por token de input | P_input | 0.00000125 USD/token ($1.25 / 1M tokens) |
| Precio por token de output | P_output | 0.00001000 USD/token ($10.00 / 1M tokens) |
| Tokens de input totales | T_input | 11,255 |
| Tokens de output totales | T_output | 2,710 |

- **Rango de incertidumbre del costo estimado:** **$0.01 – $0.07 USD** (variando entre tarifas API económicas de $0.30/$2.50 por millón de tokens y tarifas premium de $2.50/$15.00 por millón). *Nota: Aunque la herramienta se utilizó bajo el plan Free (sin cobro directo al usuario), este monto refleja el costo computacional estimado equivalente en API comercial.*

La conversación fue analizada mediante una estimación de tres métricas:  
- Tamaño textual total:  
  `T_text = 2,930 tokens.`  
- Carga computacional conversacional estimada:  
  `T_compute = 13,965 tokens.`  
- Factor de reprocesamiento:  
  `R = 4.77.`  
- Costo total de sesion = **$0.04 USD** *(estimado equivalente en API; rango $0.01 – $0.07 USD)*.  
Interpretación: El factor de reprocesamiento `R = 4.77` indica que, debido a la acumulación del historial en 8 turnos sin caching, el modelo procesó casi cinco veces el tamaño textual neto visible de la conversación, generando un costo estimado bajo (~$0.04 USD) frente al volumen de código, infraestructura y despliegue ejecutado.  

**Comentario del estudiante** (2–3 líneas):  
Los valores son altamente proporcionales al valor obtenido: con apenas ~220 tokens de instrucciones se construyó la aplicación web completa, se contenerizó el servicio de inferencia, se desplegó en Azure y se optimizó el costo mensual en la nube. No hubo sesiones desperdiciadas y cada iteración resolvió bloqueos concretos del entorno real.

**8. Reflexión general (5–10 líneas)**  
La IA aceleró significativamente la integración del modelo ya entrenado con una interfaz web moderna en Next.js (`shadcn/ui`), su empaquetado mediante Docker Compose y el despliegue funcional en Azure Container Apps. Para verificar cada resultado, no se aceptó el código sin pruebas: se ejecutaron `npm run lint`, `npm run build`, pruebas `curl` locales, pruebas en contenedores y validaciones directas sobre las URLs públicas en Azure comprobando casos reales *BUY* y *NO BUY* del dataset. De dirigir al agente aprendí la importancia de especificar restricciones de entorno desde el inicio (arquitectura en la nube, Docker Compose, región `westus` y límites de presupuesto) y de pedir planes antes de ejecutar cambios estructurales. La próxima vez definiría desde el primer prompt la arquitectura desacoplada en contenedores y el esquema de costos objetivo para evitar la fase intermedia con el subproceso local de Python.
