# Readmission Risk: reingreso hospitalario a 30 días en pacientes diabéticos

[English](README.md) | **Español**

[![CI](https://github.com/agilmouzo/readmission-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/agilmouzo/readmission-risk/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://agilmou-readmission-risk.streamlit.app/)

> Proyecto educativo. **No es una herramienta clínica.**

**[Prueba la demo en vivo](https://agilmou-readmission-risk.streamlit.app/)**: rellena una estancia
hospitalaria y verás la probabilidad estimada de que el paciente vuelva en un plazo de 30 días.
(Funciona en un plan gratuito, así que la primera carga tras un periodo de inactividad puede tardar
un minuto. Está disponible en español e inglés.)

![Demo de Streamlit](docs/img/demo.png)

## En resumen
- **Pregunta:** dado lo que se sabe cuando un paciente diabético sale del hospital, ¿qué
  probabilidad hay de un reingreso en un plazo de 30 días?
- **Datos:** [Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296), del
  UCI Machine Learning Repository (un archivo público de conjuntos de datos que mantiene la
  Universidad de California en Irvine): 101.766 estancias hospitalarias de 71.518 pacientes.
- **Modelo:** árboles de decisión con gradient boosting (LightGBM), comparado con una regresión
  logística de referencia, usando validación cruzada que nunca reparte a un mismo paciente entre
  varios grupos.
- **Resultado, con honestidad:** el modelo sirve para *ordenar* pacientes por riesgo, no para
  predecirlos uno a uno. El 10 % de pacientes que clasifica como de mayor riesgo reingresa el
  **28,5 %** de las veces, frente al **11,2 %** del total (2,5 veces más). La capacidad global de
  discriminación es modesta (AUC-ROC 0,68).
- **Se entrega como:** scripts reproducibles de entrenamiento y evaluación, explicaciones SHAP, un
  análisis por subgrupos, una API de predicción documentada (FastAPI + Docker), una demo web
  (Streamlit) y un análisis ilustrativo de ahorro neto para uso hospitalario.
- **Calidad:** 142 tests, ruff, CI en Python 3.11 y 3.13.

## Pruébalo
**En línea:** la [demo en vivo](https://agilmou-readmission-risk.streamlit.app/).

**En tu máquina, sin entrenar nada** (el modelo entrenado se publica como una
[Release de GitHub](https://github.com/agilmouzo/readmission-risk/releases)):
```bash
git clone https://github.com/agilmouzo/readmission-risk.git && cd readmission-risk
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[demo]"
python scripts/download_model.py                 # guarda models/model.joblib (menos de 1 MB)
streamlit run app/streamlit_app.py               # la demo web
uvicorn readmission.api:create_app --factory     # o la API, con documentación en http://127.0.0.1:8000/docs
```
La API tiene su propia página interactiva de documentación. Cada campo tiene una descripción y hay
un ejemplo ya rellenado, así que puedes probarla sin conocer el dataset:

![API: petición con un ejemplo ya preparado](docs/img/api-request.png)
![API: respuesta en lenguaje llano](docs/img/api-response.png)

**Reproduce todo a partir de los datos originales:**
```bash
pip install -e ".[dev]"
python scripts/download_data.py                  # descarga el dataset de UCI en data/raw/
pytest                                           # 142 tests
python -m readmission.train                      # validación cruzada por paciente, guarda models/model.joblib
python -m readmission.evaluate                   # abre el test UNA sola vez; tablas y figuras en reports/
python -m readmission.explain                    # explicaciones SHAP sobre una muestra de entrenamiento
python -m readmission.hospital_value             # tablas de ahorro neto de la sección de uso hospitalario
```
Si la descarga desde UCI está bloqueada, descarga el zip desde la página del dataset y extráelo en
`data/raw/`.

## Cómo funciona
```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart LR
    A["Dataset UCI<br/>101.766 estancias"] --> B["Limpieza<br/>y variables"]
    B --> C["División por<br/>paciente<br/>train / test"]
    C --> D["Validación<br/>cruzada<br/>base vs LightGBM"]
    D --> E["models/<br/>model.joblib"]
    C --> F["Evaluación<br/>en test"]
    E --> F
    E --> G["Explicaciones<br/>SHAP"]
    E --> H["API de<br/>predicción<br/>FastAPI, Docker"]
    E --> I["Demo web<br/>Streamlit"]
```
La API y la demo llaman a la misma función `prepare` y a la misma selección de columnas que el
entrenamiento, de modo que el servicio no puede desviarse del modelo.

| Carpeta | Qué contiene |
|---|---|
| `src/readmission/` | el paquete: limpieza (`features`), entrenamiento, evaluación, SHAP, servicio y API |
| `notebooks/` | `01_eda` (exploración de datos) y `02_features` (qué hace la limpieza) |
| `reports/` | todos los resultados en CSV, más las figuras que se muestran abajo |
| `app/` | la demo de Streamlit |
| `scripts/` | descarga de los datos y del modelo entrenado |
| `tests/` | tests unitarios, un test de equivalencia API frente a lote y un contrato de variables congelado |
| `MODEL_CARD.es.md` | la [ficha del modelo](MODEL_CARD.es.md): para qué sirve, sus datos, resultados y límites |

## Resultados
### Comparación de modelos (validación cruzada sobre el conjunto de entrenamiento)
| Modelo | AUC-ROC | AUC-PR |
|---|---|---|
| Predecir siempre la media (referencia) | 0,500 | 0,114 |
| Regresión logística | 0,664 | 0,209 |
| LightGBM (elegido) | 0,675 | 0,230 |

LightGBM es mejor, pero solo en unos 0,01 de AUC-ROC respecto a una regresión logística sencilla.
En estos datos la señal es débil, y un modelo más complejo no la cambia demasiado.

### Conjunto de test
Conjunto de test apartado: 19.802 estancias de pacientes que el modelo nunca vio en el
entrenamiento. Los intervalos al 95 % salen de remuestrear pacientes, no filas.

| Métrica | Valor (IC 95 %) |
|---|---|
| AUC-ROC | 0,676 (0,660–0,690) |
| AUC-PR (aleatorio = 0,112) | 0,234 (0,211–0,257) |
| Puntuación de Brier | 0,094 (0,090–0,098) |
| Tasa de reingreso en el 10 % de pacientes de mayor riesgo | 28,5 % frente a 11,2 % del total (lift 2,5×) |
| Proporción de todos los reingresos encontrados en ese 10 % | 25 % (en el 30 % superior: 51 %) |

Puntos de operación (umbrales elegidos con predicciones fuera de muestra sobre el conjunto de
entrenamiento):

| Regla | Pacientes marcados | Precisión | Recall |
|---|---|---|---|
| 10 % de mayor riesgo (umbral 0,197) | 9,7 % | 28,6 % | 24,9 % |
| F1 óptimo (umbral 0,135) | 26,2 % | 20,1 % | 47,1 % |

En lenguaje llano: marcar el 10 % de mayor riesgo encuentra aproximadamente uno de cada cuatro
reingresos, y unos 3 de cada 10 pacientes marcados vuelven de verdad. Marcar más pacientes encuentra
más reingresos (47 %), pero la mayoría de las marcas (80 %) son falsas alarmas. (La precisión del
28,6 % de la regla por umbral y el 28,5 % del primer decil difieren un poco porque el umbral marca
al 9,7 % de los pacientes, no exactamente al 10 %.)

La calibración es buena (pendiente 1,06, error de calibración esperado 0,007): en el décimo de
pacientes con mayor riesgo predicho, el modelo estimó de media un 27 % y reingresó un 28,5 %. Esto vale para el
grupo en conjunto: no significa que la cifra de un paciente concreto sea igual de precisa. El modelo separa a
los pacientes solo de forma modesta, así que una estimación individual puede quedar lejos de lo que
le ocurra a esa persona.

**Subgrupos.** No hay diferencia relevante por género ni entre los dos grupos grandes de raza
(afroamericanos: AUC-ROC 0,667 frente a caucásicos: 0,675, con intervalos que se solapan); los
grupos de raza más pequeños tienen muy pocos casos para sacar conclusiones. La discriminación es
claramente menor en pacientes de 80 años o más (0,632) que en menores de 40 (0,777). Una diferencia
de AUC por sí sola no demuestra un trato injusto, ni su ausencia lo descarta, y con pocos casos la
incertidumbre es grande. Las tablas completas están en `reports/`.

![Curva precisión-recall](reports/figures/evaluation/pr_curve.png)
![Calibración](reports/figures/evaluation/calibration.png)
![Deciles de riesgo](reports/figures/evaluation/risk_deciles.png)
![AUC-ROC por subgrupo](reports/figures/evaluation/subgroup_auc.png)

## En qué se fija el modelo (SHAP)
SHAP descompone cada predicción en una contribución por variable: partiendo del riesgo medio, cada
variable empuja el riesgo del paciente hacia arriba o hacia abajo. Se calcula sobre 5.000 pacientes
de entrenamiento; las contribuciones están en log-odds, así que solo importan su signo y su tamaño
relativo.

- La variable más influyente es el **número de ingresos hospitalarios previos** (el 20 % del
  impacto medio total), seguida del **destino al alta** (17 %) y del **número total de visitas
  previas** (9 %). Los ingresos hospitalarios forman parte de ese total, así que el uso previo del
  hospital en conjunto pesa alrededor del 29 %.
- El riesgo crece de forma constante con el número de ingresos previos y con el número de
  diagnósticos, y es más alto a partir de los 60 años.
- Son asociaciones aprendidas de los datos, no causas. El tipo de seguro (`payer_code`, 5 %)
  también lo usa el modelo y puede actuar como indicador indirecto del nivel socioeconómico.

![Variables más influyentes](reports/figures/shap/importance.png)
![Efecto de las principales variables numéricas](reports/figures/shap/numeric.png)
![Dos pacientes de ejemplo](reports/figures/shap/patients.png)

## Cómo podría usarse en un hospital
Es una ilustración de cómo un modelo de riesgo se convierte en una decisión, no un plan de
negocio. Un modelo no ahorra nada por sí solo: el valor depende de lo que haga el hospital con
los pacientes que marca.

**La regla.** Supongamos que una intervención cuesta `c` por paciente, evita una parte `e` de los
reingresos a los que se dirige y un reingreso cuesta `R`. Tratar a un paciente compensa cuando su
probabilidad de reingreso supera `c / (e × R)`. Las probabilidades del modelo están bien
calibradas (pendiente 1,06), así que se pueden usar directamente en esta regla.

**Los supuestos** (dólares estadounidenses, porque los datos son de EE. UU.; ninguno es un
resultado de este proyecto):
- *Coste de un reingreso, R = 15.200.* Coste medio de un reingreso a 30 días por enfermedades
  endocrinas y metabólicas en EE. UU. en 2020 ([AHRQ HCUP Statistical Brief #304](https://hcup-us.ahrq.gov/reports/statbriefs/sb304-readmissions-2016-2020.pdf)).
  La cifra para todas las enfermedades es 16.300.
- *Coste de la intervención, c = 300.* Un programa de transición asistencial (una visita en el
  hospital, una visita a domicilio y llamadas de seguimiento) costó 298 por paciente en un estudio
  con 321 pacientes de Medicare ([Care Transitions Intervention](https://pmc.ncbi.nlm.nih.gov/articles/PMC4026506)).
  Las tablas siguientes también usan 100, 1.000 y 3.000.
- *Efecto, e = 20 %.* Los programas completos redujeron la tasa de reingreso de los pacientes de mayor riesgo de cerca del 22 % al
  15 % en una [revisión de estudios de EE. UU.](https://www.wsipp.wa.gov/ReportFile/1587/Wsipp_Reducing-Hospital-Readmissions-A-Review-of-the-Evidence_Report.pdf)
  (alrededor de un 30 % menos), mientras que un metaanálisis de 2025 sobre llamadas breves tras el
  alta ([resumen en prensa](https://www.healthday.com/healthpro-news/postdischarge-contacts-do-not-reduce-30-day-ed-visits-readmissions))
  no encontró un efecto significativo en los reingresos a 30 días. Un efecto del 20 % es un valor
  prudente entre esos dos resultados; las tablas también usan 10 % y 30 %.

**Resultado con c = 300 y e = 20 %**, por cada 1.000 altas, tratando primero a los de mayor
riesgo (conjunto de test, deciles de riesgo predicho):

| A quién se trata | Pacientes tratados | Reingresos entre ellos | Ahorro neto (US$) |
|---|---|---|---|
| A nadie | 0 | 0 | 0 |
| 10 % de mayor riesgo | 100 | 28 | 56.600 |
| 20 % de mayor riesgo | 200 | 45 | 75.800 |
| **40 % de mayor riesgo (el mejor)** | 400 | 71 | **94.600** |
| A todos | 1.000 | 112 | 40.200 |

Lo mejor es tratar al 40 % de mayor riesgo: el riesgo predicho de los siguientes pacientes baja a
alrededor de 0,10, cerca de la probabilidad de equilibrio de 0,099. Tratar a todos ahorra 40.200 en
lugar de 94.600, así que el modelo aporta unos 54.000 por cada 1.000 altas.

**Depende del coste de la intervención.** Mejor porcentaje de pacientes a tratar y ahorro neto
(US$ por 1.000 altas):

| Coste por paciente | e = 10 % | e = 20 % | e = 30 % |
|---|---|---|---|
| 100 | 70 % de mayor riesgo, 75.500 | todos, 240.200 | todos, 410.300 |
| 300 | 10 % de mayor riesgo, 13.300 | 40 % de mayor riesgo, 94.600 | 70 % de mayor riesgo, 226.400 |
| 1.000 | nadie | nadie | 10 % de mayor riesgo, 29.800 |
| 3.000 | nadie | nadie | nadie |

Cuando la intervención es muy barata, tratar a todos es tan bueno como usar el modelo. Cuando es
muy cara, casi nada compensa. El modelo ayuda en el término medio. Ejecuta `python -m readmission.hospital_value` para reproducir
las tablas (escribe `reports/hospital_value.csv`).

**Lo que esto no demuestra.**
- Los costes son estadounidenses y salen de pocos estudios; los costes españoles serían distintos.
- Se supone el mismo efecto en todos los niveles de riesgo. Un programa real podría funcionar
  mejor o peor en los pacientes que marca el modelo.
- Los efectos proceden de estudios con otras poblaciones y otros plazos de seguimiento (el estudio
  de transición asistencial siguió a los pacientes seis meses), no de reingresos a 30 días de
  pacientes diabéticos.
- Los ahorros son estimaciones puntuales de un solo conjunto de test, sin intervalos de confianza.
- No cuenta los daños, el personal ni la capacidad de camas, ni cuánto dura el efecto.
- Un reingreso en los datos es cualquier reingreso en 30 días, planificado o no, así que no todos
  se pueden evitar.
- Los puntos de corte se leen del conjunto de test una vez fijado el modelo, así que son una
  ilustración, no una regla de decisión ajustada y validada.
- La clasificación de riesgo sale de datos antiguos de EE. UU. (véanse las limitaciones) y nunca
  se probó en un hospital real. Un piloto tendría que medir el efecto real.

## API de predicción
Un pequeño servicio FastAPI puntúa a un paciente. La entrada usa los nombres de campo del dataset
original (edad en años en lugar de un tramo); los diagnósticos, el pagador, la especialidad, los
resultados de laboratorio y los medicamentos son opcionales. `GET /codes` lista el significado de los
códigos numéricos (tipo de ingreso, destino al alta, origen del ingreso), y `/docs` incluye un ejemplo
listo para ejecutar.

```bash
curl -s localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 72,
  "gender": "Female",
  "admission_type_id": 1,
  "discharge_disposition_id": 1,
  "admission_source_id": 7,
  "time_in_hospital": 4,
  "num_lab_procedures": 45,
  "num_procedures": 1,
  "num_medications": 14,
  "number_outpatient": 0,
  "number_emergency": 1,
  "number_inpatient": 2,
  "number_diagnoses": 8,
  "diag_1": "428",
  "diag_2": "250",
  "diag_3": "401",
  "payer_code": "MC",
  "medical_specialty": "InternalMedicine",
  "A1Cresult": ">8",
  "change": "Ch",
  "diabetesMed": "Yes",
  "insulin": "Steady",
  "metformin": "Steady"
}'
```
```json
{
  "readmission_probability": 0.15234210787332797,
  "high_risk": false,
  "threshold": 0.1971,
  "baseline_risk": 0.112,
  "relative_risk": 1.3601973917261425,
  "summary": "Estimated 15% chance of readmission within 30 days (1.4x the 11% average); below the high-risk threshold."
}
```
`high_risk` significa que la probabilidad predicha supera el umbral de alto riesgo. Ese umbral
(0,1971) se fijó con predicciones de validación sobre el conjunto de entrenamiento para que marque
aproximadamente al 10 % de los pacientes; en el conjunto de test marca el 9,7 %, y en otra población
podría marcar una proporción distinta.

Las altas por fallecimiento o a cuidados paliativos (hospice) quedan fuera del alcance del modelo y
reciben un HTTP 422 claro en lugar de una probabilidad. `GET /health` indica qué archivo de modelo
está cargado: su versión (`v0.1.0` si es el publicado, `custom` si no) y su SHA-256. El texto de
`summary` se devuelve siempre en inglés.

**Docker.** La imagen solo contiene lo necesario para servir el modelo (sin SHAP ni gráficos).
Copia el modelo entrenado, así que consíguelo antes con `python scripts/download_model.py` (o
entrénalo). `constraints.txt` está versionado y fija las versiones de las librerías con las que se
guardó el modelo; regéneralo solo si reentrenas en un entorno nuevo.
```bash
docker build -t readmission-api .
docker run --rm -p 8000:8000 readmission-api     # documentación en http://127.0.0.1:8000/docs
```

## Decisiones de diseño
- Objetivo binario: reingreso en menos de 30 días frente a todo lo demás.
- División entrenamiento/test **por paciente** (`patient_nbr`): un mismo paciente puede aparecer en
  muchas estancias, y una división aleatoria lo colaría en ambos conjuntos e inflaría las métricas.
- Se excluyen las altas por fallecimiento y a cuidados paliativos (hospice): esos pacientes no
  pueden reingresar.
- `race` se excluye de las variables del modelo y se usa solo para comparar el rendimiento entre
  grupos.
- El conjunto de test se abre una sola vez, después de tomar todas las decisiones (modelo, umbrales)
  con validación cruzada sobre el conjunto de entrenamiento.
- Métricas adecuadas para un suceso poco frecuente (11 %): AUC-PR, lift y calibración, en lugar de
  accuracy.

## Limitaciones
- **Datos antiguos y solo de EE. UU.** (1999–2008, 130 hospitales estadounidenses). La práctica
  clínica, la codificación y el perfil de pacientes han cambiado, y el modelo no tiene validez para
  otros sistemas de salud, incluido el español.
- **Poder predictivo modesto.** El AUC-ROC es 0,68. La mayoría de los reingresos no se marcan, y la
  mayoría de las marcas son falsas alarmas. Ordena mejor a grupos de pacientes de lo que predice a
  individuos.
- **Qué significa «reingreso» aquí.** El objetivo es un reingreso registrado en menos de 30 días en
  este dataset. Los datos no permiten saber si fue planificado, evitable o relacionado con la
  atención recibida.
- **Sin validar fuera de este dataset.** Dividir por paciente evita la fuga de información entre
  estancias de una misma persona, pero entrenamiento y test proceden de los mismos hospitales y años
  de EE. UU. No hay validación temporal ni prueba en hospitales externos; sería un siguiente paso
  natural si hubiera datos adecuados.
- **Predice en el momento del alta.** Usa información disponible cuando el paciente se va, así que
  no sirve para usarse antes durante la estancia.
- **Equidad.** Dejar fuera `race` no elimina los indicadores indirectos: `payer_code` y la
  especialidad médica pueden llevar información socioeconómica. El rendimiento es menor en pacientes
  de 80 años o más.
- **SHAP muestra asociaciones, no causas.** Que una variable suba el riesgo predicho no significa
  necesariamente que sea una razón del reingreso.
- **Sin un ajuste exhaustivo** y basado solo en las variables de este dataset.
- **Sin uso clínico.** La API no tiene autenticación ni límite de peticiones y es una demostración,
  no un servicio reforzado para producción.

## Datos y licencia
Datos: Clore, J., Cios, K., DeShazo, J. y Strack, B. (2014). *Diabetes 130-US Hospitals for Years
1999-2008*. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J (CC BY 4.0). No está
incluido en este repositorio.

Estudio original: Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission
Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International.

Código: [Licencia MIT](LICENSE).

## Autor
Antonio Gil Mouzo · [LinkedIn](https://www.linkedin.com/in/antonio-gil-mouzo/) · [GitHub](https://github.com/agilmouzo)

Las preguntas y comentarios son bienvenidos.
EOF
