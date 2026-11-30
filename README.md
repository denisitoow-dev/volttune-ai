![Tests de Calidad](https://github.com/denisitoow-dev/volttune-ai/actions/workflows/ci.yml/badge.svg)

# VoltTune AI — Asistente Local de Calibración para Controladoras EV

**VoltTune AI** es una herramienta de ingeniería y soporte técnico diseñada para asistir en la parametrización de controladoras de motocicletas eléctricas (BLDC / PMSM) en taller. Combina recuperación semántica local (RAG) sobre documentación técnica e historial de configuraciones con un motor de validación determinista (*guardrails* físicos y térmicos).

> **Nota sobre el origen del proyecto y los datos:** Este repositorio nació como un prototipo académico desarrollado en equipo y ha sido adaptado como proyecto de portfolio técnico. Todos los casos históricos, telemetrías de prueba, referencias de paquetes de baterías y manuales incluidos en `data/` son **100 % sintéticos** y emplean reglas físicas simplificadas con fines demostrativos.

---

## 1. Problema y Enfoque Técnico

La puesta a punto de controladoras comerciales (**Fardriver**, **Votol**, **Sabvoton**, **Sevcon**) en vehículos eléctricos suele depender de pruebas de ensayo y error en banco o carretera y de hojas de cálculo dispersas. Un ajuste mal dimensionado en corriente de línea, corriente de fase, debilitamiento de campo (*Field Weakening*) o regeneración puede provocar cortes por BMS, bloqueos de rueda trasera o sobrecalentamiento en el bobinado del estator y la etapa MOSFET.

**VoltTune AI** aborda este flujo en cuatro capas locales sin dependencia de APIs externas:

1. **Auditoría de hardware y esquemas tipados (`database/schemas.py`):** Valida con Pydantic v2 las especificaciones del vehículo, límites declarados de BMS/controladora y coherencia térmica, vinculando cada configuración probada mediante una huella SHA-256 determinista (`hash_configuracion_probada`).
2. **Persistencia vectorial sincronizada (`database/vector_store.py`):** Indexa en **ChromaDB** los casos validados (`TUN-001` a `TUN-060`) y las secciones del manual técnico (`data/wiki_tecnica.md`) usando embeddings locales con `nomic-embed-text`. Incluye sincronización incremental por huella SHA-256, exclusión automática de casos en cuarentena y cola de recuperación ante fallos parciales.
3. **Motor RAG con guardrails físicos (`engine/rag_engine.py`):** Recupera casos similares y secciones del manual, consulta el modelo local `llama3.1` en **Ollama** (restringido estrictamente a interfaz *loopback*) y recorta cualquier parámetro fuera de la ventana física segura antes de presentarlo. Filtra citas inventadas y aplica abstención explícita cuando una consulta carece de soporte documental o excede el dominio técnico.
4. **Interfaz operativa modular en Streamlit (`app/main.py` y `app/ui/`):** Permite consultar al asistente conversacional, inspeccionar y editar el hardware del vehículo, comparar curvas de entrega de corriente en rampa de aceleración (0–1000 ms), exportar órdenes de taller (`.md` / `.json`) y registrar nuevos ajustes validados.

### Arquitectura

```mermaid
flowchart LR
    UI["Streamlit UI (app/ui)"] --> Boot{"Cold Start"}
    Boot -. "Sync SHA-256 (@st.cache_resource)" .-> Chroma[("ChromaDB<br/>60 casos + Wiki")]
    UI --> Phys["1. Ventana Física Segura<br/>(Pydantic v2)"]
    Phys --> Ret["2. Retrieval Puro<br/>(Umbral coseno + Re-ranking)"]
    Chroma --> Ret
    Ret --> LLM["3. Ollama Llama 3.1<br/>(Structured Output)"]
    Phys --> LLM
    LLM --> Guard["4. Guardrails Deterministas<br/>+ Verificación de Citas"]
    Guard --> Out["Orden de Taller<br/>(.md / SHA-256)"]
    Out -. "Write-Through + Outbox" .-> JSON[("casos_historicos.json")]
```

---

## 2. Vista Previa de la Interfaz

### Asistente Conversacional y Protocolo Guiado de Taller
Recomendación de parámetros dentro de la ventana física segura con trazabilidad documental y lista de verificación paso a paso.

![Asistente de calibración VoltTune AI](docs/screenshots/01_asistente.png)

### Auditoría de Hardware y Especificaciones del Vehículo
Configuración eléctrica del vehículo y límites declarados por componente (controladora, paquete de baterías, BMS y motor).

![Especificaciones de la motocicleta y hardware](docs/screenshots/02_motocicleta.png)

### Curvas de Entrega en Rampa y Márgenes de Hardware
Simulación de entrega de corriente de fase (0–1000 ms), barras de utilización de bus DC / fase y exportación de órdenes de taller (`.md` / `.json`).

![Curvas de respuesta de acelerador y comparativa](docs/screenshots/03_curvas.png)

### Ajuste Fino, Telemetría de Prueba y Aprendizaje Continuo
Validación física en tiempo real sobre deslizadores y registro transaccional de nuevas configuraciones probadas en taller con huella SHA-256.

![Registro de pruebas y aprendizaje continuo](docs/screenshots/04_guardar_ajuste.png)

---

## 3. Estructura del Proyecto

```text
volttune-ai/
├── .streamlit/
│   └── config.toml                # Configuración visual de Streamlit (tema claro)
├── app/
│   ├── assets/
│   │   ├── logo_volttune.svg      # Logotipo vectorial de la interfaz
│   │   └── styles.css             # Hoja de estilos CSS minimalista
│   ├── ui/
│   │   ├── __init__.py            # Fachada pública de componentes de interfaz
│   │   ├── charts.py              # Curvas de entrega de corriente en rampa (0–1000 ms)
│   │   ├── export.py              # Generación de fichas técnicas (.md) y resúmenes de chat
│   │   ├── presets.py             # Preajustes de demo, autocompletado y márgenes de hardware
│   │   ├── session.py             # Gestión de session_state, carga de CSS y ejecución RAG
│   │   ├── sidebar.py             # Barra lateral, caché de inicialización y controles
│   │   └── views.py               # Vistas de las pestañas (Asistente, Motocicleta, Curvas, Guardar ajuste)
│   └── main.py                    # Punto de entrada ligero y orquestador de pestañas en Streamlit
├── data/
│   ├── casos_historicos.json      # Dataset sintético de 60 casos de calibración (54 activos + 6 en cuarentena)
│   └── wiki_tecnica.md            # Manual técnico sintético de calibración y límites por controladora
├── database/
│   ├── __init__.py
│   ├── schemas.py                 # Modelos Pydantic v2, catálogo de controladoras y validación física
│   └── vector_store.py            # Cliente ChromaDB, sincronización SHA-256 y guardado transaccional
├── docs/
│   └── screenshots/               # Capturas de pantalla de las 4 vistas principales de la aplicación
│       ├── 01_asistente.png
│       ├── 02_motocicleta.png
│       ├── 03_curvas.png
│       └── 04_guardar_ajuste.png
├── engine/
│   ├── __init__.py
│   └── rag_engine.py              # Orquestación RAG, guardrails deterministas y verificación de citas
├── scripts/
│   └── seed_synthetic_cases.py    # Generador determinista y reproducible de los 60 casos sintéticos
├── requirements.txt               # Dependencias directas acotadas con límite superior SemVer
└── test_calidad.py                # Suite de 24 pruebas unitarias, de integración y regresión (pytest)
```

---

## 4. Requisitos e Instalación Local

El sistema funciona íntegramente en local sobre macOS, Linux o Windows.

### 3.1 Requisitos previos
- **Python 3.10+**
- **[Ollama](https://ollama.com/)** instalado y ejecutándose en local (`127.0.0.1:11434`).

Descarga los modelos requeridos para embeddings e inferencia:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1
```

### 3.2 Configuración del entorno virtual

Clona el repositorio y sitúa la terminal en la carpeta raíz (`volttune-ai`):

- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

---

## 5. Ejecución de Tests y Arranque

### Suite de pruebas automatizadas
La suite de `pytest` ejecuta 24 pruebas aisladas (utilizando directorios temporales `tmp_path`, instancias efímeras de ChromaDB y un cliente Ollama simulado en memoria para no alterar los datos del repositorio ni requerir conexión durante los tests):

```bash
pytest test_calidad.py -v
```

### Arranque de la interfaz Streamlit
```bash
streamlit run app/main.py
```

La aplicación estará disponible en `http://localhost:8501`.
