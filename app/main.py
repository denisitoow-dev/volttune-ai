"""
Punto de entrada ligero y orquestador de interfaz en Streamlit para VoltTune AI.

Estructura modularizada bajo `app/ui/` y `app/assets/styles.css` (paleta #00E676 y #212121):
- Barra lateral (`app/ui/sidebar.py`): "Verificación completa de componentes" y estado de servicios.
- Pestañas (`app/ui/views.py`): "Asistente", "Motocicleta" ("Especificaciones avanzadas de componentes"),
  "Curvas" y "Guardar ajuste".
- Exportación (`app/ui/export.py`): "Descargar ficha (.md)" con "Huella SHA-256 (`hash_configuracion_probada`)".
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

# Asegurar que la raíz del proyecto esté en sys.path (compatible con macOS, Linux y Windows)
RUTA_RAIZ = Path(__file__).resolve().parent.parent
if str(RUTA_RAIZ) not in sys.path:
    sys.path.insert(0, str(RUTA_RAIZ))

import streamlit as st

from app.ui import (
    CONTROLADORAS_OFICIALES,
    PREAJUSTES_DEMO,
    USOS_OBJETIVO_OFICIALES,
    _formatear_resumen_amigable_chat,
    _inicializar_session_state,
    _inyectar_css_minimalista,
    autocompletar_hardware_por_controladora,
    calcular_margenes_seguridad_hardware,
    construir_especificaciones_desde_preset,
    ejecutar_calculo_rag_en_sesion,
    generar_dataframe_curva_acelerador,
    generar_ficha_tecnica_markdown,
    invalidar_resultado_previo_ui,
    renderizar_cabecera_contexto_activo,
    renderizar_pestana_ajustes_moto,
    renderizar_pestana_aprendizaje_continuo,
    renderizar_pestana_chat,
    renderizar_pestana_comparativa_curvas,
    renderizar_pestana_explicabilidad,
    renderizar_pestana_explorador,
    renderizar_sidebar,
    renderizar_tarjetas_superiores,
)
from database import EspecificacionesMoto, RecomendacionIA

st.set_page_config(
    page_title="VoltTune AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

__all__ = [
    "CONTROLADORAS_OFICIALES",
    "PREAJUSTES_DEMO",
    "USOS_OBJETIVO_OFICIALES",
    "autocompletar_hardware_por_controladora",
    "calcular_margenes_seguridad_hardware",
    "construir_especificaciones_desde_preset",
    "generar_dataframe_curva_acelerador",
    "generar_ficha_tecnica_markdown",
    "_formatear_resumen_amigable_chat",
    "invalidar_resultado_previo_ui",
    "ejecutar_calculo_rag_en_sesion",
    "renderizar_sidebar",
    "renderizar_cabecera_contexto_activo",
    "renderizar_tarjetas_superiores",
    "renderizar_pestana_explicabilidad",
    "renderizar_pestana_chat",
    "renderizar_pestana_ajustes_moto",
    "renderizar_pestana_comparativa_curvas",
    "renderizar_pestana_aprendizaje_continuo",
    "renderizar_pestana_explorador",
    "main",
]


def main() -> None:
    """Orquesta el ciclo de renderizado de la interfaz web en Streamlit."""
    _inyectar_css_minimalista()
    _inicializar_session_state()
    renderizar_sidebar()

    esp_activa: EspecificacionesMoto = (
        st.session_state.get("especificaciones_actuales")
        or st.session_state["especificaciones_moto_ui"]
    )
    resultado_rag: dict[str, Any] | None = st.session_state.get("resultado_rag")
    recomendacion_activa: RecomendacionIA | None = (
        resultado_rag["recomendacion"] if resultado_rag is not None else None
    )
    sintoma_actual: str = str(st.session_state.get("sintoma_actual", ""))

    renderizar_cabecera_contexto_activo(esp_activa)

    tab_chat, tab_ajustes, tab_curvas, tab_aprendizaje = st.tabs(
        [
            "Asistente",
            "Motocicleta",
            "Curvas",
            "Guardar ajuste",
        ]
    )

    with tab_chat:
        renderizar_pestana_chat(esp_activa, recomendacion_activa)
    with tab_ajustes:
        renderizar_pestana_ajustes_moto()
    with tab_curvas:
        renderizar_pestana_comparativa_curvas(esp_activa, resultado_rag)
    with tab_aprendizaje:
        renderizar_pestana_aprendizaje_continuo(esp_activa, sintoma_actual, recomendacion_activa)


if __name__ == "__main__":
    main()
