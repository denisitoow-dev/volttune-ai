"""Gestión del estado de sesión de Streamlit, carga de estilos CSS y ejecución de cálculos RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.ui.export import _formatear_resumen_amigable_chat
from app.ui.presets import PREAJUSTES_DEMO, construir_especificaciones_desde_preset
from database import EspecificacionesMoto, RecomendacionIA
from engine import generar_recomendacion_rag

RUTA_ASSETS = Path(__file__).resolve().parent.parent / "assets"
RUTA_ESTILOS_CSS = RUTA_ASSETS / "styles.css"


def _inyectar_css_minimalista() -> None:
    """Carga el archivo de estilos CSS desde app/assets/styles.css relativo a __file__ y lo inyecta en Streamlit."""
    if RUTA_ESTILOS_CSS.exists():
        css_contenido = RUTA_ESTILOS_CSS.read_text(encoding="utf-8")
        st.markdown(f"<style>\n{css_contenido}\n</style>", unsafe_allow_html=True)


def _inicializar_session_state() -> None:
    """Inicializa las claves necesarias en st.session_state."""
    if "preset_activo" not in st.session_state:
        st.session_state["preset_activo"] = "Demo 1: Enduro 72V (Calentamiento / Trialeras)"
    if "especificaciones_moto_ui" not in st.session_state:
        st.session_state["especificaciones_moto_ui"] = construir_especificaciones_desde_preset(
            st.session_state["preset_activo"]
        )
    if "resultado_rag" not in st.session_state:
        st.session_state["resultado_rag"] = None
    if "especificaciones_actuales" not in st.session_state:
        st.session_state["especificaciones_actuales"] = None
    if "sintoma_actual" not in st.session_state:
        st.session_state["sintoma_actual"] = str(
            PREAJUSTES_DEMO[st.session_state["preset_activo"]]["sintoma"]
        )
    if "historial_chat" not in st.session_state:
        st.session_state["historial_chat"] = []
    if "id_calibracion_activa" not in st.session_state:
        st.session_state["id_calibracion_activa"] = 0
    if "exigir_datos_hardware_completos" not in st.session_state:
        st.session_state["exigir_datos_hardware_completos"] = True


def _reiniciar_checklist_calibracion() -> None:
    """Incrementa el ID de calibración y limpia estados previos del checklist."""
    st.session_state["id_calibracion_activa"] = int(st.session_state.get("id_calibracion_activa", 0)) + 1
    claves_borrar = [k for k in st.session_state.keys() if str(k).startswith("chk_paso_taller_")]
    for k in claves_borrar:
        del st.session_state[k]


def invalidar_resultado_previo_ui(estado_sesion: Any = None) -> None:
    """
    Limpia inmediatamente st.session_state['resultado_rag'] y su estado asociado
    antes de ejecutar un nuevo cálculo, al cambiar de moto o cuando un cálculo falla.
    """
    state = st.session_state if estado_sesion is None else estado_sesion
    state["resultado_rag"] = None
    state["especificaciones_actuales"] = None
    state["sintoma_actual"] = ""
    state["historial_chat"] = []


def ejecutar_calculo_rag_en_sesion(
    datos_especificaciones: dict[str, Any] | EspecificacionesMoto,
    sintoma: str,
    exigir_auditoria_hw: bool = True,
    estado_sesion: Any = None,
) -> dict[str, Any]:
    """
    Invalida primero cualquier resultado previo en la sesión, valida el hardware/física
    y ejecuta generar_recomendacion_rag actualizando el estado si tiene éxito.
    """
    state = st.session_state if estado_sesion is None else estado_sesion
    invalidar_resultado_previo_ui(state)

    if isinstance(datos_especificaciones, EspecificacionesMoto):
        especificaciones_obj = datos_especificaciones
    else:
        especificaciones_obj = EspecificacionesMoto(**datos_especificaciones)

    resultado_rag = generar_recomendacion_rag(
        especificaciones=especificaciones_obj,
        sintoma=sintoma.strip(),
        top_k_casos=3,
        top_k_wiki=3,
        exigir_datos_hardware_completos=bool(exigir_auditoria_hw),
    )
    if estado_sesion is None:
        _reiniciar_checklist_calibracion()
    state["especificaciones_actuales"] = especificaciones_obj
    state["especificaciones_moto_ui"] = especificaciones_obj
    state["sintoma_actual"] = sintoma.strip()
    state["resultado_rag"] = resultado_rag
    rec_obj: RecomendacionIA = resultado_rag["recomendacion"]
    state["historial_chat"] = [
        {
            "role": "assistant",
            "content": _formatear_resumen_amigable_chat(especificaciones_obj, rec_obj),
        }
    ]
    return resultado_rag
