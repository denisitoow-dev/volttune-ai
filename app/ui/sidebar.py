"""Componente de barra lateral, estado de conexión y selección de motocicleta para VoltTune AI."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app.ui.presets import PREAJUSTES_DEMO, construir_especificaciones_desde_preset
from app.ui.session import (
    RUTA_ASSETS,
    ejecutar_calculo_rag_en_sesion,
    invalidar_resultado_previo_ui,
)
from database import (
    EspecificacionesMoto,
    inicializar_base_vectorial,
    obtener_estado_base_vectorial,
    recuperar_indexaciones_pendientes,
)
from engine import verificar_estado_ollama


def _mostrar_logo_svg(ruta_svg: Path) -> None:
    """Renderiza el archivo SVG del proyecto leyéndolo en UTF-8."""
    if ruta_svg.exists():
        contenido_svg = ruta_svg.read_text(encoding="utf-8")
        st.markdown(f'<div class="volttune-logo-wrap">{contenido_svg}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _sincronizar_base_vectorial_arranque(ruta_chroma: str) -> dict[str, int]:
    """Ejecuta la sincronización inicial con disco una única vez por ruta vectorial al arrancar la aplicación."""
    return inicializar_base_vectorial(forzar_reindexado=False)


def renderizar_sidebar() -> None:
    """Barra lateral minimalista sin subtítulos recargados ni exceso de iconos."""
    ruta_logo = RUTA_ASSETS / "logo_volttune.svg"

    with st.sidebar:
        _mostrar_logo_svg(ruta_logo)

        estado_ollama = verificar_estado_ollama()
        if not st.session_state.get("chroma_inicializado", False):
            try:
                import database.vector_store as _vs_mod

                _sincronizar_base_vectorial_arranque(str(_vs_mod.RUTA_CHROMA))
                st.session_state["chroma_inicializado"] = True
            except Exception as exc:
                st.error(f"Error en base de datos: {exc}")

        estado_chroma = obtener_estado_base_vectorial()
        ollama_ok = bool(
            estado_ollama["ollama_activo"]
            and estado_ollama["llm_disponible"]
            and estado_ollama["embeddings_disponible"]
        )
        chroma_ok = bool(estado_chroma["chroma_disponible"])

        dot_ollama = "volttune-dot-green" if ollama_ok else "volttune-dot-red"
        txt_ollama = "Activo" if ollama_ok else "Modo local"

        dot_chroma = "volttune-dot-green" if chroma_ok else "volttune-dot-red"
        txt_chroma = f"{estado_chroma['casos_indexados']} casos" if chroma_ok else "Sin conexión"

        st.markdown(
            f"""
            <div class="volttune-status-widget">
                <div class="volttune-status-row">
                    <span class="volttune-status-left"><span class="{dot_ollama}"></span>Motor local</span>
                    <span class="volttune-status-right">{txt_ollama}</span>
                </div>
                <div class="volttune-status-row">
                    <span class="volttune-status-left"><span class="{dot_chroma}"></span>Base de casos</span>
                    <span class="volttune-status-right">{txt_chroma}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        opciones_preset = list(PREAJUSTES_DEMO.keys())
        etiquetas_preset = {
            "Personalizado": "Personalizada",
            "Demo 1: Enduro 72V (Calentamiento / Trialeras)": "Enduro 72V · Monte y trialeras",
            "Demo 2: Reparto Urbano 60V (Falta autonomía)": "Reparto Urbano 60V · Ciudad y carga",
            "Demo 3: Deportiva 96V (Falta velocidad punta)": "Deportiva 96V · Circuito y carretera",
        }
        idx_actual = (
            opciones_preset.index(st.session_state.get("preset_activo", opciones_preset[1]))
            if st.session_state.get("preset_activo") in opciones_preset
            else 1
        )
        preset_elegido = st.selectbox(
            "Motocicleta",
            options=opciones_preset,
            index=idx_actual,
            format_func=lambda k: etiquetas_preset.get(k, k),
        )

        if preset_elegido != st.session_state.get("preset_activo"):
            st.session_state["preset_activo"] = preset_elegido
            invalidar_resultado_previo_ui()
            st.session_state["especificaciones_moto_ui"] = construir_especificaciones_desde_preset(preset_elegido)
            st.session_state["sintoma_actual"] = str(PREAJUSTES_DEMO[preset_elegido]["sintoma"])
            st.rerun()

        exigir_auditoria_hw = st.toggle(
            "Verificación completa de componentes",
            value=bool(st.session_state.get("exigir_datos_hardware_completos", True)),
            help="Comprueba que todos los límites eléctricos y térmicos de la moto estén definidos.",
        )
        if bool(exigir_auditoria_hw) != bool(st.session_state.get("exigir_datos_hardware_completos", True)):
            st.session_state["exigir_datos_hardware_completos"] = bool(exigir_auditoria_hw)
            invalidar_resultado_previo_ui()

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        if st.button("Calcular ajuste", type="primary", use_container_width=True):
            esp_activa: EspecificacionesMoto = st.session_state["especificaciones_moto_ui"]
            sintoma_def = str(
                PREAJUSTES_DEMO[st.session_state["preset_activo"]]["sintoma"]
            )
            try:
                with st.spinner("Preparando ajuste..."):
                    ejecutar_calculo_rag_en_sesion(
                        datos_especificaciones=esp_activa,
                        sintoma=sintoma_def,
                        exigir_auditoria_hw=bool(exigir_auditoria_hw),
                    )
                st.rerun()
            except Exception as exc:
                invalidar_resultado_previo_ui()
                st.error(f"No se pudo calcular: {exc}")

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if st.button("Nueva charla", use_container_width=True):
                invalidar_resultado_previo_ui()
                st.session_state["sintoma_actual"] = str(
                    PREAJUSTES_DEMO[st.session_state["preset_activo"]]["sintoma"]
                )
                st.rerun()
        with col_b2:
            if st.button("Sincronizar", use_container_width=True):
                with st.spinner("Sincronizando..."):
                    try:
                        recuperar_indexaciones_pendientes()
                        inicializar_base_vectorial(forzar_reindexado=True)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Error: {exc}")
