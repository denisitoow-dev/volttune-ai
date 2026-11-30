"""
Interfaz minimalista en Streamlit para VoltTune AI.
Asistente técnico de calibración de controladoras para motocicletas eléctricas con datos sintéticos.
"""

from __future__ import annotations

from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any

# Asegurar que la raíz del proyecto esté en sys.path (compatible con macOS y Windows)
RUTA_RAIZ = Path(__file__).resolve().parent.parent
if str(RUTA_RAIZ) not in sys.path:
    sys.path.insert(0, str(RUTA_RAIZ))

import pandas as pd
import streamlit as st

from database import (
    CATALOGO_LIMITES_CONTROLADORAS,
    CasoTuning,
    ErrorDatosHardwareIncompletos,
    ErrorValidacionFisica,
    EspecificacionesMoto,
    MedicionesPruebaTaller,
    ParametrosControladora,
    RecomendacionIA,
    calcular_hash_configuracion,
    calcular_ventana_fisica_segura,
    cargar_casos_json,
    guardar_nuevo_caso_aprendido,
    inicializar_base_vectorial,
    obtener_estado_base_vectorial,
    obtener_estado_persistencia_caso,
    obtener_ruta_raiz,
    recuperar_indexaciones_pendientes,
    validar_restricciones_fisicas,
    verificar_criterios_caso_validado,
)
from engine import (
    MODELO_LLM,
    aplicar_guardrails_fisicos,
    consultar_asistente_chat,
    es_peticion_imposible_o_ajena,
    generar_recomendacion_rag,
    sincronizar_texto_con_parametros_finales,
    verificar_coherencia_texto_y_parametros,
    verificar_estado_ollama,
)

st.set_page_config(
    page_title="VoltTune AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inyectar_css_minimalista() -> None:
    """
    Inyecta un sistema de diseño limpio e intuitivo inspirado en Apple / Claude / ChatGPT,
    sin iconos estridentes y con contraste garantizado en cualquier modo del navegador.
    """
    st.markdown(
        """
        <style>
        /* 1. Variables base claras y tipografía estilo Apple/Claude */
        :root, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
        [data-testid="stSidebar"], [data-testid="stBottom"] {
            color-scheme: light !important;
            --text-color: #1D1D1F !important;
            --background-color: #FFFFFF !important;
            --secondary-background-color: #F5F5F7 !important;
            --primary-color: #00C853 !important;
            font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', 'Segoe UI', Roboto, sans-serif !important;
            color: #1D1D1F !important;
            -webkit-font-smoothing: antialiased;
        }

        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #FFFFFF !important;
            color: #1D1D1F !important;
        }
        header[data-testid="stHeader"] {
            background-color: rgba(255, 255, 255, 0.88) !important;
            backdrop-filter: blur(12px);
            border-bottom: 1px solid #F0F0F2 !important;
        }
        header[data-testid="stHeader"] * {
            color: #1D1D1F !important;
        }
        .block-container {
            padding-top: 3.4rem !important;
            padding-bottom: 4.5rem !important;
            max-width: 820px !important;
        }

        /* 2. Texto y código inline limpios */
        h1, h2, h3, h4, h5, h6,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] span,
        [data-testid="stWidgetLabel"] p,
        label {
            color: #1D1D1F !important;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        [data-testid="stCaptionContainer"] span {
            color: #6E6E73 !important;
            font-size: 0.81rem !important;
        }
        [data-testid="stMarkdownContainer"] code {
            background-color: #F5F5F7 !important;
            color: #1D1D1F !important;
            padding: 2px 6px !important;
            border-radius: 5px !important;
            border: none !important;
            font-size: 0.85em !important;
        }

        /* 3. Barra lateral sobria estilo Claude/ChatGPT (#F9F9FB) */
        [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
            background-color: #F9F9FB !important;
            border-right: 1px solid #E8E8ED !important;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.4rem !important;
            padding-left: 1.1rem !important;
            padding-right: 1.1rem !important;
        }
        .volttune-logo-wrap {
            max-width: 210px;
            margin-bottom: 14px;
        }

        /* 4. Estado compacto en 1 línea */
        .volttune-status-widget {
            background-color: #FFFFFF;
            border: 1px solid #E8E8ED;
            border-radius: 10px;
            padding: 8px 12px;
            margin: 4px 0 16px 0;
        }
        .volttune-status-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 3px 0;
            font-size: 0.77rem;
            white-space: nowrap;
        }
        .volttune-status-left {
            display: inline-flex;
            align-items: center;
            font-weight: 500;
            color: #1D1D1F;
        }
        .volttune-status-right {
            color: #6E6E73;
            font-size: 0.74rem;
        }
        .volttune-dot-green {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #00C853;
            margin-right: 7px;
        }
        .volttune-dot-red {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #FF3B30;
            margin-right: 7px;
        }

        /* 5. Inputs y selectores estilo Apple */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"],
        [data-baseweb="textarea"] {
            background-color: #FFFFFF !important;
            color: #1D1D1F !important;
            border: 1px solid #D2D2D7 !important;
            border-radius: 10px !important;
        }
        [data-baseweb="select"] *,
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea {
            color: #1D1D1F !important;
            -webkit-text-fill-color: #1D1D1F !important;
            background-color: transparent !important;
        }
        [data-baseweb="popover"] *, [role="listbox"] * {
            background-color: #FFFFFF !important;
            color: #1D1D1F !important;
        }

        /* 6. Cabecera discreta de Moto Activa */
        .volttune-context-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            background: #F5F5F7;
            border-radius: 10px;
            padding: 9px 14px;
            margin-bottom: 12px;
        }
        .volttune-context-title {
            font-size: 0.85rem;
            font-weight: 500;
            color: #1D1D1F !important;
            margin: 0;
        }
        .volttune-pill-active {
            background-color: #E8F8EE !important;
            color: #065F46 !important;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
        }

        /* 7. Pestañas tipo Segmented Control de Apple */
        .stTabs [data-baseweb="tab-list"] {
            gap: 4px !important;
            background-color: #F5F5F7 !important;
            padding: 4px !important;
            border-radius: 10px !important;
            border: none !important;
        }
        .stTabs [data-baseweb="tab-border"],
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 7px !important;
            padding: 6px 16px !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            color: #6E6E73 !important;
            background-color: transparent !important;
            border: none !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #1D1D1F !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
        }

        /* 8. Mensajes de Chat sin avatares infantiles de robot y con lectura limpia */
        [data-testid="stChatMessageAvatarUser"],
        [data-testid="stChatMessageAvatarAssistant"],
        [data-testid="chatAvatarIcon-user"],
        [data-testid="chatAvatarIcon-assistant"] {
            display: none !important;
        }
        [data-testid="stChatMessage"] {
            background-color: transparent !important;
            border: none !important;
            border-bottom: 1px solid #F2F2F5 !important;
            border-radius: 0 !important;
            padding: 16px 4px !important;
            margin-bottom: 4px !important;
            box-shadow: none !important;
        }
        [data-testid="stChatMessage"] p {
            color: #1D1D1F !important;
            font-size: 0.96rem !important;
            line-height: 1.62 !important;
        }

        /* 9. Barra de Prompt inferior estilo ChatGPT / Claude */
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] {
            background-color: #FFFFFF !important;
        }
        [data-testid="stChatInput"] {
            background-color: #F4F4F5 !important;
            border: 1px solid #E4E4E7 !important;
            border-radius: 24px !important;
            padding: 3px 8px !important;
            box-shadow: 0 2px 12px rgba(0, 0, 0, 0.04) !important;
        }
        [data-testid="stChatInput"] > div {
            background-color: transparent !important;
            border: none !important;
        }
        [data-testid="stChatInput"] textarea {
            color: #1D1D1F !important;
            -webkit-text-fill-color: #1D1D1F !important;
            background-color: transparent !important;
            font-size: 0.93rem !important;
        }
        [data-testid="stChatInput"] textarea::placeholder {
            color: #86868B !important;
            -webkit-text-fill-color: #86868B !important;
        }
        [data-testid="stChatInputSubmitButton"] {
            background-color: #212121 !important;
            color: #00E676 !important;
            border-radius: 50% !important;
        }
        [data-testid="stChatInputSubmitButton"] svg {
            fill: #00E676 !important;
            color: #00E676 !important;
        }

        /* 10. Botones sobrios */
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 999px !important;
            font-size: 0.81rem !important;
            font-weight: 500 !important;
            padding: 0.42rem 0.9rem !important;
            transition: all 0.15s ease !important;
        }
        .stButton > button[kind="primary"] {
            background-color: #212121 !important;
            color: #FFFFFF !important;
            border: 1px solid #212121 !important;
            border-radius: 10px !important;
        }
        .stButton > button[kind="primary"] p,
        .stButton > button[kind="primary"] span {
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #333336 !important;
        }
        .stButton > button[kind="secondary"],
        .stDownloadButton > button {
            background-color: #FFFFFF !important;
            color: #1D1D1F !important;
            border: 1px solid #E5E5EA !important;
            box-shadow: none !important;
        }
        .stButton > button[kind="secondary"] p,
        .stButton > button[kind="secondary"] span,
        .stDownloadButton > button p,
        .stDownloadButton > button span {
            color: #1D1D1F !important;
        }
        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button:hover {
            background-color: #F5F5F7 !important;
            border-color: #D2D2D7 !important;
        }

        /* 11. Tarjetas de parámetros limpias y sin ruido */
        [data-testid="stMetric"] {
            background-color: #F9F9FB !important;
            border: 1px solid #ECECEF !important;
            border-radius: 12px !important;
            padding: 12px 14px !important;
        }
        [data-testid="stMetricLabel"] p {
            color: #6E6E73 !important;
            font-size: 0.76rem !important;
            font-weight: 500 !important;
        }
        [data-testid="stMetricValue"] div {
            color: #1D1D1F !important;
            font-size: 1.25rem !important;
            font-weight: 600 !important;
        }
        [data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid #ECECEF !important;
            border-radius: 12px !important;
            margin-top: 8px !important;
            margin-bottom: 8px !important;
        }
        [data-testid="stExpander"] summary p {
            color: #1D1D1F !important;
            font-size: 0.85rem !important;
            font-weight: 500 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def autocompletar_hardware_por_controladora(
    tipo_controladora: str,
    voltaje_nominal_v: int,
    capacidad_bateria_ah: int,
    potencia_motor_kw: float = 5.0,
) -> dict[str, Any]:
    """
    Calcula y autorrellena las referencias y límites de hardware a partir de
    CATALOGO_LIMITES_CONTROLADORAS, el voltaje y la batería.
    Garantiza que EspecificacionesMoto.datos_hardware_completos() devuelva (True, []).
    """
    cat = CATALOGO_LIMITES_CONTROLADORAS.get(tipo_controladora) or CATALOGO_LIMITES_CONTROLADORAS["Votol EM-150"]
    v_nom = int(voltaje_nominal_v)
    cap_ah = int(capacidad_bateria_ah)
    pot_kw = float(potencia_motor_kw)

    ref_ctrl = str(cat.get("referencia_oficial", f"{tipo_controladora} Rev.A"))
    quimica = "LFP" if v_nom == 60 else "NCM"
    celdas_s = max(10, round(v_nom / (3.2 if quimica == "LFP" else 3.6)))
    i_bus_ctrl = int(cat.get("corriente_bus_max_a", 150))
    i_fase_ctrl = int(cat.get("corriente_fase_max_a", 350))
    i_regen_ctrl = int(cat.get("corriente_regen_max_a", 55))
    dur_pico_s = int(cat.get("duracion_pico_max_s", 10))
    temp_ctrl_c = float(cat.get("temperatura_max_controladora_c", 85.0))

    i_desc_bms = min(i_bus_ctrl, max(50, int(round(cap_ah * 2.0))))
    min_pot_a = int((0.75 * pot_kw * 1000.0) / max(36, v_nom)) + 5
    if i_desc_bms < min_pot_a:
        i_desc_bms = min(i_bus_ctrl, max(i_desc_bms, min_pot_a))

    i_regen_bms = min(i_regen_ctrl, max(25, int(round(cap_ah * 0.75))))
    v_max_abs = float(cat.get("voltaje_max_absoluto_v", v_nom * 1.18))
    v_max_pack = round(min(v_max_abs, round(v_nom * 1.167, 1)), 1)
    if v_max_pack <= v_nom:
        v_max_pack = float(v_nom + 6.0)

    talla_motor = int(max(30, min(90, round(pot_kw * 8))))
    return {
        "referencia_controladora_rev": ref_ctrl,
        "referencia_bateria_rev": f"VoltPack-{v_nom}V{cap_ah}Ah-{quimica} Rev.A",
        "referencia_bms_rev": f"ANT-BMS-{celdas_s}S{max(100, i_desc_bms)}A Rev.3",
        "referencia_motor_rev": f"QS138-{talla_motor}H-V3 Rev.B",
        "voltaje_max_pack_v": v_max_pack,
        "corriente_descarga_continua_max_a": int(i_desc_bms),
        "corriente_carga_regen_max_a": int(i_regen_bms),
        "corriente_bus_controladora_max_a": int(i_bus_ctrl),
        "corriente_fase_controladora_max_a": int(i_fase_ctrl),
        "duracion_pico_max_s": int(dur_pico_s),
        "temperatura_max_motor_c": 105.0,
        "temperatura_max_controladora_c": float(temp_ctrl_c),
    }


def calcular_margenes_seguridad_hardware(
    especificaciones: EspecificacionesMoto,
    parametros: ParametrosControladora,
) -> dict[str, float | int]:
    """Calcula el porcentaje de utilización de los límites máximos de hardware."""
    cat = CATALOGO_LIMITES_CONTROLADORAS.get(especificaciones.tipo_controladora) or {}
    cotas_dc = [
        c
        for c in (
            especificaciones.corriente_descarga_continua_max_a,
            especificaciones.corriente_bus_controladora_max_a,
            cat.get("corriente_bus_max_a"),
        )
        if c is not None and int(c) > 0
    ]
    limite_dc_max = int(min(cotas_dc)) if cotas_dc else max(100, parametros.corriente_bateria_max_a)

    cotas_fase = [
        c
        for c in (
            especificaciones.corriente_fase_controladora_max_a,
            cat.get("corriente_fase_max_a"),
        )
        if c is not None and int(c) > 0
    ]
    limite_fase_max = int(min(cotas_fase)) if cotas_fase else max(300, parametros.corriente_fase_max_a)

    uso_dc_pct = round((parametros.corriente_bateria_max_a / limite_dc_max) * 100.0, 1)
    uso_fase_pct = round((parametros.corriente_fase_max_a / limite_fase_max) * 100.0, 1)

    return {
        "limite_dc_max_a": limite_dc_max,
        "uso_dc_pct": uso_dc_pct,
        "limite_fase_max_a": limite_fase_max,
        "uso_fase_pct": uso_fase_pct,
    }


def generar_dataframe_curva_acelerador(
    param_ia: ParametrosControladora,
    param_hist: ParametrosControladora,
    id_hist: str = "Caso Histórico",
) -> pd.DataFrame:
    """Genera un DataFrame con la curva de entrega de corriente de fase (0 a 1000 ms)."""
    tiempos_ms = list(range(0, 1025, 25))

    def _curva_fase(t_ms: int, rampa_ms: int, fase_max_a: int) -> float:
        if t_ms <= 0:
            return 0.0
        if t_ms >= rampa_ms:
            return float(fase_max_a)
        progreso = t_ms / float(max(1, rampa_ms))
        factor_suave = 0.5 * (1.0 - math.cos(math.pi * progreso))
        return round(float(fase_max_a) * factor_suave, 1)

    col_ia = "Recomendación IA (A)"
    col_hist = f"Caso Histórico ({id_hist}) (A)"
    filas = []
    for t in tiempos_ms:
        filas.append(
            {
                "Tiempo (ms)": t,
                col_ia: _curva_fase(t, param_ia.rampa_acelerador_ms, param_ia.corriente_fase_max_a),
                col_hist: _curva_fase(t, param_hist.rampa_acelerador_ms, param_hist.corriente_fase_max_a),
            }
        )
    return pd.DataFrame(filas).set_index("Tiempo (ms)")


def generar_ficha_tecnica_markdown(
    especificaciones: EspecificacionesMoto,
    recomendacion: RecomendacionIA,
    sintoma: str = "",
    tecnico: str = "Técnico de Taller",
) -> str:
    """Genera el informe de Orden de Taller en formato Markdown (.md) listo para descarga."""
    p = recomendacion.parametros_recomendados
    hash_sha256 = calcular_hash_configuracion(especificaciones, p)
    margenes = calcular_margenes_seguridad_hardware(especificaciones, p)
    try:
        ventana = calcular_ventana_fisica_segura(especificaciones, exigir_datos_hardware_completos=False)
        txt_ventana = (
            f"- **Corriente Batería Máx:** `{ventana['corriente_bateria_max_a'][0]} A – {ventana['corriente_bateria_max_a'][1]} A`\n"
            f"- **Corriente Fase HW:** `{ventana['corriente_fase_hw_max_a'][0]} A – {ventana['corriente_fase_hw_max_a'][1]} A`\n"
            f"- **Field Weakening:** `{ventana['field_weakening_pct'][0]} % – {ventana['field_weakening_pct'][1]} %`\n"
            f"- **Rampa Acelerador:** `{ventana['rampa_acelerador_ms'][0]} ms – {ventana['rampa_acelerador_ms'][1]} ms`\n"
            f"- **Frenada Regenerativa:** `{ventana['frenada_regenerativa_pct'][0]} % – {ventana['frenada_regenerativa_pct'][1]} %`"
        )
    except Exception as exc:
        txt_ventana = f"- No disponible: {exc}"

    pasos_md = "\n".join([f"- [ ] {paso}" for paso in recomendacion.pasos_guiados_tecnico])
    casos_str = ", ".join(recomendacion.casos_referencia_ids) or "Ninguno"
    wiki_str = ", ".join(recomendacion.secciones_wiki_citadas) or "Ninguna"
    bloque_motivo = (
        f"- **Motivo de Bloqueo / Abstención:** {recomendacion.motivo_bloqueo_o_abstencion}\n"
        if recomendacion.motivo_bloqueo_o_abstencion
        else ""
    )

    return (
        f"# ORDEN DE TALLER Y FICHA TÉCNICA DE AJUSTE — VOLTTUNE AI (PROTOTIPO CON DATOS SINTÉTICOS)\n\n"
        f"- **Naturaleza del Sistema:** Prototipo académico con datos sintéticos y reglas físicas simplificadas\n"
        f"- **Fecha de emisión:** `{date.today().isoformat()}`\n"
        f"- **Técnico Responsable:** {tecnico}\n"
        f"- **Huella SHA-256 (`hash_configuracion_probada`):** `{hash_sha256}`\n"
        f"- **Estado de Aplicabilidad:** `{'APLICABLE EN PROTOTIPO' if (recomendacion.recomendacion_aplicable and not recomendacion.abstencion) else 'BLOQUEADO / ABSTENCIÓN'}`\n"
        f"{bloque_motivo}\n"
        f"---\n\n"
        f"## 1. Especificaciones del Vehículo y Hardware Declarado\n"
        f"- **Modelo de Motocicleta:** {especificaciones.modelo_moto}\n"
        f"- **Arquitectura Eléctrica:** {especificaciones.voltaje_nominal_v} V / {especificaciones.capacidad_bateria_ah} Ah "
        f"(Tensión máx. pack: {especificaciones.voltaje_max_pack_v} V)\n"
        f"- **Motor Eléctrico:** {especificaciones.potencia_motor_kw} kW (`{especificaciones.referencia_motor_rev}`)\n"
        f"- **Controladora:** {especificaciones.tipo_controladora} (`{especificaciones.referencia_controladora_rev}`)\n"
        f"- **Batería y BMS:** `{especificaciones.referencia_bateria_rev}` / `{especificaciones.referencia_bms_rev}`\n"
        f"- **Límites Declarados:** Descarga BMS `{especificaciones.corriente_descarga_continua_max_a} A` | "
        f"Bus Controladora `{especificaciones.corriente_bus_controladora_max_a} A` | "
        f"Fase Controladora `{especificaciones.corriente_fase_controladora_max_a} A` | "
        f"Regen Máx `{especificaciones.corriente_carga_regen_max_a} A`\n"
        f"- **Perfil de Uso / Peso:** {especificaciones.uso_objetivo} ({especificaciones.peso_piloto_carga_kg} kg)\n"
        f"- **Síntoma Reportado:** {sintoma or 'Calibración estándar'}\n\n"
        f"## 2. Parámetros Recomendados y Margen de Hardware\n"
        f"- **Corriente de Batería Máx (`corriente_bateria_max_a`):** `{p.corriente_bateria_max_a} A` "
        f"({margenes['uso_dc_pct']}% del límite DC de {margenes['limite_dc_max_a']} A)\n"
        f"- **Corriente de Fase Máx (`corriente_fase_max_a`):** `{p.corriente_fase_max_a} A` "
        f"({margenes['uso_fase_pct']}% del límite de Fase de {margenes['limite_fase_max_a']} A)\n"
        f"- **Field Weakening (`field_weakening_pct`):** `{p.field_weakening_pct} %`\n"
        f"- **Rampa de Acelerador (`rampa_acelerador_ms`):** `{p.rampa_acelerador_ms} ms`\n"
        f"- **Frenada Regenerativa (`frenada_regenerativa_pct`):** `{p.frenada_regenerativa_pct} %`\n\n"
        f"## 3. Ventana Física Segura Calculada (Simplificación Física Académica)\n"
        f"{txt_ventana}\n\n"
        f"## 4. Fuentes Documentales RAG Verificadas\n"
        f"- **Casos Sintéticos Citados:** {casos_str}\n"
        f"- **Secciones de la Wiki Citadas:** {wiki_str}\n\n"
        f"## 5. Justificación Técnica\n"
        f"{recomendacion.justificacion_tecnica}\n\n"
        f"## 6. Checklist de Protocolo Guiado de Taller\n"
        f"{pasos_md}\n"
    )


def _formatear_resumen_amigable_chat(
    especificaciones: EspecificacionesMoto,
    recomendacion: RecomendacionIA,
) -> str:
    """
    Genera una respuesta conversacional breve y natural (en párrafo fluido, sin listas ni tecnicismos)
    tal como respondería una persona en una conversación.
    """
    if recomendacion.abstencion or not recomendacion.recomendacion_aplicable:
        motivo = (recomendacion.motivo_bloqueo_o_abstencion or "").strip()
        if motivo and not any(k in motivo.upper() for k in ("ABSTENCIÓN", "BLOQUEO", "ERROR")):
            return motivo
        return (
            "Con lo que me has pedido no te puedo preparar un ajuste para la moto. "
            "Cuéntame qué te gustaría mejorar al conducirla —como que salga más suave, que tenga más fuerza "
            "en las cuestas o que gaste menos batería— y lo vemos enseguida."
        )

    p = recomendacion.parametros_recomendados
    return (
        f"¡Listo! Para que tu {especificaciones.modelo_moto} vaya fina en un uso {especificaciones.uso_objetivo.lower()}, "
        f"te recomiendo dejar la corriente máxima de batería en {p.corriente_bateria_max_a} A y la corriente de fase del motor "
        f"en {p.corriente_fase_max_a} A. Si además ponemos una rampa del acelerador de {p.rampa_acelerador_ms} ms, "
        f"un {p.field_weakening_pct} % de debilitamiento de campo y un {p.frenada_regenerativa_pct} % de frenada regenerativa, "
        f"vas a notar la moto mucho más equilibrada y sin problemas de calentamiento. Aquí debajo tienes los valores y cómo aplicarlos paso a paso."
    )


PREAJUSTES_DEMO: dict[str, dict[str, Any]] = {
    "Personalizado": {
        "modelo_moto": "VoltTune Urban 5kW",
        "voltaje_nominal_v": 72,
        "capacidad_bateria_ah": 60,
        "potencia_motor_kw": 5.0,
        "tipo_controladora": "Votol EM-150",
        "uso_objetivo": "Urbano / Eficiencia",
        "peso_piloto_carga_kg": 80,
        **autocompletar_hardware_por_controladora("Votol EM-150", 72, 60, 5.0),
        "sintoma": (
            "El cliente nota tirones bruscos al abrir gas en rotondas mojadas y busca "
            "maximizar la autonomía urbana sin calentar el motor."
        ),
    },
    "Demo 1: Enduro 72V (Calentamiento / Trialeras)": {
        "modelo_moto": "VoltTune Enduro Pro 8kW",
        "voltaje_nominal_v": 72,
        "capacidad_bateria_ah": 75,
        "potencia_motor_kw": 8.0,
        "tipo_controladora": "Fardriver ND72300",
        "uso_objetivo": "Enduro / Off-road",
        "peso_piloto_carga_kg": 85,
        **autocompletar_hardware_por_controladora("Fardriver ND72300", 72, 75, 8.0),
        "sintoma": (
            "Falta de golpe de gas instantáneo para subir escalones de piedra en trialera, "
            "calentamiento en subidas lentas y bloqueo de rueda trasera al cortar gas en tierra suelta."
        ),
    },
    "Demo 2: Reparto Urbano 60V (Falta autonomía)": {
        "modelo_moto": "VoltTune Cargo Delivery 4kW",
        "voltaje_nominal_v": 60,
        "capacidad_bateria_ah": 55,
        "potencia_motor_kw": 4.0,
        "tipo_controladora": "Sabvoton SVMC72150",
        "uso_objetivo": "Carga / Reparto",
        "peso_piloto_carga_kg": 130,
        **autocompletar_hardware_por_controladora("Sabvoton SVMC72150", 60, 55, 4.0),
        "sintoma": (
            "Flota de reparto con baúl cargado: falta autonomía en turnos de tarde, "
            "arrancadas bruscas en semáforos y desgaste excesivo de pastillas de freno."
        ),
    },
    "Demo 3: Deportiva 96V (Falta velocidad punta)": {
        "modelo_moto": "VoltTune HyperTrack 15kW",
        "voltaje_nominal_v": 96,
        "capacidad_bateria_ah": 70,
        "potencia_motor_kw": 15.0,
        "tipo_controladora": "Sevcon Gen4 Size6",
        "uso_objetivo": "Deportivo / Aceleración",
        "peso_piloto_carga_kg": 82,
        **autocompletar_hardware_por_controladora("Sevcon Gen4 Size6", 96, 70, 15.0),
        "sintoma": (
            "El piloto solicita máxima aceleración saliendo de curva y estirar la velocidad "
            "punta en recta sin entrar en derating térmico antes de 20 minutos."
        ),
    },
}


def construir_especificaciones_desde_preset(nombre_preset: str) -> EspecificacionesMoto:
    """Construye y valida una instancia de EspecificacionesMoto a partir de un nombre en PREAJUSTES_DEMO."""
    if nombre_preset not in PREAJUSTES_DEMO:
        raise KeyError(f"Preajuste no encontrado: {nombre_preset}")
    datos = {k: v for k, v in PREAJUSTES_DEMO[nombre_preset].items() if k != "sintoma"}
    return EspecificacionesMoto(**datos)


USOS_OBJETIVO_OFICIALES = [
    "Urbano / Eficiencia",
    "Deportivo / Aceleración",
    "Enduro / Off-road",
    "Carga / Reparto",
    "Mixto / Touring",
]

CONTROLADORAS_OFICIALES = [
    "Fardriver ND72300",
    "Fardriver ND96530",
    "Votol EM-150",
    "Sabvoton SVMC72150",
    "Sevcon Gen4 Size6",
    "Sevcon Gen4",
    "Otra (Especificar manualmente)",
]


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


def _reiniciar_checklist_calibracion() -> None:
    """Incrementa el ID de calibración y limpia estados previos del checklist."""
    st.session_state["id_calibracion_activa"] = int(st.session_state.get("id_calibracion_activa", 0)) + 1
    claves_borrar = [k for k in st.session_state.keys() if str(k).startswith("chk_paso_taller_")]
    for k in claves_borrar:
        del st.session_state[k]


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
    ruta_logo = obtener_ruta_raiz() / "app" / "assets" / "logo_volttune.svg"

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


def renderizar_cabecera_contexto_activo(especificaciones: EspecificacionesMoto) -> None:
    """Muestra en la parte superior una barra discreta con el modelo de motocicleta activo."""
    hw_ok, _ = especificaciones.datos_hardware_completos()
    etiqueta_hw = "Lista" if hw_ok else "Incompleta"
    st.markdown(
        f"""
        <div class="volttune-context-bar">
            <p class="volttune-context-title">
                <b>{especificaciones.modelo_moto}</b> · {especificaciones.voltaje_nominal_v}V {especificaciones.capacidad_bateria_ah}Ah · {especificaciones.tipo_controladora} · <span style="color:#6E6E73;">{especificaciones.uso_objetivo}</span>
            </p>
            <span class="volttune-pill-active">{etiqueta_hw}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def renderizar_tarjetas_superiores(
    especificaciones: EspecificacionesMoto,
    resultado_rag: dict[str, Any],
    prefijo_key: str = "top",
    mostrar_descargas: bool = False,
) -> None:
    """Renderiza de forma limpia y sobria las 5 tarjetas de parámetros recomendados solo cuando el ajuste es aplicable."""
    recomendacion: RecomendacionIA = resultado_rag["recomendacion"]
    casos_recuperados: list[dict] = resultado_rag["casos_recuperados"]
    sintoma_actual = str(st.session_state.get("sintoma_actual", ""))

    if recomendacion.abstencion or not recomendacion.recomendacion_aplicable:
        if mostrar_descargas:
            st.info(
                "Todavía no hay un ajuste aplicable para mostrar. Cuéntame en el Asistente qué quieres "
                "mejorar en la moto para calcular los valores."
            )
        return

    p_rec = recomendacion.parametros_recomendados
    hash_configuracion = calcular_hash_configuracion(especificaciones, p_rec)
    caso_top: CasoTuning | None = casos_recuperados[0]["caso"] if casos_recuperados else None
    p_hist = caso_top.parametros_optimos if caso_top else p_rec

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(
        "Batería",
        f"{p_rec.corriente_bateria_max_a} A",
        delta=f"{p_rec.corriente_bateria_max_a - p_hist.corriente_bateria_max_a:+d} A",
    )
    col2.metric(
        "Fuerza motor",
        f"{p_rec.corriente_fase_max_a} A",
        delta=f"{p_rec.corriente_fase_max_a - p_hist.corriente_fase_max_a:+d} A",
    )
    col3.metric(
        "Velocidad punta",
        f"{p_rec.field_weakening_pct} %",
        delta=f"{p_rec.field_weakening_pct - p_hist.field_weakening_pct:+d} %",
    )
    col4.metric(
        "Respuesta de gas",
        f"{p_rec.rampa_acelerador_ms} ms",
        delta=f"{p_rec.rampa_acelerador_ms - p_hist.rampa_acelerador_ms:+d} ms",
    )
    col5.metric(
        "Retención",
        f"{p_rec.frenada_regenerativa_pct} %",
        delta=f"{p_rec.frenada_regenerativa_pct - p_hist.frenada_regenerativa_pct:+d} %",
    )

    if mostrar_descargas:
        margenes = calcular_margenes_seguridad_hardware(especificaciones, p_rec)
        uso_dc_pct = float(margenes["uso_dc_pct"])
        uso_fase_pct = float(margenes["uso_fase_pct"])
        lim_dc_a = int(margenes["limite_dc_max_a"])
        lim_fase_a = int(margenes["limite_fase_max_a"])

        col_bar1, col_bar2 = st.columns(2)
        with col_bar1:
            st.progress(
                min(1.0, max(0.0, uso_dc_pct / 100.0)),
                text=f"Uso de batería: {uso_dc_pct:.0f}% — {p_rec.corriente_bateria_max_a} A de {lim_dc_a} A",
            )
        with col_bar2:
            st.progress(
                min(1.0, max(0.0, uso_fase_pct / 100.0)),
                text=f"Uso de controladora: {uso_fase_pct:.0f}% — {p_rec.corriente_fase_max_a} A de {lim_fase_a} A",
            )

        col_dl_md, col_dl_json = st.columns(2)
        nombre_slug = especificaciones.modelo_moto.lower().replace(" ", "_")
        with col_dl_md:
            ficha_md = generar_ficha_tecnica_markdown(
                especificaciones=especificaciones,
                recomendacion=recomendacion,
                sintoma=sintoma_actual,
                tecnico="Técnico de Taller",
            )
            st.download_button(
                label="Descargar ficha (.md)",
                data=ficha_md.encode("utf-8"),
                file_name=f"orden_taller_{nombre_slug}_{hash_configuracion[:8]}.md",
                mime="text/markdown",
                use_container_width=True,
                key=f"{prefijo_key}_dl_md",
            )
        with col_dl_json:
            payload_orden_json = {
                "naturaleza_sistema": "Prototipo académico con datos sintéticos y reglas físicas simplificadas",
                "fecha": date.today().isoformat(),
                "tecnico": "Técnico de Taller",
                "huella_sha256": hash_configuracion,
                "hash_configuracion_probada": hash_configuracion,
                "especificaciones": especificaciones.model_dump(mode="json"),
                "recomendacion": recomendacion.model_dump(mode="json"),
            }
            st.download_button(
                label="Exportar datos (.json)",
                data=json.dumps(payload_orden_json, indent=2, ensure_ascii=False).encode("utf-8"),
                file_name=f"orden_taller_{nombre_slug}_{hash_configuracion[:8]}.json",
                mime="application/json",
                use_container_width=True,
                key=f"{prefijo_key}_dl_json",
            )


def renderizar_pestana_explicabilidad(
    recomendacion: RecomendacionIA,
    casos_recuperados: list[dict],
    wiki_recuperada: list[dict],
    prefijo_key: str = "exp",
) -> None:
    """Muestra en un único desplegable discreto los pasos de aplicación sin tecnicismos ni paréntesis."""
    if recomendacion.abstencion or not recomendacion.recomendacion_aplicable or not recomendacion.pasos_guiados_tecnico:
        return

    id_cal = int(st.session_state.get("id_calibracion_activa", 0))
    with st.expander("Cómo aplicar este ajuste paso a paso", expanded=False):
        st.markdown("**Pasos a seguir**")
        for idx, paso in enumerate(recomendacion.pasos_guiados_tecnico, start=1):
            st.checkbox(paso, key=f"chk_paso_taller_{prefijo_key}_{id_cal}_{idx}")

        if casos_recuperados:
            st.divider()
            st.markdown("**Motos similares de referencia**")
            for item in casos_recuperados:
                c: CasoTuning = item["caso"]
                st.caption(
                    f"{c.especificaciones.modelo_moto} — "
                    f"Batería {c.parametros_optimos.corriente_bateria_max_a} A · "
                    f"Fuerza motor {c.parametros_optimos.corriente_fase_max_a} A · "
                    f"Respuesta gas {c.parametros_optimos.rampa_acelerador_ms} ms · "
                    f"Retención {c.parametros_optimos.frenada_regenerativa_pct} %"
                )


def renderizar_pestana_chat(
    especificaciones: EspecificacionesMoto,
    recomendacion: RecomendacionIA | None = None,
) -> None:
    """
    Pestaña 1 Principal: `Asistente` estilo ChatGPT / Claude.
    Conversación limpia en párrafos naturales, sin listas robóticas ni tecnicismos.
    """
    exigir_hw = bool(st.session_state.get("exigir_datos_hardware_completos", True))
    resultado_rag = st.session_state.get("resultado_rag")

    sintoma_preset = str(PREAJUSTES_DEMO[st.session_state.get("preset_activo", "Personalizado")]["sintoma"])
    c_sug1, c_sug2, c_sug3 = st.columns(3)
    accion_sugerida: str | None = None
    if c_sug1.button("Recomendar configuración", use_container_width=True, key="btn_chat_sug_1"):
        accion_sugerida = f"CALCULAR_RAG::{sintoma_preset}"
    if c_sug2.button("Evitar que se caliente", use_container_width=True, key="btn_chat_sug_2"):
        accion_sugerida = "¿Qué puedo hacer para que el motor no se caliente tanto?"
    if c_sug3.button("Suavizar el acelerador", use_container_width=True, key="btn_chat_sug_3"):
        accion_sugerida = "¿Cómo dejo el acelerador más suave para que no dé tirones?"

    if not st.session_state["historial_chat"]:
        with st.chat_message("assistant"):
            st.markdown(
                f"¡Hola! Estamos viendo tu **{especificaciones.modelo_moto}**. "
                "Cuéntame con tus palabras qué notas al conducirla o cómo te gustaría que respondiera "
                "—por ejemplo, si quieres que salga más suave, que tenga más fuerza en las subidas o que gaste menos batería— "
                "y te preparo el ajuste ideal."
            )
    else:
        for msg in st.session_state["historial_chat"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    prompt_usuario = st.chat_input("Escribe cómo quieres que vaya la moto...")
    entrada_final = accion_sugerida or prompt_usuario

    # Solo mostrar tarjetas y pasos si existe un ajuste válido y aplicable (nunca ante peticiones imposibles o abstenciones)
    if not entrada_final and resultado_rag is not None and st.session_state.get("especificaciones_actuales") is not None:
        rec_activa: RecomendacionIA = resultado_rag["recomendacion"]
        if not rec_activa.abstencion and rec_activa.recomendacion_aplicable:
            renderizar_tarjetas_superiores(
                st.session_state["especificaciones_actuales"],
                resultado_rag,
                prefijo_key="chat_top",
                mostrar_descargas=False,
            )
            renderizar_pestana_explicabilidad(
                recomendacion=rec_activa,
                casos_recuperados=resultado_rag["casos_recuperados"],
                wiki_recuperada=resultado_rag["wiki_recuperada"],
                prefijo_key="chat_exp",
            )

    if entrada_final:
        es_calculo_directo = entrada_final.startswith("CALCULAR_RAG::")
        texto_limpio = entrada_final.replace("CALCULAR_RAG::", "").strip()
        es_pregunta = texto_limpio.startswith("¿") or texto_limpio.endswith("?")
        es_imposible_o_ajena, _ = es_peticion_imposible_o_ajena(texto_limpio)
        historial_previo = list(st.session_state.get("historial_chat", []))

        # Si el usuario pide algo imposible (ej. "quiero que tenga alas") o ajeno a la moto,
        # respondemos como en una conversación normal y ocultamos cualquier tarjeta o paso de configuración
        if not es_calculo_directo and es_imposible_o_ajena:
            st.session_state["resultado_rag"] = None
            st.session_state["especificaciones_actuales"] = None
            respuesta_conversacional = consultar_asistente_chat(
                mensaje_usuario=texto_limpio,
                especificaciones=especificaciones,
                recomendacion_actual=None,
                historial_chat=historial_previo,
            )
            st.session_state["historial_chat"] = historial_previo + [
                {"role": "user", "content": texto_limpio},
                {"role": "assistant", "content": respuesta_conversacional},
            ]
            st.rerun()
        elif es_calculo_directo or not es_pregunta:
            try:
                with st.spinner("Preparando ajuste..."):
                    nuevo_res = ejecutar_calculo_rag_en_sesion(
                        datos_especificaciones=especificaciones,
                        sintoma=texto_limpio,
                        exigir_auditoria_hw=exigir_hw,
                    )
                rec_nueva: RecomendacionIA = nuevo_res["recomendacion"]
                if rec_nueva.abstencion or not rec_nueva.recomendacion_aplicable:
                    st.session_state["resultado_rag"] = None
                    st.session_state["especificaciones_actuales"] = None
                st.session_state["historial_chat"] = historial_previo + [
                    {"role": "user", "content": texto_limpio},
                    {"role": "assistant", "content": _formatear_resumen_amigable_chat(especificaciones, rec_nueva)},
                ]
                st.rerun()
            except Exception as exc:
                invalidar_resultado_previo_ui()
                st.error(f"No se pudo generar el ajuste: {exc}")
        else:
            if resultado_rag is None:
                try:
                    nuevo_res = ejecutar_calculo_rag_en_sesion(
                        datos_especificaciones=especificaciones,
                        sintoma=sintoma_preset,
                        exigir_auditoria_hw=exigir_hw,
                    )
                    resultado_rag = nuevo_res
                    st.session_state["historial_chat"] = historial_previo
                except Exception:
                    pass

            st.session_state["historial_chat"].append({"role": "user", "content": texto_limpio})
            with st.chat_message("user"):
                st.markdown(texto_limpio)
            with st.chat_message("assistant"):
                with st.spinner("Pensando..."):
                    rec_actual_chat: RecomendacionIA | None = (
                        resultado_rag["recomendacion"] if resultado_rag is not None else None
                    )
                    respuesta_md = consultar_asistente_chat(
                        mensaje_usuario=texto_limpio,
                        especificaciones=especificaciones,
                        recomendacion_actual=rec_actual_chat,
                        historial_chat=st.session_state["historial_chat"][:-1],
                    )
                    st.markdown(respuesta_md)
            st.session_state["historial_chat"].append({"role": "assistant", "content": respuesta_md})
            st.rerun()


def renderizar_pestana_ajustes_moto(prefijo_key: str = "tab2") -> None:
    """Pestaña 2: `Motocicleta`. Formulario limpio para cambiar los datos del vehículo."""
    esp_base: EspecificacionesMoto = st.session_state["especificaciones_moto_ui"]
    exigir_auditoria_hw = bool(st.session_state.get("exigir_datos_hardware_completos", True))

    st.markdown("#### Datos de la motocicleta")
    st.caption("Modifica las características principales de la moto y su estilo de uso.")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        modelo_moto = st.text_input(
            "Modelo",
            value=esp_base.modelo_moto,
            key=f"{prefijo_key}_modelo_moto",
        )
        voltaje_nominal_v = st.number_input(
            "Voltaje (V)",
            min_value=36,
            max_value=120,
            value=int(esp_base.voltaje_nominal_v),
            step=12,
            key=f"{prefijo_key}_voltaje_v",
        )
        capacidad_bateria_ah = st.number_input(
            "Capacidad (Ah)",
            min_value=10,
            max_value=300,
            value=int(esp_base.capacidad_bateria_ah),
            step=5,
            key=f"{prefijo_key}_cap_ah",
        )
    with col_b:
        potencia_motor_kw = st.number_input(
            "Potencia motor (kW)",
            min_value=1.0,
            max_value=35.0,
            value=float(esp_base.potencia_motor_kw),
            step=0.5,
            key=f"{prefijo_key}_pot_kw",
        )
        peso_piloto_carga_kg = st.number_input(
            "Peso piloto y carga (kg)",
            min_value=30,
            max_value=300,
            value=int(esp_base.peso_piloto_carga_kg),
            step=5,
            key=f"{prefijo_key}_peso_kg",
        )
        idx_uso = (
            USOS_OBJETIVO_OFICIALES.index(esp_base.uso_objetivo)
            if esp_base.uso_objetivo in USOS_OBJETIVO_OFICIALES
            else 0
        )
        uso_objetivo = st.selectbox(
            "Uso principal",
            options=USOS_OBJETIVO_OFICIALES,
            index=idx_uso,
            key=f"{prefijo_key}_uso_obj",
        )
    with col_c:
        idx_ctrl = (
            CONTROLADORAS_OFICIALES.index(esp_base.tipo_controladora)
            if esp_base.tipo_controladora in CONTROLADORAS_OFICIALES
            else 0
        )
        ctrl_seleccionada = st.selectbox(
            "Controladora",
            options=CONTROLADORAS_OFICIALES,
            index=idx_ctrl,
            key=f"{prefijo_key}_ctrl_sel",
        )
        ctrl_manual = st.text_input(
            "Otra controladora (opcional)",
            value="" if esp_base.tipo_controladora in CONTROLADORAS_OFICIALES else esp_base.tipo_controladora,
            placeholder="Ej. Kelly KLS7230S",
            key=f"{prefijo_key}_ctrl_man",
        )
        sintoma_input = st.text_area(
            "Comportamiento buscado",
            value=str(st.session_state.get("sintoma_actual", "")),
            height=90,
            key=f"{prefijo_key}_sintoma",
        )

    hw_autocompletado = autocompletar_hardware_por_controladora(
        tipo_controladora=ctrl_seleccionada,
        voltaje_nominal_v=int(voltaje_nominal_v),
        capacidad_bateria_ah=int(capacidad_bateria_ah),
        potencia_motor_kw=float(potencia_motor_kw),
    )
    sufijo_hw = f"{prefijo_key}_{ctrl_seleccionada}_{int(voltaje_nominal_v)}_{int(capacidad_bateria_ah)}_{float(potencia_motor_kw)}"

    with st.expander("Especificaciones avanzadas de componentes", expanded=False):
        st.caption("Valores autocompletados según el modelo de controladora seleccionado.")
        c_r1, c_r2 = st.columns(2)
        with c_r1:
            ref_ctrl = st.text_input(
                "Referencia de controladora",
                value=str(hw_autocompletado["referencia_controladora_rev"]),
                key=f"ref_ctrl_{sufijo_hw}",
            )
            ref_bat = st.text_input(
                "Referencia de batería",
                value=str(hw_autocompletado["referencia_bateria_rev"]),
                key=f"ref_bat_{sufijo_hw}",
            )
        with c_r2:
            ref_bms = st.text_input(
                "Referencia de BMS",
                value=str(hw_autocompletado["referencia_bms_rev"]),
                key=f"ref_bms_{sufijo_hw}",
            )
            ref_motor = st.text_input(
                "Referencia de motor",
                value=str(hw_autocompletado["referencia_motor_rev"]),
                key=f"ref_motor_{sufijo_hw}",
            )

        c_l1, c_l2, c_l3, c_l4 = st.columns(4)
        with c_l1:
            v_max_pack = st.number_input(
                "Voltaje máx. carga (V)",
                min_value=40.0,
                max_value=140.0,
                value=float(hw_autocompletado["voltaje_max_pack_v"]),
                step=0.5,
                key=f"v_max_pack_{sufijo_hw}",
            )
            i_desc_max = st.number_input(
                "Descarga máx. BMS (A)",
                min_value=20,
                max_value=400,
                value=int(hw_autocompletado["corriente_descarga_continua_max_a"]),
                step=5,
                key=f"i_desc_max_{sufijo_hw}",
            )
        with c_l2:
            i_regen_max = st.number_input(
                "Recarga regen. máx. (A)",
                min_value=0,
                max_value=200,
                value=int(hw_autocompletado["corriente_carga_regen_max_a"]),
                step=5,
                key=f"i_regen_max_{sufijo_hw}",
            )
            t_pico_s = st.number_input(
                "Duración pico (s)",
                min_value=1,
                max_value=60,
                value=int(hw_autocompletado["duracion_pico_max_s"]),
                step=1,
                key=f"t_pico_s_{sufijo_hw}",
            )
        with c_l3:
            i_bus_ctrl = st.number_input(
                "Corriente máx. línea (A)",
                min_value=20,
                max_value=400,
                value=int(hw_autocompletado["corriente_bus_controladora_max_a"]),
                step=5,
                key=f"i_bus_ctrl_{sufijo_hw}",
            )
            i_fase_ctrl = st.number_input(
                "Corriente máx. fase (A)",
                min_value=50,
                max_value=1000,
                value=int(hw_autocompletado["corriente_fase_controladora_max_a"]),
                step=10,
                key=f"i_fase_ctrl_{sufijo_hw}",
            )
        with c_l4:
            temp_motor_max = st.number_input(
                "Temp. límite motor (°C)",
                min_value=60.0,
                max_value=110.0,
                value=float(hw_autocompletado["temperatura_max_motor_c"]),
                step=1.0,
                key=f"temp_motor_max_{sufijo_hw}",
            )
            temp_ctrl_max = st.number_input(
                "Temp. límite controladora (°C)",
                min_value=50.0,
                max_value=95.0,
                value=float(hw_autocompletado["temperatura_max_controladora_c"]),
                step=1.0,
                key=f"temp_ctrl_max_{sufijo_hw}",
            )

    if st.button(
        "Guardar cambios y calcular ajuste",
        type="primary",
        use_container_width=True,
        key=f"{prefijo_key}_btn_apply_moto",
    ):
        invalidar_resultado_previo_ui()
        tipo_ctrl_final = (
            ctrl_manual.strip()
            if ctrl_seleccionada == "Otra (Especificar manualmente)" and ctrl_manual.strip()
            else ctrl_seleccionada
        )
        datos_entrada = {
            "modelo_moto": modelo_moto.strip(),
            "voltaje_nominal_v": int(voltaje_nominal_v),
            "capacidad_bateria_ah": int(capacidad_bateria_ah),
            "potencia_motor_kw": float(potencia_motor_kw),
            "tipo_controladora": tipo_ctrl_final,
            "uso_objetivo": uso_objetivo,
            "peso_piloto_carga_kg": int(peso_piloto_carga_kg),
            "referencia_controladora_rev": ref_ctrl.strip() or None,
            "referencia_bateria_rev": ref_bat.strip() or None,
            "referencia_bms_rev": ref_bms.strip() or None,
            "referencia_motor_rev": ref_motor.strip() or None,
            "voltaje_max_pack_v": float(v_max_pack),
            "corriente_descarga_continua_max_a": int(i_desc_max),
            "corriente_carga_regen_max_a": int(i_regen_max),
            "corriente_bus_controladora_max_a": int(i_bus_ctrl),
            "corriente_fase_controladora_max_a": int(i_fase_ctrl),
            "duracion_pico_max_s": int(t_pico_s),
            "temperatura_max_motor_c": float(temp_motor_max),
            "temperatura_max_controladora_c": float(temp_ctrl_max),
        }
        try:
            with st.spinner("Calculando..."):
                ejecutar_calculo_rag_en_sesion(
                    datos_especificaciones=datos_entrada,
                    sintoma=sintoma_input.strip() or "Calibración general del vehículo.",
                    exigir_auditoria_hw=exigir_auditoria_hw,
                )
            st.success("Cambios aplicados. Puedes ver el nuevo ajuste en la pestaña Asistente.")
        except Exception as exc:
            invalidar_resultado_previo_ui()
            st.error(f"Los datos introducidos no son compatibles: {exc}")


def renderizar_pestana_comparativa_curvas(
    especificaciones: EspecificacionesMoto,
    resultado_rag: dict[str, Any] | None,
) -> None:
    """Pestaña 3: `Curvas`. Respuesta del acelerador (0 a 1000 ms) y comparativa."""
    st.markdown("#### Respuesta del acelerador y comparativa")
    if resultado_rag is None:
        st.info("Calcula primero un ajuste en el Asistente para visualizar la curva de entrega.")
        return

    recomendacion: RecomendacionIA = resultado_rag["recomendacion"]
    casos_recuperados: list[dict] = resultado_rag["casos_recuperados"]
    p_ia = recomendacion.parametros_recomendados
    caso_top: CasoTuning | None = casos_recuperados[0]["caso"] if casos_recuperados else None
    p_hist = caso_top.parametros_optimos if caso_top else p_ia
    id_hist = caso_top.id_caso if caso_top else "Referencia"

    renderizar_tarjetas_superiores(
        especificaciones,
        resultado_rag,
        prefijo_key="curvas_top",
        mostrar_descargas=True,
    )

    st.divider()
    st.markdown(
        f"##### Entrega de corriente al abrir gas ({p_ia.rampa_acelerador_ms} ms recomendado vs {p_hist.rampa_acelerador_ms} ms en {id_hist})"
    )
    df_curva = generar_dataframe_curva_acelerador(p_ia, p_hist, id_hist=id_hist)
    st.line_chart(df_curva, height=280)

    ratio_rec = p_ia.corriente_fase_max_a / p_ia.corriente_bateria_max_a
    pot_pico_rec = (especificaciones.voltaje_nominal_v * p_ia.corriente_bateria_max_a) / 1000.0
    ratio_hist = p_hist.corriente_fase_max_a / p_hist.corriente_bateria_max_a
    esp_hist = caso_top.especificaciones if caso_top else especificaciones
    pot_pico_hist = (esp_hist.voltaje_nominal_v * p_hist.corriente_bateria_max_a) / 1000.0

    st.markdown(f"##### Comparativa frente a {id_hist}")
    filas_comp = [
        {
            "Parámetro": "Corriente de batería",
            "Ajuste recomendado": f"{p_ia.corriente_bateria_max_a} A",
            f"Referencia ({id_hist})": f"{p_hist.corriente_bateria_max_a} A",
            "Diferencia": f"{p_ia.corriente_bateria_max_a - p_hist.corriente_bateria_max_a:+d} A",
        },
        {
            "Parámetro": "Corriente de fase (motor)",
            "Ajuste recomendado": f"{p_ia.corriente_fase_max_a} A",
            f"Referencia ({id_hist})": f"{p_hist.corriente_fase_max_a} A",
            "Diferencia": f"{p_ia.corriente_fase_max_a - p_hist.corriente_fase_max_a:+d} A",
        },
        {
            "Parámetro": "Campo (Field Weakening)",
            "Ajuste recomendado": f"{p_ia.field_weakening_pct} %",
            f"Referencia ({id_hist})": f"{p_hist.field_weakening_pct} %",
            "Diferencia": f"{p_ia.field_weakening_pct - p_hist.field_weakening_pct:+d} %",
        },
        {
            "Parámetro": "Rampa de acelerador",
            "Ajuste recomendado": f"{p_ia.rampa_acelerador_ms} ms",
            f"Referencia ({id_hist})": f"{p_hist.rampa_acelerador_ms} ms",
            "Diferencia": f"{p_ia.rampa_acelerador_ms - p_hist.rampa_acelerador_ms:+d} ms",
        },
        {
            "Parámetro": "Freno regenerativo",
            "Ajuste recomendado": f"{p_ia.frenada_regenerativa_pct} %",
            f"Referencia ({id_hist})": f"{p_hist.frenada_regenerativa_pct} %",
            "Diferencia": f"{p_ia.frenada_regenerativa_pct - p_hist.frenada_regenerativa_pct:+d} %",
        },
        {
            "Parámetro": "Relación Fase / Batería",
            "Ajuste recomendado": f"{ratio_rec:.2f}x",
            f"Referencia ({id_hist})": f"{ratio_hist:.2f}x",
            "Diferencia": f"{ratio_rec - ratio_hist:+.2f}x",
        },
        {
            "Parámetro": "Potencia estimada",
            "Ajuste recomendado": f"{pot_pico_rec:.1f} kW",
            f"Referencia ({id_hist})": f"{pot_pico_hist:.1f} kW",
            "Diferencia": f"{pot_pico_rec - pot_pico_hist:+.1f} kW",
        },
    ]
    st.dataframe(filas_comp, use_container_width=True, hide_index=True)


def renderizar_pestana_aprendizaje_continuo(
    especificaciones: EspecificacionesMoto,
    sintoma_inicial: str,
    recomendacion: RecomendacionIA | None = None,
) -> None:
    """Pestaña 4: `Guardar ajuste`. Permite ajustar valores finales, guardar la prueba y descargar la ficha."""
    st.markdown("#### Guardar experiencia y descargar ficha")
    if recomendacion is None:
        st.info("Calcula primero una recomendación en el Asistente para poder ajustar y guardar el resultado.")
        renderizar_pestana_explorador()
        return

    st.caption("Ajusta los valores si los has retocado durante la prueba y guárdalos para futuras consultas.")

    p_def = recomendacion.parametros_recomendados
    exigir_hw = bool(st.session_state.get("exigir_datos_hardware_completos", True))

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        bat_edit = st.slider(
            "Corriente de batería (A)",
            min_value=20,
            max_value=300,
            value=int(p_def.corriente_bateria_max_a),
            step=5,
        )
        fase_edit = st.slider(
            "Corriente de fase (A)",
            min_value=40,
            max_value=800,
            value=int(p_def.corriente_fase_max_a),
            step=5,
        )
    with col_s2:
        fw_edit = st.slider(
            "Campo / Field Weakening (%)",
            min_value=0,
            max_value=60,
            value=int(p_def.field_weakening_pct),
            step=1,
        )
        rampa_edit = st.slider(
            "Rampa de acelerador (ms)",
            min_value=50,
            max_value=1000,
            value=int(p_def.rampa_acelerador_ms),
            step=10,
        )
    with col_s3:
        regen_edit = st.slider(
            "Freno regenerativo (%)",
            min_value=0,
            max_value=100,
            value=int(p_def.frenada_regenerativa_pct),
            step=1,
        )

    parametros_editados: ParametrosControladora | None = None
    error_fisico_edicion: str | None = None
    try:
        parametros_editados = ParametrosControladora(
            corriente_bateria_max_a=int(bat_edit),
            corriente_fase_max_a=int(fase_edit),
            field_weakening_pct=int(fw_edit),
            rampa_acelerador_ms=int(rampa_edit),
            frenada_regenerativa_pct=int(regen_edit),
        )
        validar_restricciones_fisicas(
            especificaciones,
            parametros_editados,
            exigir_datos_hardware_completos=exigir_hw,
        )
        ratio_actual = fase_edit / bat_edit
        st.success(f"Ajuste dentro de rango seguro (Relación Fase/Batería: {ratio_actual:.2f}x).")
    except Exception as exc:
        error_fisico_edicion = str(exc)
        st.error(f"Valor fuera de rango seguro: {error_fisico_edicion}")

    if parametros_editados is not None and parametros_editados != p_def and error_fisico_edicion is None:
        if st.button("Actualizar recomendación con estos valores"):
            nueva_just, nuevos_pasos = sincronizar_texto_con_parametros_finales(
                especificaciones=especificaciones,
                parametros_finales=parametros_editados,
                casos_ids=recomendacion.casos_referencia_ids,
                wiki_titulos=recomendacion.secciones_wiki_citadas,
            )
            nueva_rec = RecomendacionIA(
                parametros_recomendados=parametros_editados,
                casos_referencia_ids=recomendacion.casos_referencia_ids,
                secciones_wiki_citadas=recomendacion.secciones_wiki_citadas,
                justificacion_tecnica=nueva_just,
                pasos_guiados_tecnico=nuevos_pasos,
                recomendacion_aplicable=recomendacion.recomendacion_aplicable,
                abstencion=recomendacion.abstencion,
                motivo_bloqueo_o_abstencion=recomendacion.motivo_bloqueo_o_abstencion,
            )
            verificar_coherencia_texto_y_parametros(nueva_rec)
            st.session_state["resultado_rag"]["recomendacion"] = nueva_rec
            _reiniciar_checklist_calibracion()
            st.rerun()

    st.markdown("##### Resultados observados en la prueba")
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        temperatura_motor_max_c = st.number_input(
            "Temperatura motor (°C)",
            min_value=20.0,
            max_value=float(especificaciones.temperatura_max_motor_c or 110.0),
            value=min(76.0, float(especificaciones.temperatura_max_motor_c or 105.0)),
            step=0.5,
        )
    with col_m2:
        temperatura_controladora_max_c = st.number_input(
            "Temperatura controladora (°C)",
            min_value=20.0,
            max_value=float(especificaciones.temperatura_max_controladora_c or 90.0),
            value=min(62.0, float(especificaciones.temperatura_max_controladora_c or 85.0)),
            step=0.5,
        )
    with col_m3:
        autonomia_real_medida_km = st.number_input(
            "Autonomía lograda (km)",
            min_value=10.0,
            max_value=500.0,
            value=85.0,
            step=1.0,
        )
    with col_m4:
        duracion_prueba_min = st.number_input(
            "Duración (min)",
            min_value=5,
            max_value=300,
            value=30,
            step=5,
        )

    param_para_hash = parametros_editados if parametros_editados is not None else p_def
    hash_configuracion_probada = calcular_hash_configuracion(especificaciones, param_para_hash)

    resumen_telemetria_default = (
        f"Prueba de {int(duracion_prueba_min)} min en {especificaciones.modelo_moto}: "
        f"motor a {temperatura_motor_max_c:.1f} °C, controladora a {temperatura_controladora_max_c:.1f} °C "
        f"y autonomía de {autonomia_real_medida_km:.0f} km con buena respuesta."
    )

    col_n1, col_n2 = st.columns([2, 1])
    with col_n1:
        notas_tecnicas = st.text_area(
            "Notas de la prueba",
            value=resumen_telemetria_default,
            height=85,
        )
    with col_n2:
        tecnico_nombre = st.text_input("Responsable", value="Técnico de Taller")

    if st.button(
        "Guardar ajuste",
        type="primary",
        use_container_width=True,
        disabled=(parametros_editados is None or error_fisico_edicion is not None),
    ):
        try:
            assert parametros_editados is not None
            mediciones = MedicionesPruebaTaller(
                temperatura_motor_max_c=float(temperatura_motor_max_c),
                temperatura_controladora_max_c=float(temperatura_controladora_max_c),
                autonomia_real_medida_km=float(autonomia_real_medida_km),
                duracion_prueba_min=int(duracion_prueba_min),
                hash_configuracion_probada=hash_configuracion_probada,
            )
            nuevo_caso = guardar_nuevo_caso_aprendido(
                especificaciones=especificaciones,
                parametros_optimos=parametros_editados,
                sintoma_inicial=sintoma_inicial or "Ajuste registrado desde el asistente.",
                notas_tecnicas=notas_tecnicas,
                tecnico=tecnico_nombre,
                mediciones_taller=mediciones,
                hash_configuracion_probada=hash_configuracion_probada,
                exigir_datos_hardware_completos=exigir_hw,
            )
            estado_pers = obtener_estado_persistencia_caso(nuevo_caso.id_caso)
            if estado_pers["indexado_en_chroma"] and not estado_pers["pendiente_indexar_chroma"]:
                st.success(f"Guardado correctamente como caso {nuevo_caso.id_caso}.")
            elif estado_pers["guardado_en_json"] and estado_pers["pendiente_indexar_chroma"]:
                st.warning(
                    f"El caso {nuevo_caso.id_caso} se ha guardado localmente y queda pendiente de sincronizar."
                )
        except Exception as exc:
            st.error(f"No se pudo guardar: {exc}")

    st.divider()
    col_dl1, col_dl2 = st.columns(2)
    nombre_slug = especificaciones.modelo_moto.lower().replace(" ", "_")
    ficha_md = generar_ficha_tecnica_markdown(
        especificaciones=especificaciones,
        recomendacion=recomendacion,
        sintoma=sintoma_inicial,
        tecnico=tecnico_nombre,
    )
    with col_dl1:
        st.download_button(
            label="Descargar ficha (.md)",
            data=ficha_md.encode("utf-8"),
            file_name=f"orden_taller_{nombre_slug}_{hash_configuracion_probada[:8]}.md",
            mime="text/markdown",
            use_container_width=True,
            key="dl_md_tab4",
        )
    with col_dl2:
        payload_json = {
            "naturaleza_sistema": "Prototipo académico con datos sintéticos y reglas físicas simplificadas",
            "fecha": date.today().isoformat(),
            "tecnico": tecnico_nombre,
            "huella_sha256": hash_configuracion_probada,
            "hash_configuracion_probada": hash_configuracion_probada,
            "especificaciones": especificaciones.model_dump(mode="json"),
            "recomendacion": recomendacion.model_dump(mode="json"),
        }
        st.download_button(
            label="Exportar datos (.json)",
            data=json.dumps(payload_json, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name=f"orden_taller_{nombre_slug}_{hash_configuracion_probada[:8]}.json",
            mime="application/json",
            use_container_width=True,
            key="dl_json_tab4",
        )

    st.divider()
    renderizar_pestana_explorador()


def renderizar_pestana_explorador() -> None:
    """Explorador limpio y sencillo del historial de motos configuradas."""
    todos_casos = cargar_casos_json(solo_validados=False)
    casos_activos = [c for c in todos_casos if c.validado and not c.en_cuarentena]

    with st.expander(f"Historial de motos configuradas ({len(casos_activos)} casos)", expanded=False):
        filas_activos = []
        for c in casos_activos:
            med = c.mediciones_taller
            filas_activos.append(
                {
                    "Caso": c.id_caso,
                    "Motocicleta": c.especificaciones.modelo_moto,
                    "Batería": f"{c.especificaciones.voltaje_nominal_v}V · {c.especificaciones.capacidad_bateria_ah}Ah",
                    "Controladora": c.especificaciones.tipo_controladora,
                    "Uso": c.especificaciones.uso_objetivo,
                    "Línea (A)": c.parametros_optimos.corriente_bateria_max_a,
                    "Fase (A)": c.parametros_optimos.corriente_fase_max_a,
                    "FW (%)": c.parametros_optimos.field_weakening_pct,
                    "Rampa (ms)": c.parametros_optimos.rampa_acelerador_ms,
                    "Regen (%)": c.parametros_optimos.frenada_regenerativa_pct,
                    "Temp. Motor": f"{med.temperatura_motor_max_c:.0f} °C" if med else "-",
                    "Autonomía": f"{med.autonomia_real_medida_km:.0f} km" if med else "-",
                }
            )
        st.dataframe(filas_activos, use_container_width=True, hide_index=True)


def main() -> None:
    """Punto de entrada principal de la aplicación minimalista en Streamlit."""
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
