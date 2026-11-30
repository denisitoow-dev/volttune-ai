"""Vistas principales de las pestañas (Asistente, Motocicleta, Curvas, Guardar ajuste y Explorador) de VoltTune AI."""

from __future__ import annotations

from datetime import date
import json
from typing import Any

import streamlit as st

from app.ui.charts import generar_dataframe_curva_acelerador
from app.ui.export import (
    _formatear_resumen_amigable_chat,
    generar_ficha_tecnica_markdown,
)
from app.ui.presets import (
    CONTROLADORAS_OFICIALES,
    PREAJUSTES_DEMO,
    USOS_OBJETIVO_OFICIALES,
    autocompletar_hardware_por_controladora,
    calcular_margenes_seguridad_hardware,
)
from app.ui.session import (
    _reiniciar_checklist_calibracion,
    ejecutar_calculo_rag_en_sesion,
    invalidar_resultado_previo_ui,
)
from database import (
    CasoTuning,
    EspecificacionesMoto,
    MedicionesPruebaTaller,
    ParametrosControladora,
    RecomendacionIA,
    calcular_hash_configuracion,
    cargar_casos_json,
    guardar_nuevo_caso_aprendido,
    obtener_estado_persistencia_caso,
    validar_restricciones_fisicas,
)
from engine import (
    consultar_asistente_chat,
    sincronizar_texto_con_parametros_finales,
    verificar_coherencia_texto_y_parametros,
)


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
        historial_previo = list(st.session_state.get("historial_chat", []))

        if es_calculo_directo or not es_pregunta:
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
