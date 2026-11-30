"""
Motor RAG, Guardrails de reglas físicas simplificadas, verificación de citas y asistente conversacional
para VoltTune AI.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from database.schemas import (
    CATALOGO_LIMITES_CONTROLADORAS,
    CasoTuning,
    ErrorDatosHardwareIncompletos,
    ErrorValidacionFisica,
    EspecificacionesMoto,
    ParametrosControladora,
    RecomendacionIA,
    calcular_ventana_fisica_segura,
    validar_restricciones_fisicas,
)
from database.vector_store import (
    HOST_OLLAMA_DEFAULT,
    MODELO_EMBEDDINGS,
    TIMEOUT_OLLAMA_DEFAULT_S,
    buscar_casos_similares,
    buscar_secciones_wiki,
    inicializar_base_vectorial,
    obtener_cliente_ollama,
    obtener_estado_base_vectorial,
    validar_host_loopback_ollama,
)

MODELO_LLM = "llama3.1"
TIMEOUT_LLM_CHAT_S = 45.0
UMBRAL_DISTANCIA_CASOS_RAG = 1.20
UMBRAL_DISTANCIA_WIKI_RAG = 1.20
UMBRAL_DISTANCIA_WIKI_CHAT = 1.20

_MAPA_VARIABLES_INTERNAS_NATURAL = {
    "corriente_bateria_max_a": "corriente máxima de batería",
    "corriente_fase_max_a": "corriente de fase del motor",
    "field_weakening_pct": "debilitamiento de campo",
    "rampa_acelerador_ms": "rampa del acelerador",
    "frenada_regenerativa_pct": "frenada regenerativa",
}


def _extraer_nombres_modelos_ollama(respuesta_list: Any) -> list[str]:
    """Extrae la lista de nombres de modelos desde la respuesta de cliente_ollama.list()."""
    modelos_raw = (
        respuesta_list.get("models", [])
        if isinstance(respuesta_list, dict)
        else getattr(respuesta_list, "models", [])
    )
    nombres: list[str] = []
    for item in modelos_raw or []:
        if isinstance(item, dict):
            nombre = item.get("model") or item.get("name") or ""
        else:
            nombre = getattr(item, "model", None) or getattr(item, "name", None) or ""
        if nombre:
            nombres.append(str(nombre))
    return nombres


def verificar_estado_ollama(
    host: str | None = None,
    timeout_s: float = TIMEOUT_OLLAMA_DEFAULT_S,
) -> dict[str, bool | str]:
    """Comprueba en loopback validado si el servidor local de Ollama responde y tiene los modelos requeridos."""
    try:
        host_seguro = validar_host_loopback_ollama(host)
    except ValueError as exc:
        return {
            "ollama_activo": False,
            "llm_disponible": False,
            "embeddings_disponible": False,
            "host_loopback": str(host or HOST_OLLAMA_DEFAULT),
            "mensaje": f"Host de Ollama rechazado por seguridad: {exc}",
        }

    try:
        cliente = obtener_cliente_ollama(host=host_seguro, timeout_s=timeout_s)
        respuesta = cliente.list()
        nombres_instalados = _extraer_nombres_modelos_ollama(respuesta)

        llm_ok = any(
            m == MODELO_LLM or m.startswith(f"{MODELO_LLM}:")
            for m in nombres_instalados
        )
        emb_ok = any(
            m == MODELO_EMBEDDINGS or m.startswith(f"{MODELO_EMBEDDINGS}:")
            for m in nombres_instalados
        )

        if llm_ok and emb_ok:
            mensaje = (
                f"Servicio Ollama activo en {host_seguro}. Modelos '{MODELO_LLM}' y '{MODELO_EMBEDDINGS}' operativos."
            )
        else:
            faltantes = []
            if not llm_ok:
                faltantes.append(MODELO_LLM)
            if not emb_ok:
                faltantes.append(MODELO_EMBEDDINGS)
            mensaje = (
                f"Ollama activo en {host_seguro}, pero faltan modelos: {', '.join(faltantes)}. "
                f"Ejecuta 'ollama pull {' && ollama pull '.join(faltantes)}'."
            )

        return {
            "ollama_activo": True,
            "llm_disponible": llm_ok,
            "embeddings_disponible": emb_ok,
            "host_loopback": host_seguro,
            "mensaje": mensaje,
        }
    except Exception as exc:
        return {
            "ollama_activo": False,
            "llm_disponible": False,
            "embeddings_disponible": False,
            "host_loopback": host_seguro,
            "mensaje": (
                f"No se pudo conectar con Ollama en {host_seguro} (timeout={timeout_s}s). Detalle: {exc}"
            ),
        }


def filtrar_y_priorizar_casos_recuperados(
    casos_recuperados: list[dict],
    especificaciones: EspecificacionesMoto,
    umbral_distancia: float = UMBRAL_DISTANCIA_CASOS_RAG,
) -> list[dict]:
    """
    Filtra los casos recuperados en ChromaDB por umbral de distancia semántica y prioriza
    en el ranking aquellos cuyos metadatos técnicos (controladora, perfil de uso y voltaje)
    coinciden con las especificaciones del vehículo consultado.
    """
    candidatos_en_umbral: list[tuple[float, float, dict]] = []
    ctrl_objetivo = especificaciones.tipo_controladora.strip().lower()
    uso_objetivo = especificaciones.uso_objetivo
    voltaje_objetivo = especificaciones.voltaje_nominal_v

    for item in casos_recuperados:
        caso = item.get("caso")
        if not isinstance(caso, CasoTuning) or not caso.validado or caso.en_cuarentena:
            continue
        distancia = float(item.get("distancia", 999.0))
        if distancia > umbral_distancia:
            continue

        afinidad_meta = 0
        if caso.especificaciones.tipo_controladora.strip().lower() == ctrl_objetivo:
            afinidad_meta += 2
        if caso.especificaciones.uso_objetivo == uso_objetivo:
            afinidad_meta += 2
        if caso.especificaciones.voltaje_nominal_v == voltaje_objetivo:
            afinidad_meta += 1

        score_combinado = distancia - (0.05 * afinidad_meta)
        candidatos_en_umbral.append((score_combinado, distancia, item))

    candidatos_en_umbral.sort(key=lambda x: (x[0], x[1]))
    return [item for _, _, item in candidatos_en_umbral]


def filtrar_secciones_wiki_por_distancia(
    secciones_wiki: list[dict],
    umbral_distancia: float = UMBRAL_DISTANCIA_WIKI_RAG,
) -> list[dict]:
    """Filtra las secciones recuperadas del manual técnico descartando aquellas que superan el umbral de distancia."""
    return [
        w
        for w in secciones_wiki
        if float(w.get("distancia", 999.0)) <= umbral_distancia
    ]


def aplicar_guardrails_fisicos(
    especificaciones: EspecificacionesMoto,
    parametros: ParametrosControladora,
    exigir_datos_hardware_completos: bool = False,
) -> ParametrosControladora:
    """
    Aplica la ventana de reglas físicas simplificadas del sistema sobre los parámetros propuestos.
    Si las restricciones del vehículo/hardware no tienen intersección, lanza ErrorValidacionFisica.
    """
    ventana = calcular_ventana_fisica_segura(
        especificaciones,
        exigir_datos_hardware_completos=exigir_datos_hardware_completos,
    )
    catalogo_ctrl = CATALOGO_LIMITES_CONTROLADORAS.get(especificaciones.tipo_controladora)

    bat_min, bat_max = ventana["corriente_bateria_max_a"]
    corriente_bateria = max(bat_min, min(int(parametros.corriente_bateria_max_a), bat_max))

    ratio_max_ctrl = (
        float(catalogo_ctrl.get("ratio_fase_bat_max_fabricante", 3.0))
        if catalogo_ctrl is not None
        else 3.0
    )
    _, fase_hw_max = ventana["corriente_fase_hw_max_a"]
    fase_min = max(corriente_bateria + 1, int(math.ceil(corriente_bateria * 1.6)))
    fase_max = min(fase_hw_max, int(math.floor(corriente_bateria * ratio_max_ctrl)))

    if fase_min > fase_max:
        raise ErrorValidacionFisica(
            f"Sin intersección para corriente_fase_max_a con corriente_bateria_max_a={corriente_bateria}A: "
            f"mínimo requerido {fase_min}A (1.6x), máximo permitido {fase_max}A."
        )
    corriente_fase = max(fase_min, min(int(parametros.corriente_fase_max_a), fase_max))

    fw_min, fw_max = ventana["field_weakening_pct"]
    fw_pct = max(fw_min, min(int(parametros.field_weakening_pct), fw_max))

    rampa_min, rampa_max = ventana["rampa_acelerador_ms"]
    rampa_ms = max(rampa_min, min(int(parametros.rampa_acelerador_ms), rampa_max))

    regen_min, regen_max = ventana["frenada_regenerativa_pct"]
    lim_regen_a: int | None = especificaciones.corriente_carga_regen_max_a
    if catalogo_ctrl is not None:
        ctrl_regen_a = int(catalogo_ctrl["corriente_regen_max_a"])
        lim_regen_a = min(lim_regen_a, ctrl_regen_a) if lim_regen_a is not None else ctrl_regen_a

    if lim_regen_a is not None and corriente_bateria > 0:
        max_regen_pct_por_amperios = int(math.floor((lim_regen_a * 100.0) / corriente_bateria))
        regen_max = min(regen_max, max_regen_pct_por_amperios)

    if regen_min > regen_max:
        raise ErrorValidacionFisica(
            f"Sin intersección para frenada_regenerativa_pct: el límite de corriente regenerativa "
            f"({lim_regen_a}A) no permite ni el {regen_min}% con corriente_bateria_max_a={corriente_bateria}A."
        )
    regen_pct = max(regen_min, min(int(parametros.frenada_regenerativa_pct), regen_max))

    resultado = ParametrosControladora(
        corriente_bateria_max_a=corriente_bateria,
        corriente_fase_max_a=corriente_fase,
        field_weakening_pct=fw_pct,
        rampa_acelerador_ms=rampa_ms,
        frenada_regenerativa_pct=regen_pct,
    )
    validar_restricciones_fisicas(
        especificaciones,
        resultado,
        exigir_datos_hardware_completos=exigir_datos_hardware_completos,
    )
    return resultado


def validar_y_filtrar_citas_recuperadas(
    casos_citados: list[str],
    wiki_citadas: list[str],
    casos_recuperados: list[dict],
    wiki_recuperada: list[dict],
) -> tuple[list[str], list[str], list[str]]:
    """
    Verifica que todas las citas pertenezcan estrictamente a fuentes recuperadas y no en cuarentena.
    Devuelve (casos_validos, wiki_validas, citas_invalidas_detectadas). Nunca inventa referencias.
    """
    ids_casos_permitidos = {
        str(item["caso"].id_caso)
        for item in casos_recuperados
        if isinstance(item.get("caso"), CasoTuning)
        and item["caso"].validado
        and not item["caso"].en_cuarentena
    }
    mapa_wiki_permitida: dict[str, str] = {}
    for w in wiki_recuperada:
        id_sec = str(w.get("id_seccion", "")).strip()
        titulo = str(w.get("titulo_seccion", "")).strip()
        if titulo:
            mapa_wiki_permitida[titulo] = titulo
            mapa_wiki_permitida[titulo.lower()] = titulo
        if id_sec and titulo:
            mapa_wiki_permitida[id_sec] = titulo
            mapa_wiki_permitida[id_sec.lower()] = titulo

    citas_invalidas: list[str] = []

    casos_filtrados: list[str] = []
    for cid in casos_citados:
        cid_limpio = str(cid).strip()
        if cid_limpio in ids_casos_permitidos:
            if cid_limpio not in casos_filtrados:
                casos_filtrados.append(cid_limpio)
        else:
            citas_invalidas.append(f"Caso no recuperado o en cuarentena: '{cid_limpio}'")

    wiki_filtradas: list[str] = []
    for sec in wiki_citadas:
        sec_limpia = str(sec).strip()
        canonico = mapa_wiki_permitida.get(sec_limpia) or mapa_wiki_permitida.get(sec_limpia.lower())
        if canonico:
            if canonico not in wiki_filtradas:
                wiki_filtradas.append(canonico)
        else:
            citas_invalidas.append(f"Sección Wiki no recuperada: '{sec_limpia}'")

    return casos_filtrados, wiki_filtradas, citas_invalidas


def _limpiar_parentesis_tecnicos(texto: str) -> str:
    """Elimina paréntesis con nombres internos de variables o códigos técnicos y reemplaza identificadores snake_case."""
    limpio = re.sub(r"\s*\([^)]*_[a-z0-9_]+[^)]*\)", "", texto)
    limpio = re.sub(r"\s*\((?:1\.6x|2\.0x|2\.4x|2\.7x|3\.0x|0\.6C|4\.0C|dI/dt|I\^2)[^)]*\)", "", limpio)
    limpio = re.sub(r"`([a-z0-9_]+_[a-z0-9_]+)`", r"\1", limpio)
    for var_interna, nombre_natural in _MAPA_VARIABLES_INTERNAS_NATURAL.items():
        limpio = re.sub(rf"\b{var_interna}\s*=\s*", f"{nombre_natural} en ", limpio)
        limpio = re.sub(rf"\b{var_interna}\b", nombre_natural, limpio)
    return re.sub(r"  +", " ", limpio).strip()


def _sanitizar_citas_y_recortes_en_texto(
    texto: str,
    casos_ids_validos: list[str],
    recortes: list[dict[str, Any]],
    eliminar_parentesis: bool = False,
) -> str:
    """
    Limpia identificadores internos, elimina o corrige referencias a casos TUN-XXX no recuperados
    y actualiza en el texto los valores numéricos que hayan sido recortados por el guardrail físico.
    """
    limpio = _limpiar_parentesis_tecnicos(texto)
    if eliminar_parentesis:
        limpio = re.sub(r"\s*\([^)]*\)", "", limpio)
        limpio = limpio.replace("(", "").replace(")", "")

    for cid_mencionado in set(re.findall(r"TUN-\d{3,}", limpio)):
        if cid_mencionado not in casos_ids_validos:
            reemplazo = casos_ids_validos[0] if casos_ids_validos else "la documentación técnica"
            limpio = re.sub(rf"\b{cid_mencionado}\b", reemplazo, limpio)

    for rec in recortes:
        orig = rec["original"]
        final = rec["final"]
        unidad = rec["unidad"]
        limpio = re.sub(rf"\b{orig}\s*{re.escape(unidad)}(?!\w)", f"{final}{unidad}", limpio)

    return re.sub(r"  +", " ", limpio).strip()


def _detectar_recortes_guardrail(
    parametros_originales_llm: ParametrosControladora | dict[str, Any] | None,
    parametros_finales: ParametrosControladora,
) -> list[dict[str, Any]]:
    """Compara los parámetros propuestos por el LLM frente a los parámetros finales tras aplicar guardrails."""
    if parametros_originales_llm is None:
        return []

    if isinstance(parametros_originales_llm, ParametrosControladora):
        orig_dict = parametros_originales_llm.model_dump()
    elif isinstance(parametros_originales_llm, dict):
        orig_dict = parametros_originales_llm
    else:
        return []

    definicion_campos = [
        ("corriente_bateria_max_a", "corriente de batería", "A"),
        ("corriente_fase_max_a", "corriente de fase", "A"),
        ("field_weakening_pct", "debilitamiento de campo", "%"),
        ("rampa_acelerador_ms", "rampa de acelerador", "ms"),
        ("frenada_regenerativa_pct", "frenada regenerativa", "%"),
    ]
    recortes: list[dict[str, Any]] = []
    for campo, etiqueta, unidad in definicion_campos:
        val_orig_raw = orig_dict.get(campo)
        if val_orig_raw is None:
            continue
        try:
            val_orig = int(val_orig_raw)
        except (TypeError, ValueError):
            continue
        val_final = int(getattr(parametros_finales, campo))
        if val_orig != val_final:
            recortes.append(
                {
                    "campo": campo,
                    "etiqueta": etiqueta,
                    "original": val_orig,
                    "final": val_final,
                    "unidad": unidad,
                }
            )
    return recortes


def _construir_plantilla_fallback(
    especificaciones: EspecificacionesMoto,
    parametros_finales: ParametrosControladora,
    casos_ids: list[str],
    wiki_titulos: list[str],
) -> tuple[str, list[str]]:
    """Genera justificación y pasos deterministas de respaldo únicamente cuando el LLM falla o devuelve vacío."""
    citas_casos_str = ", ".join(casos_ids) if casos_ids else "sin casos aplicables"
    citas_wiki_str = ", ".join(wiki_titulos) if wiki_titulos else "sin secciones aplicables"

    justificacion_fallback = (
        f"Para la {especificaciones.modelo_moto} de {especificaciones.voltaje_nominal_v}V y "
        f"{especificaciones.capacidad_bateria_ah}Ah con motor de {especificaciones.potencia_motor_kw}kW "
        f"y controladora {especificaciones.tipo_controladora} en uso {especificaciones.uso_objetivo.lower()}, "
        f"se recomienda una corriente máxima de batería de {parametros_finales.corriente_bateria_max_a}A, "
        f"una corriente de fase del motor de {parametros_finales.corriente_fase_max_a}A, "
        f"un debilitamiento de campo del {parametros_finales.field_weakening_pct}%, "
        f"una rampa del acelerador de {parametros_finales.rampa_acelerador_ms}ms y "
        f"una frenada regenerativa del {parametros_finales.frenada_regenerativa_pct}%. "
        f"Ajuste respaldado por las referencias {citas_casos_str} y {citas_wiki_str}."
    )

    pasos_fallback = [
        (
            f"1. Conecta la controladora {especificaciones.tipo_controladora} con la rueda trasera en el aire "
            f"y comprueba que los sensores del motor respondan con suavidad."
        ),
        (
            f"2. Ajusta la corriente máxima de batería en {parametros_finales.corriente_bateria_max_a}A "
            f"y la corriente de fase del motor en {parametros_finales.corriente_fase_max_a}A."
        ),
        (
            f"3. Configura el debilitamiento de campo al {parametros_finales.field_weakening_pct}% "
            f"y deja la rampa del acelerador en {parametros_finales.rampa_acelerador_ms}ms para tener una entrega progresiva."
        ),
        (
            f"4. Pon la frenada regenerativa en {parametros_finales.frenada_regenerativa_pct}% "
            f"para aprovechar la retención al soltar el acelerador de forma cómoda."
        ),
        (
            f"5. Haz una vuelta corta de prueba comprobando que te sientes a gusto con la respuesta "
            f"y que tanto el motor como la controladora mantienen una temperatura normal."
        ),
    ]
    return justificacion_fallback, pasos_fallback


def sincronizar_texto_con_parametros_finales(
    especificaciones: EspecificacionesMoto,
    parametros_finales: ParametrosControladora,
    casos_ids: list[str],
    wiki_titulos: list[str],
    justificacion_base: str | None = None,
    pasos_base: list[str] | None = None,
    parametros_originales_llm: ParametrosControladora | dict[str, Any] | None = None,
) -> tuple[str, list[str]]:
    """
    Conserva el razonamiento técnico (justificacion_base) y los pasos (pasos_base) generados por el LLM.
    - Si un guardrail determinista tuvo que recortar algún parámetro propuesto por el LLM, actualiza la cifra
      recortada en el texto y añade una nota explícita de ajuste de seguridad.
    - Solo recurre al fallback determinista si el LLM no devolvió texto/pasos válidos o en edición manual sin LLM.
    """
    just_fallback, pasos_fallback = _construir_plantilla_fallback(
        especificaciones=especificaciones,
        parametros_finales=parametros_finales,
        casos_ids=casos_ids,
        wiki_titulos=wiki_titulos,
    )
    recortes = _detectar_recortes_guardrail(parametros_originales_llm, parametros_finales)

    # 1. Procesar justificación técnica del LLM
    justificacion_final = just_fallback
    if justificacion_base and justificacion_base.strip():
        just_limpia = _sanitizar_citas_y_recortes_en_texto(
            texto=justificacion_base.strip(),
            casos_ids_validos=casos_ids,
            recortes=recortes,
            eliminar_parentesis=False,
        )
        if len(just_limpia) >= 10:
            if recortes:
                detalle_recortes = ", ".join(
                    f"{r['etiqueta']} de {r['original']}{r['unidad']} a {r['final']}{r['unidad']}"
                    for r in recortes
                )
                justificacion_final = (
                    f"{just_limpia.rstrip('. ')}. "
                    f"Nota de ajuste de seguridad: el guardrail determinista recortó {detalle_recortes} "
                    f"para respetar la ventana física segura del hardware."
                )
            else:
                justificacion_final = just_limpia

    # 2. Procesar pasos guiados del LLM
    pasos_finales = pasos_fallback
    if pasos_base and isinstance(pasos_base, list):
        pasos_limpios = [
            _sanitizar_citas_y_recortes_en_texto(
                texto=str(p).strip(),
                casos_ids_validos=casos_ids,
                recortes=recortes,
                eliminar_parentesis=True,
            )
            for p in pasos_base
            if str(p).strip()
        ]
        if pasos_limpios:
            pasos_finales = pasos_limpios

    return justificacion_final, pasos_finales


def verificar_coherencia_texto_y_parametros(
    recomendacion: RecomendacionIA,
    casos_recuperados: list[dict] | None = None,
    wiki_recuperada: list[dict] | None = None,
) -> None:
    """
    Valida que la justificación, los pasos guiados y las citas no contengan contradicciones numéricas
    con parametros_recomendados ni citen fuentes inexistentes. Lanza ErrorValidacionFisica si hay contradicción.
    """
    if recomendacion.abstencion:
        if recomendacion.casos_referencia_ids or recomendacion.secciones_wiki_citadas:
            raise ErrorValidacionFisica(
                "En estado de abstención no se permite citar casos ni secciones de la Wiki."
            )
        return

    if not recomendacion.justificacion_tecnica or not recomendacion.justificacion_tecnica.strip():
        raise ErrorValidacionFisica("La justificación técnica no puede estar vacía en una recomendación activa.")
    if not recomendacion.pasos_guiados_tecnico:
        raise ErrorValidacionFisica("La lista de pasos guiados no puede estar vacía en una recomendación activa.")

    p = recomendacion.parametros_recomendados
    # Excluir de la búsqueda de contradicciones los valores originales mencionados dentro de "recortó ... de X a Y"
    texto_completo = recomendacion.justificacion_tecnica + "\n" + "\n".join(recomendacion.pasos_guiados_tecnico)
    texto_sin_notas_recorte = re.sub(
        r"de\s+\d+\s*(?:A|%|ms)\s+a\s+\d+\s*(?:A|%|ms)",
        "",
        texto_completo,
    )

    patrones_campos = [
        (r"corriente_bateria_max_a\s*=\s*(\d+)\s*A", p.corriente_bateria_max_a, "corriente_bateria_max_a"),
        (r"corriente_fase_max_a\s*=\s*(\d+)\s*A", p.corriente_fase_max_a, "corriente_fase_max_a"),
        (r"field_weakening_pct\s*=\s*(\d+)\s*%", p.field_weakening_pct, "field_weakening_pct"),
        (r"rampa_acelerador_ms\s*=\s*(\d+)\s*ms", p.rampa_acelerador_ms, "rampa_acelerador_ms"),
        (r"frenada_regenerativa_pct\s*=\s*(\d+)\s*%", p.frenada_regenerativa_pct, "frenada_regenerativa_pct"),
        (r"corriente\s+(?:m[aá]xima\s+)?de\s+bater[ií]a\s+(?:en|de|a)\s+(\d+)\s*A", p.corriente_bateria_max_a, "corriente_bateria_max_a"),
        (r"corriente\s+de\s+fase\s+(?:del\s+motor\s+)?(?:en|de|a)\s+(\d+)\s*A", p.corriente_fase_max_a, "corriente_fase_max_a"),
        (r"debilitamiento\s+de\s+campo\s+(?:en|del|al|a)\s+(\d+)\s*%", p.field_weakening_pct, "field_weakening_pct"),
        (r"rampa\s+(?:del\s+acelerador|de\s+acelerador)\s+(?:en|de|a)\s+(\d+)\s*ms", p.rampa_acelerador_ms, "rampa_acelerador_ms"),
        (r"frenada\s+regenerativa\s+(?:en|del|al|a)\s+(\d+)\s*%", p.frenada_regenerativa_pct, "frenada_regenerativa_pct"),
    ]
    for patron, esperado, nombre in patrones_campos:
        for coincidencia in re.findall(patron, texto_sin_notas_recorte, flags=re.IGNORECASE):
            if int(coincidencia) != esperado:
                raise ErrorValidacionFisica(
                    f"Contradicción en texto para {nombre}: el texto menciona {coincidencia} pero el parámetro final es {esperado}."
                )

    ids_mencionados = set(re.findall(r"TUN-\d{3,}", texto_completo))
    ids_no_declarados = ids_mencionados - set(recomendacion.casos_referencia_ids)
    if ids_no_declarados:
        raise ErrorValidacionFisica(
            f"El texto menciona casos no declarados en casos_referencia_ids: {sorted(ids_no_declarados)}"
        )

    if casos_recuperados is not None and wiki_recuperada is not None:
        _, _, invalidas = validar_y_filtrar_citas_recuperadas(
            recomendacion.casos_referencia_ids,
            recomendacion.secciones_wiki_citadas,
            casos_recuperados,
            wiki_recuperada,
        )
        if invalidas:
            raise ErrorValidacionFisica(
                "Citas inválidas o inventadas detectadas en RecomendacionIA: " + "; ".join(invalidas)
            )


def _construir_abstencion(
    especificaciones: EspecificacionesMoto,
    motivo: str,
) -> RecomendacionIA:
    """Construye una respuesta de abstención conservando recomendacion_aplicable=False, abstencion=True y sin pasos."""
    ventana = calcular_ventana_fisica_segura(especificaciones, exigir_datos_hardware_completos=False)
    bat_min, _ = ventana["corriente_bateria_max_a"]
    fase_min = max(bat_min + 1, int(bat_min * 2.0))
    fw_min, _ = ventana["field_weakening_pct"]
    rampa_min, _ = ventana["rampa_acelerador_ms"]
    regen_min, regen_max = ventana["frenada_regenerativa_pct"]

    param_conservador = aplicar_guardrails_fisicos(
        especificaciones,
        ParametrosControladora(
            corriente_bateria_max_a=bat_min,
            corriente_fase_max_a=fase_min,
            field_weakening_pct=fw_min,
            rampa_acelerador_ms=max(300, rampa_min),
            frenada_regenerativa_pct=min(regen_max, max(0, regen_min)),
        ),
        exigir_datos_hardware_completos=False,
    )

    return RecomendacionIA(
        parametros_recomendados=param_conservador,
        casos_referencia_ids=[],
        secciones_wiki_citadas=[],
        justificacion_tecnica=motivo,
        pasos_guiados_tecnico=[],
        recomendacion_aplicable=False,
        abstencion=True,
        motivo_bloqueo_o_abstencion=motivo,
    )


def generar_recomendacion_rag(
    especificaciones: EspecificacionesMoto,
    sintoma: str,
    top_k_casos: int = 3,
    top_k_wiki: int = 3,
    exigir_datos_hardware_completos: bool = False,
    umbral_distancia_casos: float = UMBRAL_DISTANCIA_CASOS_RAG,
    umbral_distancia_wiki: float = UMBRAL_DISTANCIA_WIKI_RAG,
) -> dict[str, Any]:
    """
    Orquesta el pipeline RAG completo:
    1. Calcula previamente la ventana física segura (calcular_ventana_fisica_segura).
    2. Recupera evidencia en ChromaDB aplicando filtrado por distancia semántica y priorización por metadatos.
    3. Inyecta los límites físicos exactos en el prompt e invoca al LLM con salida estructurada (RecomendacionIA),
       delegando al modelo la abstención ante consultas fuera de dominio o físicamente imposibles.
    4. Aplica clipping determinista final (aplicar_guardrails_fisicos), verifica citas y preserva el texto
       y los pasos del LLM (añadiendo nota de seguridad solo si el guardrail recortó algún valor).
    """
    # 1. Cálculo previo de la ventana física segura antes de recuperar o invocar al LLM
    calcular_ventana_fisica_segura(
        especificaciones,
        exigir_datos_hardware_completos=exigir_datos_hardware_completos,
    )
    ventana = calcular_ventana_fisica_segura(
        especificaciones,
        exigir_datos_hardware_completos=False,
    )
    catalogo_ctrl = CATALOGO_LIMITES_CONTROLADORAS.get(especificaciones.tipo_controladora)
    ratio_max_ctrl = (
        float(catalogo_ctrl.get("ratio_fase_bat_max_fabricante", 3.0))
        if catalogo_ctrl is not None
        else 3.0
    )
    lim_regen_a: int | None = especificaciones.corriente_carga_regen_max_a
    if catalogo_ctrl is not None:
        ctrl_regen_a = int(catalogo_ctrl["corriente_regen_max_a"])
        lim_regen_a = min(lim_regen_a, ctrl_regen_a) if lim_regen_a is not None else ctrl_regen_a

    datos_hw_faltantes = especificaciones.verificar_completitud_hardware_taller()
    estado_ollama = verificar_estado_ollama()
    causa_fallback: str | None = None
    uso_fallback = False

    if not sintoma or len(sintoma.strip()) < 3:
        motivo_corto = (
            "Cuéntame un poco más sobre qué notas en la moto o cómo te gustaría que respondiera "
            "para preparar un ajuste."
        )
        return {
            "recomendacion": _construir_abstencion(especificaciones, motivo_corto),
            "casos_recuperados": [],
            "wiki_recuperada": [],
            "modo_operacion": "abstencion_fuera_dominio",
            "uso_fallback": False,
            "causa_fallback": motivo_corto,
            "estado_motor": {
                "ollama": estado_ollama,
                "chroma": obtener_estado_base_vectorial(),
                "error_recuperacion": None,
            },
            "datos_hardware_faltantes": datos_hw_faltantes,
        }

    # 2. Recuperación vectorial con filtrado de distancia semántica y priorización por metadatos
    casos_similares: list[dict] = []
    secciones_wiki: list[dict] = []
    error_chroma: str | None = None
    try:
        estado_previo = obtener_estado_base_vectorial()
        if (
            not estado_previo["chroma_disponible"]
            or not estado_previo["casos_indexados"]
            or not estado_previo["secciones_wiki_indexadas"]
        ):
            inicializar_base_vectorial(forzar_reindexado=False)

        casos_brutos = buscar_casos_similares(especificaciones, sintoma, top_k=max(top_k_casos, 5))
        casos_similares = filtrar_y_priorizar_casos_recuperados(
            casos_brutos,
            especificaciones,
            umbral_distancia=umbral_distancia_casos,
        )[:top_k_casos]

        consulta_wiki = f"{especificaciones.uso_objetivo} {especificaciones.tipo_controladora} {sintoma}"
        wiki_bruta = buscar_secciones_wiki(consulta_wiki, top_k=top_k_wiki)
        secciones_wiki = filtrar_secciones_wiki_por_distancia(
            wiki_bruta,
            umbral_distancia=umbral_distancia_wiki,
        )
    except Exception as exc:
        error_chroma = str(exc)

    estado_chroma = obtener_estado_base_vectorial()
    estado_motor = {
        "ollama": estado_ollama,
        "chroma": estado_chroma,
        "error_recuperacion": error_chroma,
    }

    if error_chroma or not casos_similares or not secciones_wiki:
        motivo_abs = (
            f"Error en recuperación vectorial ({error_chroma})."
            if error_chroma
            else "No se recuperaron casos o secciones del manual técnico dentro del umbral semántico para respaldar la recomendación."
        )
        rec_abstencion = _construir_abstencion(especificaciones, motivo_abs)
        return {
            "recomendacion": rec_abstencion,
            "casos_recuperados": casos_similares,
            "wiki_recuperada": secciones_wiki,
            "modo_operacion": "abstencion_sin_evidencia",
            "uso_fallback": True,
            "causa_fallback": motivo_abs,
            "estado_motor": estado_motor,
            "datos_hardware_faltantes": datos_hw_faltantes,
        }

    ids_casos_recuperados = [c["caso"].id_caso for c in casos_similares]
    titulos_wiki_recuperados = [w["titulo_seccion"] for w in secciones_wiki]

    contexto_casos_txt = "\n\n".join(
        [
            f"--- CASO {c['caso'].id_caso} (Distancia coseno: {c['distancia']:.4f}) ---\n{c['documento']}"
            for c in casos_similares
        ]
    )
    contexto_wiki_txt = "\n\n".join(
        [
            f"--- {w['id_seccion']} | {w['titulo_seccion']} (Distancia: {w['distancia']:.4f}) ---\n{w['contenido']}"
            for w in secciones_wiki
        ]
    )

    # 3. Inyección previa de la ventana física segura como restricciones duras en el prompt del LLM
    bat_min, bat_max = ventana["corriente_bateria_max_a"]
    fase_hw_min, fase_hw_max = ventana["corriente_fase_hw_max_a"]
    fw_min, fw_max = ventana["field_weakening_pct"]
    rampa_min, rampa_max = ventana["rampa_acelerador_ms"]
    regen_min, regen_max = ventana["frenada_regenerativa_pct"]

    caso_ref_top: CasoTuning = casos_similares[0]["caso"]
    p_top = caso_ref_top.parametros_optimos
    system_prompt = (
        "Eres el asistente de calibración de tren motriz eléctrico del taller VoltTune AI.\n"
        "REGLAS OBLIGATORIAS:\n"
        "1. Básate ESTRICTAMENTE en los casos sintéticos recuperados y en las secciones del manual proporcionadas. "
        f"Toma como referencia inicial el caso más afín ({caso_ref_top.id_caso}: "
        f"batería {p_top.corriente_bateria_max_a}A, fase {p_top.corriente_fase_max_a}A, FW {p_top.field_weakening_pct}%, "
        f"rampa {p_top.rampa_acelerador_ms}ms, regen {p_top.frenada_regenerativa_pct}%).\n"
        "2. PROHIBIDO inventar citas: en 'casos_referencia_ids' solo puedes usar IDs dentro de "
        f"{json.dumps(ids_casos_recuperados, ensure_ascii=False)} y en 'secciones_wiki_citadas' solo títulos dentro de "
        f"{json.dumps(titulos_wiki_recuperados, ensure_ascii=False)}.\n"
        "3. RESTRICCIONES FÍSICAS DURAS (VENTANA SEGURA PRECALCULADA):\n"
        f"   - corriente_bateria_max_a: entre {bat_min}A y {bat_max}A\n"
        f"   - corriente_fase_max_a: entre {fase_hw_min}A y {fase_hw_max}A, respetando ratio Fase/Batería en [1.6x, {ratio_max_ctrl:.1f}x]\n"
        f"   - field_weakening_pct: entre {fw_min}% y {fw_max}%\n"
        f"   - rampa_acelerador_ms: entre {rampa_min}ms y {rampa_max}ms\n"
        f"   - frenada_regenerativa_pct: entre {regen_min}% y {regen_max}%"
        + (f" (corriente regenerativa máxima <= {lim_regen_a}A)\n" if lim_regen_a is not None else "\n")
        + "4. CLASIFICACIÓN FUERA DE DOMINIO / ABSTENCIÓN: Si la petición del usuario es físicamente imposible en una motocicleta "
        "eléctrica, es ajena a la puesta a punto del vehículo/controladora o contradice la evidencia recuperada, "
        "DEBES devolver abstencion=true, recomendacion_aplicable=false, pasos_guiados_tecnico=[], "
        "casos_referencia_ids=[], secciones_wiki_citadas=[] y explicar el motivo en motivo_bloqueo_o_abstencion.\n"
        "5. Redacta 'justificacion_tecnica' y 'pasos_guiados_tecnico' en lenguaje técnico natural de taller, "
        "sin paréntesis ni nombres internos de variables con guiones bajos.\n"
        "6. Devuelve ÚNICAMENTE un objeto JSON válido que cumpla el esquema RecomendacionIA."
    )

    user_prompt = (
        f"ESPECIFICACIONES DE LA MOTO A CALIBRAR:\n"
        f"- Modelo: {especificaciones.modelo_moto}\n"
        f"- Voltaje nominal: {especificaciones.voltaje_nominal_v}V\n"
        f"- Capacidad de batería: {especificaciones.capacidad_bateria_ah}Ah\n"
        f"- Potencia nominal del motor: {especificaciones.potencia_motor_kw}kW\n"
        f"- Controladora: {especificaciones.tipo_controladora}\n"
        f"- Uso objetivo: {especificaciones.uso_objetivo}\n"
        f"- Peso piloto + carga: {especificaciones.peso_piloto_carga_kg}kg\n\n"
        f"VENTANA FÍSICA SEGURA OBLIGATORIA:\n"
        f"- Corriente batería: [{bat_min} A, {bat_max} A]\n"
        f"- Corriente fase: [{fase_hw_min} A, {fase_hw_max} A] (ratio [1.6x, {ratio_max_ctrl:.1f}x])\n"
        f"- Field Weakening: [{fw_min} %, {fw_max} %]\n"
        f"- Rampa acelerador: [{rampa_min} ms, {rampa_max} ms]\n"
        f"- Frenada regenerativa: [{regen_min} %, {regen_max} %]\n\n"
        f"SÍNTOMA O REQUERIMIENTO:\n{sintoma}\n\n"
        f"CASOS SINTÉTICOS RECUPERADOS (ChromaDB):\n{contexto_casos_txt}\n\n"
        f"SECCIONES DE LA WIKI (ChromaDB):\n{contexto_wiki_txt}\n"
    )

    parametros_candidatos: ParametrosControladora | None = None
    param_raw: dict[str, Any] | None = None
    casos_citados_validos: list[str] = []
    wiki_citadas_validas: list[str] = []
    justificacion_llm: str | None = None
    pasos_llm: list[str] | None = None

    try:
        cliente_ollama = obtener_cliente_ollama(timeout_s=TIMEOUT_LLM_CHAT_S)
        mensajes_llm = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        respuesta = cliente_ollama.chat(
            model=MODELO_LLM,
            messages=mensajes_llm,
            format=RecomendacionIA.model_json_schema(),
            options={"temperature": 0.2},
        )

        contenido_msg = (
            respuesta.get("message", {}).get("content", "")
            if isinstance(respuesta, dict)
            else getattr(getattr(respuesta, "message", None), "content", "")
        )
        datos_brutos = json.loads(contenido_msg)

        # Respetar estrictamente si el modelo indica abstencion=True o recomendacion_aplicable=False
        abstencion_modelo = bool(datos_brutos.get("abstencion", False))
        aplicable_modelo = bool(datos_brutos.get("recomendacion_aplicable", True))
        if abstencion_modelo or not aplicable_modelo:
            motivo_modelo = str(
                datos_brutos.get("motivo_bloqueo_o_abstencion")
                or datos_brutos.get("justificacion_tecnica")
                or "El modelo declaró abstención o no aplicabilidad para la consulta recibida."
            ).strip()
            rec_abstencion_modelo = _construir_abstencion(especificaciones, motivo_modelo)
            return {
                "recomendacion": rec_abstencion_modelo,
                "casos_recuperados": casos_similares,
                "wiki_recuperada": secciones_wiki,
                "modo_operacion": "abstencion_modelo",
                "uso_fallback": False,
                "causa_fallback": motivo_modelo,
                "estado_motor": estado_motor,
                "datos_hardware_faltantes": datos_hw_faltantes,
            }

        param_raw = datos_brutos.get("parametros_recomendados", {})
        corriente_bat_raw = int(param_raw.get("corriente_bateria_max_a", bat_min))
        corriente_fase_raw = int(param_raw.get("corriente_fase_max_a", int(corriente_bat_raw * 2.2)))
        fw_raw = int(param_raw.get("field_weakening_pct", fw_min))
        rampa_raw = int(param_raw.get("rampa_acelerador_ms", max(200, rampa_min)))
        regen_raw = int(param_raw.get("frenada_regenerativa_pct", regen_min))

        bat_pre = max(20, min(corriente_bat_raw, 500))
        fase_pre = max(int(bat_pre * 1.6) + 1, min(corriente_fase_raw, int(bat_pre * 3.0)))
        param_pre = ParametrosControladora(
            corriente_bateria_max_a=bat_pre,
            corriente_fase_max_a=fase_pre,
            field_weakening_pct=max(0, min(fw_raw, 60)),
            rampa_acelerador_ms=max(50, min(rampa_raw, 1000)),
            frenada_regenerativa_pct=max(0, min(regen_raw, 100)),
        )
        parametros_candidatos = aplicar_guardrails_fisicos(
            especificaciones,
            param_pre,
            exigir_datos_hardware_completos=False,
        )

        casos_llm = datos_brutos.get("casos_referencia_ids") or []
        wiki_llm = datos_brutos.get("secciones_wiki_citadas") or []
        casos_citados_validos, wiki_citadas_validas, citas_invalidas = validar_y_filtrar_citas_recuperadas(
            casos_llm,
            wiki_llm,
            casos_similares,
            secciones_wiki,
        )
        if citas_invalidas and not casos_citados_validos and not wiki_citadas_validas:
            motivo_citas = (
                "El modelo devolvió únicamente citas no pertenecientes a las fuentes recuperadas: "
                + "; ".join(citas_invalidas)
            )
            rec_abs_citas = _construir_abstencion(especificaciones, motivo_citas)
            return {
                "recomendacion": rec_abs_citas,
                "casos_recuperados": casos_similares,
                "wiki_recuperada": secciones_wiki,
                "modo_operacion": "abstencion_citas_invalidas",
                "uso_fallback": True,
                "causa_fallback": motivo_citas,
                "estado_motor": estado_motor,
                "datos_hardware_faltantes": datos_hw_faltantes,
            }
        if not casos_citados_validos:
            casos_citados_validos = [ids_casos_recuperados[0]]
        if not wiki_citadas_validas:
            wiki_citadas_validas = [titulos_wiki_recuperados[0]]

        justificacion_llm = str(datos_brutos.get("justificacion_tecnica", ""))
        pasos_raw = datos_brutos.get("pasos_guiados_tecnico")
        if isinstance(pasos_raw, list):
            pasos_llm = [str(p) for p in pasos_raw if str(p).strip()]
    except Exception as exc:
        uso_fallback = True
        causa_fallback = f"Fallback determinista activado ({type(exc).__name__}: {exc})"
        caso_base: CasoTuning = casos_similares[0]["caso"]
        parametros_candidatos = aplicar_guardrails_fisicos(
            especificaciones,
            caso_base.parametros_optimos,
            exigir_datos_hardware_completos=False,
        )
        casos_citados_validos = [caso_base.id_caso]
        wiki_citadas_validas = [titulos_wiki_recuperados[0]]
        justificacion_llm = None
        pasos_llm = None
        param_raw = None

    # 4. Preservar salida del LLM y añadir nota de seguridad solo si el guardrail recortó valores
    justificacion_sincronizada, pasos_sincronizados = sincronizar_texto_con_parametros_finales(
        especificaciones=especificaciones,
        parametros_finales=parametros_candidatos,
        casos_ids=casos_citados_validos,
        wiki_titulos=wiki_citadas_validas,
        justificacion_base=justificacion_llm,
        pasos_base=pasos_llm,
        parametros_originales_llm=param_raw,
    )

    aplicable_en_taller = len(datos_hw_faltantes) == 0
    motivo_bloqueo: str | None = None
    if not aplicable_en_taller:
        motivo_bloqueo = (
            "BLOQUEO DE APLICABILIDAD: Faltan referencias/revisiones o límites declarados "
            "esenciales del hardware (" + ", ".join(datos_hw_faltantes) + "). "
            "No se declara aplicable un ajuste únicamente por Ah o ratio fase/batería."
        )

    recomendacion_final = RecomendacionIA(
        parametros_recomendados=parametros_candidatos,
        casos_referencia_ids=casos_citados_validos,
        secciones_wiki_citadas=wiki_citadas_validas,
        justificacion_tecnica=justificacion_sincronizada,
        pasos_guiados_tecnico=pasos_sincronizados,
        recomendacion_aplicable=aplicable_en_taller,
        abstencion=False,
        motivo_bloqueo_o_abstencion=motivo_bloqueo,
    )

    verificar_coherencia_texto_y_parametros(
        recomendacion_final,
        casos_recuperados=casos_similares,
        wiki_recuperada=secciones_wiki,
    )

    if not aplicable_en_taller:
        modo_operacion = "bloqueado_datos_incompletos"
    elif uso_fallback:
        modo_operacion = "fallback_determinista"
    else:
        modo_operacion = "rag_llm_completo"

    return {
        "recomendacion": recomendacion_final,
        "casos_recuperados": casos_similares,
        "wiki_recuperada": secciones_wiki,
        "modo_operacion": modo_operacion,
        "uso_fallback": uso_fallback,
        "causa_fallback": causa_fallback,
        "estado_motor": estado_motor,
        "datos_hardware_faltantes": datos_hw_faltantes,
    }


def _tiene_soporte_documental_chat(
    secciones_wiki: list[dict],
    umbral_distancia: float = UMBRAL_DISTANCIA_WIKI_CHAT,
) -> tuple[bool, str]:
    """
    Comprueba mediante la distancia semántica de ChromaDB si la consulta del usuario
    cuenta con evidencia documental dentro del umbral configurado.
    """
    if not secciones_wiki:
        return (
            False,
            "Ahora mismo no puedo consultar el manual de la moto para darte un dato seguro, así que prefiero no inventarme ningún ajuste.",
        )

    secciones_en_umbral = filtrar_secciones_wiki_por_distancia(
        secciones_wiki,
        umbral_distancia=umbral_distancia,
    )
    if not secciones_en_umbral:
        return (
            False,
            "Sobre esa cuestión tan específica no tengo información suficiente para darte una respuesta fiable, así que prefiero no recomendarte cambios a ciegas.",
        )

    return True, ""


def _extraer_texto_respuesta_chat_llm(contenido_raw: str) -> str:
    """
    Extrae el mensaje conversacional si el modelo devuelve JSON estructurado
    (ej. con campos 'respuesta', 'motivo_bloqueo_o_abstencion' o 'justificacion_tecnica')
    o devuelve el texto plano limpio.
    """
    texto_strip = contenido_raw.strip()
    if texto_strip.startswith("{") and texto_strip.endswith("}"):
        try:
            datos = json.loads(texto_strip)
            if isinstance(datos, dict):
                if datos.get("abstencion") is True or datos.get("recomendacion_aplicable") is False:
                    motivo = (
                        datos.get("respuesta")
                        or datos.get("motivo_bloqueo_o_abstencion")
                        or datos.get("justificacion_tecnica")
                        or ""
                    )
                    if motivo:
                        return _limpiar_parentesis_tecnicos(str(motivo).strip())
                for campo in ("respuesta", "motivo_bloqueo_o_abstencion", "justificacion_tecnica"):
                    val = datos.get(campo)
                    if isinstance(val, str) and val.strip():
                        return _limpiar_parentesis_tecnicos(val.strip())
        except Exception:
            pass
    return _limpiar_parentesis_tecnicos(texto_strip)


def consultar_asistente_chat(
    mensaje_usuario: str,
    especificaciones: EspecificacionesMoto,
    recomendacion_actual: RecomendacionIA | None = None,
    historial_chat: list[dict] | None = None,
    umbral_distancia_wiki: float = UMBRAL_DISTANCIA_WIKI_CHAT,
) -> str:
    """
    Responde de forma natural y conversacional combinando:
    1. Filtrado por umbral de distancia semántica en ChromaDB sobre las secciones de la Wiki.
    2. Inyección previa de la ventana física segura de la motocicleta en el prompt.
    3. Clasificación y respuesta por el LLM (con instrucciones explícitas de abstención fuera de dominio).
    """
    if not mensaje_usuario or len(mensaje_usuario.strip()) < 2:
        return (
            "Cuéntame un poco más sobre qué notas en la moto o cómo te gustaría que respondiera "
            "para que pueda ayudarte."
        )

    secciones_wiki: list[dict] = []
    error_wiki: str | None = None
    try:
        secciones_wiki = buscar_secciones_wiki(mensaje_usuario, top_k=2)
    except Exception as exc:
        error_wiki = str(exc)

    if error_wiki:
        return (
            "Ahora mismo tengo un problema para consultar los datos de la moto y prefiero no inventarme "
            "ninguna configuración. Inténtalo de nuevo en unos segundos."
        )

    tiene_evidencia, motivo_sin_evidencia = _tiene_soporte_documental_chat(
        secciones_wiki,
        umbral_distancia=umbral_distancia_wiki,
    )
    if not tiene_evidencia:
        return motivo_sin_evidencia

    secciones_filtradas = filtrar_secciones_wiki_por_distancia(
        secciones_wiki,
        umbral_distancia=umbral_distancia_wiki,
    )
    contexto_wiki = "\n\n".join(
        [
            f"[{w['titulo_seccion']}]\n{_limpiar_parentesis_tecnicos(w['contenido'])}"
            for w in secciones_filtradas
        ]
    )

    ventana = calcular_ventana_fisica_segura(especificaciones, exigir_datos_hardware_completos=False)
    bat_min, bat_max = ventana["corriente_bateria_max_a"]
    fase_min, fase_max = ventana["corriente_fase_hw_max_a"]
    fw_min, fw_max = ventana["field_weakening_pct"]
    rampa_min, rampa_max = ventana["rampa_acelerador_ms"]
    regen_min, regen_max = ventana["frenada_regenerativa_pct"]

    resumen_recomendacion = "Todavía no hemos calculado un ajuste concreto."
    if recomendacion_actual is not None and not recomendacion_actual.abstencion:
        p = recomendacion_actual.parametros_recomendados
        resumen_recomendacion = (
            f"Ajuste recomendado actual: batería en {p.corriente_bateria_max_a} A, "
            f"fuerza de motor en {p.corriente_fase_max_a} A, ayuda en velocidad punta al {p.field_weakening_pct} %, "
            f"respuesta del acelerador en {p.rampa_acelerador_ms} ms y retención al {p.frenada_regenerativa_pct} %."
        )

    system_prompt = (
        "Eres un mecánico e ingeniero experto en motos eléctricas del taller VoltTune AI que habla de tú a tú con el motorista, "
        "con un tono cercano, claro y cotidiano.\n"
        f"MOTO ACTUAL: {especificaciones.modelo_moto} de {especificaciones.voltaje_nominal_v}V y "
        f"{especificaciones.capacidad_bateria_ah}Ah, motor de {especificaciones.potencia_motor_kw}kW, "
        f"controladora {especificaciones.tipo_controladora}, uso {especificaciones.uso_objetivo}.\n"
        f"VENTANA FÍSICA SEGURA DE ESTE VEHÍCULO: batería [{bat_min} A, {bat_max} A], fase [{fase_min} A, {fase_max} A], "
        f"debilitamiento de campo [{fw_min} %, {fw_max} %], rampa [{rampa_min} ms, {rampa_max} ms], "
        f"frenada regenerativa [{regen_min} %, {regen_max} %].\n"
        f"AJUSTE EN PANTALLA: {resumen_recomendacion}\n\n"
        f"INFORMACIÓN DE REFERENCIA:\n{contexto_wiki}\n\n"
        "REGLAS DE ESTILO Y DOMINIO:\n"
        "- Si el usuario pide algo físicamente imposible en una motocicleta o pregunta por temas "
        "ajenos a la mecánica y electrónica del vehículo, recházalo con "
        "naturalidad explicando que en el taller solo te encargas de la parte eléctrica y la puesta a punto de la moto.\n"
        "- Responde en 1 o 2 párrafos cortos y directos.\n"
        "- Prohibido usar paréntesis con aclaraciones técnicas, nombres internos del sistema con guiones bajos o listas robóticas.\n"
        "- Respeta siempre los rangos de la ventana física segura y apóyate únicamente en la información de referencia."
    )

    mensajes: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if historial_chat:
        for turno in historial_chat:
            rol = str(turno.get("role", "user"))
            contenido = str(turno.get("content", ""))
            if rol in ("user", "assistant") and contenido:
                mensajes.append({"role": rol, "content": contenido})

    mensajes.append({"role": "user", "content": mensaje_usuario})

    try:
        cliente_ollama = obtener_cliente_ollama(timeout_s=TIMEOUT_LLM_CHAT_S)
        respuesta = cliente_ollama.chat(
            model=MODELO_LLM,
            messages=mensajes,
            options={"temperature": 0.2},
        )
        texto = (
            respuesta.get("message", {}).get("content", "")
            if isinstance(respuesta, dict)
            else getattr(getattr(respuesta, "message", None), "content", "")
        )
        if texto and str(texto).strip():
            return _extraer_texto_respuesta_chat_llm(str(texto))
    except Exception:
        pass

    return (
        f"En tu {especificaciones.modelo_moto} con controladora {especificaciones.tipo_controladora}, lo ideal es mantener "
        f"la corriente de batería entre {bat_min} A y {bat_max} A y la rampa a partir de {rampa_min} ms para que responda "
        f"con suavidad y dentro de los márgenes térmicos del estator."
    )
