"""
Motor RAG, Guardrails de reglas físicas simplificadas, verificación de citas y asistente conversacional
para VoltTune AI.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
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
UMBRAL_DISTANCIA_WIKI_CHAT = 1.20

_TERMINOS_DOMINIO_PROTOTIPO = {
    "motor",
    "bateria",
    "corriente",
    "fase",
    "rampa",
    "acelerador",
    "regenerativa",
    "regeneracion",
    "regen",
    "frenada",
    "freno",
    "weakening",
    "campo",
    "debilitamiento",
    "hall",
    "sensor",
    "sensores",
    "temperatura",
    "termica",
    "termico",
    "estator",
    "mosfet",
    "bms",
    "voltaje",
    "tension",
    "controladora",
    "fardriver",
    "nd72300",
    "nd96530",
    "votol",
    "em150",
    "sabvoton",
    "svmc72150",
    "sevcon",
    "gen4",
    "tiron",
    "tirones",
    "autonomia",
    "calibrar",
    "calibracion",
    "calibro",
    "angulo",
    "saturacion",
    "ajuste",
    "ajustar",
    "ajusto",
    "par",
    "velocidad",
    "punta",
    "enduro",
    "urbano",
    "reparto",
    "touring",
    "deportivo",
    "tasa",
    "ratio",
    "acelera",
    "acelerar",
    "aceleracion",
    "frena",
    "frenar",
    "fuerza",
    "empuje",
    "salida",
    "arranque",
    "arrancar",
    "suave",
    "suavidad",
    "brusco",
    "brusca",
    "bruscos",
    "calienta",
    "caliente",
    "calentar",
    "calentamiento",
    "dura",
    "duracion",
    "gasta",
    "gaste",
    "consumo",
    "consume",
    "subida",
    "subidas",
    "cuesta",
    "cuestas",
    "bajada",
    "bajadas",
    "trialera",
    "trialeras",
    "ciudad",
    "carretera",
    "circuito",
    "curva",
    "recta",
    "lluvia",
    "mojado",
    "tierra",
    "barro",
    "rueda",
    "patina",
    "bloqueo",
    "bloquea",
    "retencion",
    "retiene",
    "gas",
    "puno",
    "potencia",
    "amperios",
    "voltios",
    "configurar",
    "configuracion",
    "recomendar",
    "recomendacion",
    "sintoma",
    "prueba",
    "correr",
    "corre",
    "rapido",
    "rapida",
    "lento",
    "lenta",
}

_TERMINOS_IMPOSIBLES_FISICAMENTE = {
    "alas",
    "volar",
    "vuele",
    "vuelo",
    "cohete",
    "cohetes",
    "levitar",
    "levite",
    "submarino",
    "nadar",
    "navegar",
    "teletransportar",
    "invisible",
    "laser",
    "misil",
    "paella",
    "receta",
    "cocinar",
    "futbol",
}

_TERMINOS_SALUDO_CONVERSACION = {
    "hola",
    "buenas",
    "buenos",
    "saludos",
    "ayuda",
    "ayudame",
}


def _normalizar_texto(texto: str) -> str:
    """Elimina tildes y pasa a minúsculas para comparaciones léxicas deterministas."""
    nfkd = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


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


def aplicar_guardrails_fisicos(
    especificaciones: EspecificacionesMoto,
    parametros: ParametrosControladora,
    exigir_datos_hardware_completos: bool = False,
) -> ParametrosControladora:
    """
    Aplica la ventana de reglas físicas simplificadas del prototipo sobre los parámetros propuestos.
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


def sincronizar_texto_con_parametros_finales(
    especificaciones: EspecificacionesMoto,
    parametros_finales: ParametrosControladora,
    casos_ids: list[str],
    wiki_titulos: list[str],
    justificacion_base: str | None = None,
) -> tuple[str, list[str]]:
    """
    Garantiza que la justificación técnica y las instrucciones paso a paso utilicen exactamente
    los valores de parametros_finales y citen exclusivamente las fuentes recuperadas validadas.
    """
    ratio_fb = parametros_finales.corriente_fase_max_a / parametros_finales.corriente_bateria_max_a
    tasa_c = parametros_finales.corriente_bateria_max_a / especificaciones.capacidad_bateria_ah
    corriente_regen_a = (
        parametros_finales.corriente_bateria_max_a * parametros_finales.frenada_regenerativa_pct
    ) / 100.0

    citas_casos_str = ", ".join(casos_ids) if casos_ids else "sin casos aplicables"
    citas_wiki_str = ", ".join(wiki_titulos) if wiki_titulos else "sin secciones aplicables"

    resumen_exacto = (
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

    observacion_llm = ""
    if justificacion_base and justificacion_base.strip():
        just_limpia = _limpiar_parentesis_tecnicos(justificacion_base.strip())
        citas_en_texto = re.findall(r"TUN-\d{3,}", just_limpia)
        tiene_cita_falsa = any(cid not in casos_ids for cid in citas_en_texto)
        tiene_var_interna = any(
            v in just_limpia
            for v in (
                "corriente_bateria_max_a",
                "corriente_fase_max_a",
                "field_weakening_pct",
                "rampa_acelerador_ms",
                "frenada_regenerativa_pct",
            )
        )
        numeros_exactos_presentes = all(
            token in just_limpia
            for token in [
                f"{parametros_finales.corriente_bateria_max_a}",
                f"{parametros_finales.corriente_fase_max_a}",
                f"{parametros_finales.field_weakening_pct}%",
                f"{parametros_finales.rampa_acelerador_ms}",
                f"{parametros_finales.frenada_regenerativa_pct}%",
            ]
        )
        if not tiene_cita_falsa and not tiene_var_interna and numeros_exactos_presentes:
            observacion_llm = f" {just_limpia}"

    justificacion_final = resumen_exacto + observacion_llm

    pasos_finales = [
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

    return justificacion_final, pasos_finales


def verificar_coherencia_texto_y_parametros(
    recomendacion: RecomendacionIA,
    casos_recuperados: list[dict] | None = None,
    wiki_recuperada: list[dict] | None = None,
) -> None:
    """
    Valida matemáticamente que la justificación, los pasos guiados y las citas coincidan
    al 100% con parametros_recomendados y las fuentes recuperadas. Lanza ErrorValidacionFisica si hay contradicción.
    """
    if recomendacion.abstencion:
        if recomendacion.casos_referencia_ids or recomendacion.secciones_wiki_citadas:
            raise ErrorValidacionFisica(
                "En estado de abstención no se permite citar casos ni secciones de la Wiki."
            )
        return

    p = recomendacion.parametros_recomendados
    texto_completo = recomendacion.justificacion_tecnica + "\n" + "\n".join(recomendacion.pasos_guiados_tecnico)

    pares_tokens = [
        (f"{p.corriente_bateria_max_a}A", f"{p.corriente_bateria_max_a} A"),
        (f"{p.corriente_fase_max_a}A", f"{p.corriente_fase_max_a} A"),
        (f"{p.field_weakening_pct}%", f"{p.field_weakening_pct} %"),
        (f"{p.rampa_acelerador_ms}ms", f"{p.rampa_acelerador_ms} ms"),
        (f"{p.frenada_regenerativa_pct}%", f"{p.frenada_regenerativa_pct} %"),
    ]
    for tok_compacto, tok_espaciado in pares_tokens:
        if tok_compacto not in recomendacion.justificacion_tecnica and tok_espaciado not in recomendacion.justificacion_tecnica:
            raise ErrorValidacionFisica(
                f"Contradicción detectada: el parámetro final '{tok_compacto}' no figura en justificacion_tecnica."
            )
        if not any(tok_compacto in paso or tok_espaciado in paso for paso in recomendacion.pasos_guiados_tecnico):
            raise ErrorValidacionFisica(
                f"Contradicción detectada: el parámetro final '{tok_compacto}' no figura en pasos_guiados_tecnico."
            )

    patrones_campos = [
        (r"corriente_bateria_max_a\s*=\s*(\d+)\s*A", p.corriente_bateria_max_a, "corriente_bateria_max_a"),
        (r"corriente_fase_max_a\s*=\s*(\d+)\s*A", p.corriente_fase_max_a, "corriente_fase_max_a"),
        (r"field_weakening_pct\s*=\s*(\d+)\s*%", p.field_weakening_pct, "field_weakening_pct"),
        (r"rampa_acelerador_ms\s*=\s*(\d+)\s*ms", p.rampa_acelerador_ms, "rampa_acelerador_ms"),
        (r"frenada_regenerativa_pct\s*=\s*(\d+)\s*%", p.frenada_regenerativa_pct, "frenada_regenerativa_pct"),
    ]
    for patron, esperado, nombre in patrones_campos:
        for coincidencia in re.findall(patron, texto_completo):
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


def es_peticion_imposible_o_ajena(texto: str) -> tuple[bool, str]:
    """
    Detecta de forma determinista si lo que pide el usuario es físicamente imposible en una moto
    (como ponerle alas o volar) o si no guarda relación con el comportamiento del vehículo.
    """
    texto_norm = _normalizar_texto(texto).strip()
    if len(texto_norm) < 3:
        return True, (
            "Cuéntame un poco más sobre qué notas en la moto o cómo te gustaría que respondiera "
            "para que pueda ayudarte."
        )

    tokens = set(re.findall(r"[a-z0-9]{3,}", texto_norm))
    if tokens & _TERMINOS_IMPOSIBLES_FISICAMENTE:
        return True, (
            "¡Ya me gustaría poder ponerle alas o hacer inventos así! Por ahora solo me encargo de cómo "
            "responde la parte eléctrica de la moto. Eso sí, si lo que buscas es que salga con más fuerza "
            "al dar gas, que corra más o que vaya más suave, dime qué notas al conducirla y te preparo el ajuste."
        )

    palabras_utiles = {
        tok for tok in re.findall(r"[a-z0-9]{4,}", texto_norm)
        if tok not in {"como", "para", "este", "esta", "cual", "cuando", "donde", "porque", "moto", "tiene", "tenga", "hacer", "puedo", "quiero"}
    }
    if not (palabras_utiles & _TERMINOS_DOMINIO_PROTOTIPO):
        return True, (
            "Con eso no te puedo ayudar porque solo me dedico a la puesta a punto de la moto. "
            "Si quieres cambiar cómo acelera, ganar autonomía, evitar que se caliente o ajustar la retención "
            "al soltar el acelerador, dime qué necesitas y lo vemos enseguida."
        )

    return False, ""


def generar_recomendacion_rag(
    especificaciones: EspecificacionesMoto,
    sintoma: str,
    top_k_casos: int = 3,
    top_k_wiki: int = 3,
    exigir_datos_hardware_completos: bool = False,
) -> dict[str, Any]:
    """
    Orquesta la recuperación vectorial, la inferencia en Ollama y la validación de reglas físicas.
    - Respeta estrictamente `abstencion=True` o `recomendacion_aplicable=False` devueltos por el modelo.
    - Nunca convierte una abstención del modelo ni un fallo de validación en `recomendacion_aplicable=True`.
    - Usa exclusivamente `obtener_cliente_ollama` (sin llamadas globales a `ollama.*`).
    """
    calcular_ventana_fisica_segura(
        especificaciones,
        exigir_datos_hardware_completos=exigir_datos_hardware_completos,
    )
    datos_hw_faltantes = especificaciones.verificar_completitud_hardware_taller()

    estado_ollama = verificar_estado_ollama()
    causa_fallback: str | None = None
    uso_fallback = False

    casos_similares: list[dict] = []
    secciones_wiki: list[dict] = []
    error_chroma: str | None = None
    try:
        inicializar_base_vectorial(forzar_reindexado=False)
        casos_similares = buscar_casos_similares(especificaciones, sintoma, top_k=top_k_casos)
        consulta_wiki = f"{especificaciones.uso_objetivo} {especificaciones.tipo_controladora} {sintoma}"
        secciones_wiki = buscar_secciones_wiki(consulta_wiki, top_k=top_k_wiki)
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
            else "No se recuperaron casos o secciones de la Wiki suficientes para respaldar la recomendación."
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

    es_imposible, motivo_imposible = es_peticion_imposible_o_ajena(sintoma)
    if es_imposible:
        rec_imposible = _construir_abstencion(especificaciones, motivo_imposible)
        return {
            "recomendacion": rec_imposible,
            "casos_recuperados": [],
            "wiki_recuperada": [],
            "modo_operacion": "abstencion_fuera_dominio",
            "uso_fallback": False,
            "causa_fallback": motivo_imposible,
            "estado_motor": estado_motor,
            "datos_hardware_faltantes": datos_hw_faltantes,
        }

    ids_casos_recuperados = [c["caso"].id_caso for c in casos_similares]
    titulos_wiki_recuperados = [w["titulo_seccion"] for w in secciones_wiki]

    ventana = calcular_ventana_fisica_segura(especificaciones, exigir_datos_hardware_completos=False)
    contexto_casos_txt = "\n\n".join(
        [
            f"--- CASO {c['caso'].id_caso} (Distancia coseno: {c['distancia']:.4f}) ---\n{c['documento']}"
            for c in casos_similares
        ]
    )
    contexto_wiki_txt = "\n\n".join(
        [
            f"--- {w['id_seccion']} | {w['titulo_seccion']} ---\n{w['contenido']}"
            for w in secciones_wiki
        ]
    )

    caso_ref_top: CasoTuning = casos_similares[0]["caso"]
    p_top = caso_ref_top.parametros_optimos
    system_prompt = (
        "Eres el asistente de calibración de tren motriz eléctrico del taller VoltTune AI.\n"
        "REGLAS OBLIGATORIAS:\n"
        "1. Básate ESTRICTAMENTE en los casos sintéticos recuperados y en las secciones de la Wiki proporcionadas. "
        f"Toma como punto de partida muy cercano los parámetros del caso más similar ({caso_ref_top.id_caso}: "
        f"batería {p_top.corriente_bateria_max_a}A, fase {p_top.corriente_fase_max_a}A, FW {p_top.field_weakening_pct}%, "
        f"rampa {p_top.rampa_acelerador_ms}ms, regen {p_top.frenada_regenerativa_pct}%).\n"
        "2. PROHIBIDO inventar citas: en 'casos_referencia_ids' solo puedes usar IDs dentro de "
        f"{json.dumps(ids_casos_recuperados, ensure_ascii=False)} y en 'secciones_wiki_citadas' solo títulos dentro de "
        f"{json.dumps(titulos_wiki_recuperados, ensure_ascii=False)}.\n"
        f"3. Respeta la ventana física calculada para esta moto: corriente_bateria_max_a en {ventana['corriente_bateria_max_a']}, "
        f"corriente_fase_max_a <= {ventana['corriente_fase_hw_max_a'][1]}A, "
        f"field_weakening_pct en {ventana['field_weakening_pct']}, "
        f"rampa_acelerador_ms en {ventana['rampa_acelerador_ms']}, "
        f"frenada_regenerativa_pct en {ventana['frenada_regenerativa_pct']}.\n"
        "4. Si la consulta no puede resolverse con la evidencia proporcionada, devuelve abstencion=true y recomendacion_aplicable=false.\n"
        "5. Devuelve ÚNICAMENTE un objeto JSON válido que cumpla el esquema RecomendacionIA."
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
        f"SÍNTOMA O REQUERIMIENTO:\n{sintoma}\n\n"
        f"CASOS SINTÉTICOS RECUPERADOS (ChromaDB):\n{contexto_casos_txt}\n\n"
        f"SECCIONES DE LA WIKI (ChromaDB):\n{contexto_wiki_txt}\n"
    )

    parametros_candidatos: ParametrosControladora | None = None
    casos_citados_validos: list[str] = []
    wiki_citadas_validas: list[str] = []
    justificacion_llm: str | None = None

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
        corriente_bat_raw = int(param_raw.get("corriente_bateria_max_a", ventana["corriente_bateria_max_a"][0]))
        corriente_fase_raw = int(param_raw.get("corriente_fase_max_a", int(corriente_bat_raw * 2.2)))
        fw_raw = int(param_raw.get("field_weakening_pct", ventana["field_weakening_pct"][0]))
        rampa_raw = int(param_raw.get("rampa_acelerador_ms", max(200, ventana["rampa_acelerador_ms"][0])))
        regen_raw = int(param_raw.get("frenada_regenerativa_pct", ventana["frenada_regenerativa_pct"][0]))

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

    justificacion_sincronizada, pasos_sincronizados = sincronizar_texto_con_parametros_finales(
        especificaciones=especificaciones,
        parametros_finales=parametros_candidatos,
        casos_ids=casos_citados_validos,
        wiki_titulos=wiki_citadas_validas,
        justificacion_base=justificacion_llm,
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


def _limpiar_parentesis_tecnicos(texto: str) -> str:
    """Elimina paréntesis con nombres internos de variables o códigos técnicos para mantener un lenguaje natural."""
    limpio = re.sub(r"\s*\([^)]*_[a-z0-9_]+[^)]*\)", "", texto)
    limpio = re.sub(r"\s*\((?:1\.6x|2\.0x|2\.4x|2\.7x|3\.0x|0\.6C|4\.0C|dI/dt|I\^2)[^)]*\)", "", limpio)
    limpio = re.sub(r"`([a-z0-9_]+_[a-z0-9_]+)`", "", limpio)
    return re.sub(r"  +", " ", limpio).strip()


def _tiene_soporte_documental_chat(
    mensaje_usuario: str,
    secciones_wiki: list[dict],
    umbral_distancia: float = UMBRAL_DISTANCIA_WIKI_CHAT,
) -> tuple[bool, str]:
    """
    Comprueba determinísticamente si la consulta del usuario cuenta con evidencia suficiente
    en las secciones recuperadas de la Wiki y en el dominio de la motocicleta.
    """
    es_imposible_o_ajena, motivo_ajeno = es_peticion_imposible_o_ajena(mensaje_usuario)
    if es_imposible_o_ajena:
        return False, motivo_ajeno

    if not secciones_wiki:
        return (
            False,
            "Ahora mismo no puedo consultar el manual de la moto para darte un dato seguro, así que prefiero no inventarme ningún ajuste.",
        )

    secciones_en_umbral = [
        w for w in secciones_wiki if float(w.get("distancia", 999.0)) <= umbral_distancia
    ]
    if not secciones_en_umbral:
        return (
            False,
            "Sobre esa cuestión tan específica no tengo información suficiente para darte una respuesta fiable, así que prefiero no recomendarte cambios a ciegas.",
        )

    return True, ""


def consultar_asistente_chat(
    mensaje_usuario: str,
    especificaciones: EspecificacionesMoto,
    recomendacion_actual: RecomendacionIA | None = None,
    historial_chat: list[dict] | None = None,
) -> str:
    """
    Responde de forma natural y conversacional basándose en la documentación de la motocicleta.
    Si la consulta pide algo imposible o fuera del ámbito del vehículo, responde con naturalidad sin inventar ajustes.
    """
    consulta_norm = _normalizar_texto(mensaje_usuario).strip()
    tokens_cortos = set(re.findall(r"[a-z0-9]{3,}", consulta_norm))
    if (
        tokens_cortos & _TERMINOS_SALUDO_CONVERSACION
        and not (tokens_cortos & _TERMINOS_DOMINIO_PROTOTIPO)
        and not (tokens_cortos & _TERMINOS_IMPOSIBLES_FISICAMENTE)
    ):
        return (
            f"¡Hola! Estamos viendo tu {especificaciones.modelo_moto}. Cuéntame con tus palabras qué notas al llevarla "
            f"o qué te gustaría cambiar —por ejemplo, que acelere más suave, que suba con más fuerza o que te dure "
            f"más la batería— y vemos cómo dejarla a tu gusto."
        )

    es_imposible_o_ajena, motivo_ajeno = es_peticion_imposible_o_ajena(mensaje_usuario)
    if es_imposible_o_ajena:
        return motivo_ajeno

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

    tiene_evidencia, motivo_sin_evidencia = _tiene_soporte_documental_chat(mensaje_usuario, secciones_wiki)
    if not tiene_evidencia:
        return motivo_sin_evidencia

    contexto_wiki = "\n\n".join(
        [
            f"[{w['titulo_seccion']}]\n{_limpiar_parentesis_tecnicos(w['contenido'])}"
            for w in secciones_wiki
        ]
    )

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
        f"AJUSTE EN PANTALLA: {resumen_recomendacion}\n\n"
        f"INFORMACIÓN DE REFERENCIA:\n{contexto_wiki}\n\n"
        "REGLAS DE ESTILO:\n"
        "- Responde como en una charla normal de WhatsApp o en persona, en 1 o 2 párrafos cortos y directos.\n"
        "- Prohibido usar paréntesis con aclaraciones técnicas, nombres internos del sistema, siglas raras o listas robóticas.\n"
        "- Explica las cosas pensando en lo que siente el piloto al conducir la moto y apóyate solo en los datos reales de arriba."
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
        if texto and texto.strip():
            return _limpiar_parentesis_tecnicos(str(texto).strip())
    except Exception:
        pass

    if any(k in consulta_norm for k in ("calienta", "calor", "temperatura", "termic", "estator")):
        return (
            f"Para evitar que la {especificaciones.modelo_moto} se caliente más de la cuenta, lo más importante es "
            f"no pasarse con la fuerza de arranque ni con la ayuda en alta velocidad, y vigilar que el motor se mantenga "
            f"por debajo de los 100 °C cuando le exiges seguido."
        )
    if any(k in consulta_norm for k in ("hall", "sensor", "sensores", "angulo", "calibr")):
        return (
            f"En la {especificaciones.tipo_controladora}, lo ideal antes de salir a rodar es subir la rueda trasera "
            f"al caballete y hacer el reconocimiento automático del motor para que lea bien la posición y arranque "
            f"limpio y sin tirones."
        )
    if any(k in consulta_norm for k in ("rampa", "acelerador", "tiron", "suave", "lluvia", "gas")):
        return (
            f"Si notas que la {especificaciones.modelo_moto} sale demasiado brusca al dar gas, subir el tiempo de respuesta "
            f"del acelerador hacia los 350 o 450 ms hace que la potencia entre mucho más dulce y fácil de controlar."
        )
    if any(k in consulta_norm for k in ("regen", "freno", "frenada", "retencion", "bateria", "autonomia")):
        return (
            f"Para ganar autonomía y cuidar los frenos en tu {especificaciones.modelo_moto}, llevar una retención moderada "
            f"al soltar el acelerador ayuda a recuperar batería sin llegar a bloquear la rueda trasera."
        )

    return (
        f"En tu {especificaciones.modelo_moto} con controladora {especificaciones.tipo_controladora}, lo ideal es llevar "
        f"un equilibrio suave entre la entrega de la batería y el empuje del motor para que responda con soltura sin calentarse."
    )
