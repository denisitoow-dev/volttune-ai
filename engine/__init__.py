"""Paquete del motor RAG, Guardrails físicos, validación de citas y asistente técnico para VoltTune AI."""

from engine.rag_engine import (
    MODELO_LLM,
    UMBRAL_DISTANCIA_CASOS_RAG,
    UMBRAL_DISTANCIA_WIKI_CHAT,
    UMBRAL_DISTANCIA_WIKI_RAG,
    aplicar_guardrails_fisicos,
    consultar_asistente_chat,
    filtrar_secciones_wiki_por_distancia,
    filtrar_y_priorizar_casos_recuperados,
    generar_recomendacion_rag,
    sincronizar_texto_con_parametros_finales,
    validar_y_filtrar_citas_recuperadas,
    verificar_coherencia_texto_y_parametros,
    verificar_estado_ollama,
)

__all__ = [
    "MODELO_LLM",
    "UMBRAL_DISTANCIA_CASOS_RAG",
    "UMBRAL_DISTANCIA_WIKI_RAG",
    "UMBRAL_DISTANCIA_WIKI_CHAT",
    "verificar_estado_ollama",
    "aplicar_guardrails_fisicos",
    "filtrar_y_priorizar_casos_recuperados",
    "filtrar_secciones_wiki_por_distancia",
    "validar_y_filtrar_citas_recuperadas",
    "sincronizar_texto_con_parametros_finales",
    "verificar_coherencia_texto_y_parametros",
    "generar_recomendacion_rag",
    "consultar_asistente_chat",
]
