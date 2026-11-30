"""Paquete del motor RAG, Guardrails físicos, validación de citas y asistente técnico para VoltTune AI."""

from engine.rag_engine import (
    MODELO_LLM,
    aplicar_guardrails_fisicos,
    consultar_asistente_chat,
    es_peticion_imposible_o_ajena,
    generar_recomendacion_rag,
    sincronizar_texto_con_parametros_finales,
    validar_y_filtrar_citas_recuperadas,
    verificar_coherencia_texto_y_parametros,
    verificar_estado_ollama,
)

__all__ = [
    "MODELO_LLM",
    "verificar_estado_ollama",
    "aplicar_guardrails_fisicos",
    "validar_y_filtrar_citas_recuperadas",
    "sincronizar_texto_con_parametros_finales",
    "verificar_coherencia_texto_y_parametros",
    "es_peticion_imposible_o_ajena",
    "generar_recomendacion_rag",
    "consultar_asistente_chat",
]
