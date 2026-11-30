"""Paquete de componentes y vistas de interfaz de usuario en Streamlit para VoltTune AI."""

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
    construir_especificaciones_desde_preset,
)
from app.ui.session import (
    RUTA_ASSETS,
    RUTA_ESTILOS_CSS,
    _inicializar_session_state,
    _inyectar_css_minimalista,
    _reiniciar_checklist_calibracion,
    ejecutar_calculo_rag_en_sesion,
    invalidar_resultado_previo_ui,
)
from app.ui.sidebar import (
    _mostrar_logo_svg,
    _sincronizar_base_vectorial_arranque,
    renderizar_sidebar,
)
from app.ui.views import (
    renderizar_cabecera_contexto_activo,
    renderizar_pestana_ajustes_moto,
    renderizar_pestana_aprendizaje_continuo,
    renderizar_pestana_chat,
    renderizar_pestana_comparativa_curvas,
    renderizar_pestana_explicabilidad,
    renderizar_pestana_explorador,
    renderizar_tarjetas_superiores,
)

__all__ = [
    "CONTROLADORAS_OFICIALES",
    "PREAJUSTES_DEMO",
    "USOS_OBJETIVO_OFICIALES",
    "RUTA_ASSETS",
    "RUTA_ESTILOS_CSS",
    "autocompletar_hardware_por_controladora",
    "calcular_margenes_seguridad_hardware",
    "construir_especificaciones_desde_preset",
    "generar_dataframe_curva_acelerador",
    "generar_ficha_tecnica_markdown",
    "_formatear_resumen_amigable_chat",
    "_inyectar_css_minimalista",
    "_inicializar_session_state",
    "_reiniciar_checklist_calibracion",
    "invalidar_resultado_previo_ui",
    "ejecutar_calculo_rag_en_sesion",
    "_mostrar_logo_svg",
    "_sincronizar_base_vectorial_arranque",
    "renderizar_sidebar",
    "renderizar_cabecera_contexto_activo",
    "renderizar_tarjetas_superiores",
    "renderizar_pestana_explicabilidad",
    "renderizar_pestana_chat",
    "renderizar_pestana_ajustes_moto",
    "renderizar_pestana_comparativa_curvas",
    "renderizar_pestana_aprendizaje_continuo",
    "renderizar_pestana_explorador",
]
