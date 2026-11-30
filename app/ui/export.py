"""Formateo de órdenes de taller en Markdown y resúmenes conversacionales para VoltTune AI."""

from __future__ import annotations

from datetime import date

from app.ui.presets import calcular_margenes_seguridad_hardware
from database import (
    EspecificacionesMoto,
    RecomendacionIA,
    calcular_hash_configuracion,
    calcular_ventana_fisica_segura,
)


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
