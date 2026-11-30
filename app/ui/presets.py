"""Preajustes de demostración, autocompletado de hardware y cálculo de márgenes de seguridad para VoltTune AI."""

from __future__ import annotations

from typing import Any

from database import (
    CATALOGO_LIMITES_CONTROLADORAS,
    EspecificacionesMoto,
    ParametrosControladora,
)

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
