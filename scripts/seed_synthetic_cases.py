"""
Generador determinista y reproducible de casos sintéticos de calibración para VoltTune AI.

Conserva intactos los 8 casos base (TUN-001 a TUN-008) y genera 52 casos adicionales
(TUN-009 a TUN-060) cubriendo de forma equilibrada controladoras comerciales, voltajes
nominales (48V, 60V, 72V, 84V, 96V), los 5 perfiles de conducción, síntomas reales de taller
y estados de validación/cuarentena. Todos los registros son validados contra los esquemas
Pydantic v2 y la ventana física segura de database/schemas.py antes de persistirse.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
from typing import Any

RUTA_RAIZ = Path(__file__).resolve().parent.parent
if str(RUTA_RAIZ) not in sys.path:
    sys.path.insert(0, str(RUTA_RAIZ))

from database.schemas import (
    CATALOGO_LIMITES_CONTROLADORAS,
    CasoTuning,
    EspecificacionesMoto,
    MedicionesPruebaTaller,
    ParametrosControladora,
    calcular_hash_configuracion,
    calcular_ventana_fisica_segura,
    validar_restricciones_fisicas,
    verificar_criterios_caso_validado,
)

SEMILLA_DETERMINISTA = 42
RUTA_CASOS_JSON = RUTA_RAIZ / "data" / "casos_historicos.json"

# Configuraciones base por combinación (controladora, voltaje_nominal_v, capacidad_ah, potencia_kw, motor_ref, bms_ref, v_max_pack)
CONFIGURACIONES_HARDWARE: list[dict[str, Any]] = [
    # 48V (Fardriver ND72300, Votol EM-150, Sabvoton SVMC72150)
    {
        "tipo_controladora": "Fardriver ND72300",
        "voltaje_nominal_v": 48,
        "capacidad_bateria_ah": 45,
        "potencia_motor_kw": 3.5,
        "voltaje_max_pack_v": 54.6,
        "quimica": "NCM",
        "bms_modelo": "Daly-Smart-13S90A Rev.2",
        "motor_modelo": "QS120-35H-V2 Rev.A",
        "corriente_descarga_max_a": 85,
        "corriente_regen_max_a": 32,
    },
    {
        "tipo_controladora": "Votol EM-150",
        "voltaje_nominal_v": 48,
        "capacidad_bateria_ah": 55,
        "potencia_motor_kw": 4.0,
        "voltaje_max_pack_v": 54.6,
        "quimica": "NCM",
        "bms_modelo": "ANT-BMS-13S100A Rev.3",
        "motor_modelo": "QS138-40H-V2 Rev.A",
        "corriente_descarga_max_a": 95,
        "corriente_regen_max_a": 35,
    },
    {
        "tipo_controladora": "Sabvoton SVMC72150",
        "voltaje_nominal_v": 48,
        "capacidad_bateria_ah": 60,
        "potencia_motor_kw": 4.2,
        "voltaje_max_pack_v": 58.4,
        "quimica": "LFP",
        "bms_modelo": "Daly-Smart-16S110A Rev.2",
        "motor_modelo": "QS205-45H-Hub Rev.B",
        "corriente_descarga_max_a": 100,
        "corriente_regen_max_a": 38,
    },
    # 60V (Fardriver ND72300, Votol EM-150, Sabvoton SVMC72150)
    {
        "tipo_controladora": "Fardriver ND72300",
        "voltaje_nominal_v": 60,
        "capacidad_bateria_ah": 55,
        "potencia_motor_kw": 4.5,
        "voltaje_max_pack_v": 67.2,
        "quimica": "NCM",
        "bms_modelo": "ANT-BMS-16S110A Rev.3",
        "motor_modelo": "QS138-50H-V2 Rev.A",
        "corriente_descarga_max_a": 95,
        "corriente_regen_max_a": 38,
    },
    {
        "tipo_controladora": "Votol EM-150",
        "voltaje_nominal_v": 60,
        "capacidad_bateria_ah": 65,
        "potencia_motor_kw": 5.5,
        "voltaje_max_pack_v": 71.4,
        "quimica": "NCM",
        "bms_modelo": "ANT-BMS-17S125A Rev.3",
        "motor_modelo": "QS138-55H-V2 Rev.B",
        "corriente_descarga_max_a": 115,
        "corriente_regen_max_a": 42,
    },
    {
        "tipo_controladora": "Sabvoton SVMC72150",
        "voltaje_nominal_v": 60,
        "capacidad_bateria_ah": 60,
        "potencia_motor_kw": 5.0,
        "voltaje_max_pack_v": 67.2,
        "quimica": "LFP",
        "bms_modelo": "JK-BMS-20S120A Rev.2",
        "motor_modelo": "QS205-50H-Hub Rev.A",
        "corriente_descarga_max_a": 110,
        "corriente_regen_max_a": 40,
    },
    # 72V (Fardriver ND72300, Votol EM-150, Sabvoton SVMC72150, Fardriver ND96530, Sevcon Gen4)
    {
        "tipo_controladora": "Fardriver ND72300",
        "voltaje_nominal_v": 72,
        "capacidad_bateria_ah": 65,
        "potencia_motor_kw": 6.5,
        "voltaje_max_pack_v": 84.0,
        "quimica": "NCM",
        "bms_modelo": "ANT-BMS-20S120A Rev.3",
        "motor_modelo": "QS138-60H-V3 Rev.A",
        "corriente_descarga_max_a": 105,
        "corriente_regen_max_a": 45,
    },
    {
        "tipo_controladora": "Votol EM-150",
        "voltaje_nominal_v": 72,
        "capacidad_bateria_ah": 75,
        "potencia_motor_kw": 7.5,
        "voltaje_max_pack_v": 84.0,
        "quimica": "NCM",
        "bms_modelo": "ANT-BMS-20S140A Rev.3",
        "motor_modelo": "QS138-70H-V3 Rev.A",
        "corriente_descarga_max_a": 130,
        "corriente_regen_max_a": 48,
    },
    {
        "tipo_controladora": "Sabvoton SVMC72150",
        "voltaje_nominal_v": 72,
        "capacidad_bateria_ah": 70,
        "potencia_motor_kw": 6.0,
        "voltaje_max_pack_v": 84.0,
        "quimica": "NCM",
        "bms_modelo": "JK-BMS-20S130A Rev.3",
        "motor_modelo": "QS205-50H-V3 Rev.B",
        "corriente_descarga_max_a": 120,
        "corriente_regen_max_a": 45,
    },
    # 84V (Fardriver ND96530, Sevcon Gen4, Sevcon Gen4 Size6)
    {
        "tipo_controladora": "Fardriver ND96530",
        "voltaje_nominal_v": 84,
        "capacidad_bateria_ah": 75,
        "potencia_motor_kw": 11.0,
        "voltaje_max_pack_v": 96.6,
        "quimica": "NCM",
        "bms_modelo": "ANT-BMS-23S180A Rev.3",
        "motor_modelo": "QS138-70H-V3 Rev.B",
        "corriente_descarga_max_a": 165,
        "corriente_regen_max_a": 55,
    },
    {
        "tipo_controladora": "Sevcon Gen4",
        "voltaje_nominal_v": 84,
        "capacidad_bateria_ah": 80,
        "potencia_motor_kw": 10.5,
        "voltaje_max_pack_v": 96.6,
        "quimica": "NCM",
        "bms_modelo": "Orion-BMS2-23S170A Rev.4",
        "motor_modelo": "QS138-70H-V3 Rev.C",
        "corriente_descarga_max_a": 155,
        "corriente_regen_max_a": 55,
    },
    {
        "tipo_controladora": "Sevcon Gen4 Size6",
        "voltaje_nominal_v": 84,
        "capacidad_bateria_ah": 85,
        "potencia_motor_kw": 12.5,
        "voltaje_max_pack_v": 98.0,
        "quimica": "NCM",
        "bms_modelo": "Orion-BMS2-24S180A Rev.4",
        "motor_modelo": "QS138-90H-V3 Rev.A",
        "corriente_descarga_max_a": 170,
        "corriente_regen_max_a": 60,
    },
    # 96V (Fardriver ND96530, Sevcon Gen4, Sevcon Gen4 Size6)
    {
        "tipo_controladora": "Fardriver ND96530",
        "voltaje_nominal_v": 96,
        "capacidad_bateria_ah": 80,
        "potencia_motor_kw": 14.0,
        "voltaje_max_pack_v": 112.0,
        "quimica": "NCM",
        "bms_modelo": "Orion-BMS2-27S210A Rev.4",
        "motor_modelo": "QS138-90H-V3 Rev.B",
        "corriente_descarga_max_a": 195,
        "corriente_regen_max_a": 65,
    },
    {
        "tipo_controladora": "Sevcon Gen4",
        "voltaje_nominal_v": 96,
        "capacidad_bateria_ah": 75,
        "potencia_motor_kw": 13.0,
        "voltaje_max_pack_v": 113.4,
        "quimica": "NCM",
        "bms_modelo": "Orion-BMS2-27S190A Rev.4",
        "motor_modelo": "QS138-90H-V3 Rev.B",
        "corriente_descarga_max_a": 170,
        "corriente_regen_max_a": 60,
    },
    {
        "tipo_controladora": "Sevcon Gen4 Size6",
        "voltaje_nominal_v": 96,
        "capacidad_bateria_ah": 85,
        "potencia_motor_kw": 15.0,
        "voltaje_max_pack_v": 113.4,
        "quimica": "NCM",
        "bms_modelo": "Orion-BMS2-27S220A Rev.4",
        "motor_modelo": "QS138-90H-V3 Rev.C",
        "corriente_descarga_max_a": 180,
        "corriente_regen_max_a": 65,
    },
]

NOMBRES_CHASIS_POR_USO: dict[str, list[str]] = {
    "Urbano / Eficiencia": ["VoltTune Commuter", "VoltTune Metro", "VoltTune Urban", "VoltTune CityPulse"],
    "Carga / Reparto": ["VoltTune CargoFleet", "VoltTune Utility", "VoltTune ExpressBox", "VoltTune Logistic"],
    "Mixto / Touring": ["VoltTune RoadTour", "VoltTune Horizon GT", "VoltTune SportTourer", "VoltTune Crossover"],
    "Deportivo / Aceleración": ["VoltTune Apex GP", "VoltTune TrackRS", "VoltTune SprintPro", "VoltTune SuperVolt"],
    "Enduro / Off-road": ["VoltTune TrailMaster", "VoltTune CrossPro", "VoltTune TerraX", "VoltTune RidgeEnduro"],
}

PLANTILLAS_SINTOMAS: list[dict[str, Any]] = [
    {
        "tipo": "sobrecalentamiento_fase",
        "sintoma": (
            "Sobrecalentamiento de fase en el bobinado del estator tras 15 minutos de exigencia continua "
            "y pérdida progresiva de par de arranque en pendientes pronunciadas."
        ),
        "accion": (
            "Se moderó la relación entre corriente de fase y corriente de línea para reducir pérdidas "
            "resistivas I²R en el cobre y estabilizar la temperatura del estator bajo carga sostenida."
        ),
    },
    {
        "tipo": "corte_bms_sag",
        "sintoma": (
            "Corte repentino del BMS por caída de tensión bajo carga (voltage sag) al abrir el acelerador "
            "a fondo con estado de carga inferior al 45%."
        ),
        "accion": (
            "Se acotó el techo de corriente de bus DC con margen sobre el umbral continuo del BMS y se "
            "suavizó la rampa de interpolación del acelerador para amortiguar el transitorio dI/dt."
        ),
    },
    {
        "tipo": "tirones_bajas_rpm",
        "sintoma": (
            "Tirones bruscos a bajas RPM en maniobras de baja velocidad y respuesta seca del puño Hall "
            "al iniciar la marcha sobre firme deslizante."
        ),
        "accion": (
            "Tras recalibrar el ángulo de desfase de sensores Hall en caballete, se incrementó el tiempo "
            "de rampa de acelerador y se equilibró la corriente de fase para lograr una salida lineal."
        ),
    },
    {
        "tipo": "falta_velocidad_punta",
        "sintoma": (
            "Falta de estirada y caída temprana de empuje a altas RPM por fuerza contraelectromotriz "
            "(Back-EMF) en tramos rápidos, quedando sin margen de recuperación."
        ),
        "accion": (
            "Se ajustó el porcentaje de debilitamiento de campo dentro del límite térmico del perfil de "
            "uso para inyectar corriente en eje directo sin comprometer los imanes NdFeB."
        ),
    },
    {
        "tipo": "regeneracion_agresiva",
        "sintoma": (
            "Frenada regenerativa demasiado intrusiva al cortar gas con amago de bloqueo en el tren "
            "trasero y avisos de sobretensión en el BMS con batería por encima del 92% SoC."
        ),
        "accion": (
            "Se redujo el porcentaje de retención regenerativa asegurando que la corriente de retorno "
            "quede holgadamente por debajo del límite de carga de las celdas y del BMS."
        ),
    },
]

MOTIVOS_CUARENTENA_TALLER: list[str] = [
    "En revisión de taller: pendiente de segunda prueba térmica en banco de rodillos tras sustitución de conector de sensores Hall.",
    "En cuarentena preventiva: se observó desbalanceo de 42 mV en la celda #14 al finalizar la prueba; pendiente de ecualización BMS.",
    "En revisión técnica: pendiente de validar curva de debilitamiento de campo con sonda NTC secundaria tras actualización de firmware.",
    "En cuarentena de control de calidad: vibración mecánica en transmisión secundaria durante rampa rápida; pendiente de ajuste de tensión de correa.",
    "En revisión de flota: pendiente de homologación interna del límite de regeneración con neumáticos de compuesto frío en asfalto húmedo.",
    "En cuarentena documental: pendiente de adjuntar certificado de calibración del shunt del BMS tras revisión periódica de banco.",
]


def _cargar_ocho_casos_base() -> list[dict[str, Any]]:
    """Lee y devuelve intactos los primeros 8 casos (TUN-001 a TUN-008) de data/casos_historicos.json."""
    if not RUTA_CASOS_JSON.exists():
        raise FileNotFoundError(f"No existe el archivo base en {RUTA_CASOS_JSON}")
    datos = json.loads(RUTA_CASOS_JSON.read_text(encoding="utf-8"))
    casos_base = datos[:8]
    ids_base = [c["id_caso"] for c in casos_base]
    esperados = [f"TUN-00{i}" for i in range(1, 9)]
    if ids_base != esperados:
        raise ValueError(f"Los 8 casos base no coinciden con TUN-001..TUN-008: {ids_base}")
    return casos_base


def generar_casos_sinteticos(semilla: int = SEMILLA_DETERMINISTA) -> list[dict[str, Any]]:
    """
    Construye la lista completa de 60 casos sintéticos (TUN-001 a TUN-060):
    - Conserva intactos TUN-001 a TUN-008.
    - Genera TUN-009 a TUN-060 con distribución equilibrada y validación física al 100 %.
    """
    rng = random.Random(semilla)
    casos_base_raw = _cargar_ocho_casos_base()
    todos_los_casos: list[dict[str, Any]] = []

    # Validar que los 8 casos base cumplen estrictamente el esquema y criterios
    for raw_base in casos_base_raw:
        caso_obj = CasoTuning.model_validate(raw_base)
        verificar_criterios_caso_validado(caso_obj)
        todos_los_casos.append(raw_base)

    # Contabilizar perfiles de uso ya presentes en TUN-001..TUN-008 para llegar a 12 por perfil (60 total)
    conteo_usos = {
        "Urbano / Eficiencia": 0,
        "Carga / Reparto": 0,
        "Mixto / Touring": 0,
        "Deportivo / Aceleración": 0,
        "Enduro / Off-road": 0,
    }
    for c in casos_base_raw:
        uso = c["especificaciones"]["uso_objetivo"]
        conteo_usos[uso] += 1

    cola_usos: list[str] = []
    for uso, actual in conteo_usos.items():
        faltantes = 12 - actual
        cola_usos.extend([uso] * max(0, faltantes))

    # Mezclar de forma determinista con la semilla fija
    rng.shuffle(cola_usos)

    # Identificadores que quedarán en estado de revisión/cuarentena (6 casos de los 52 nuevos)
    ids_en_cuarentena = {"TUN-015", "TUN-024", "TUN-033", "TUN-042", "TUN-051", "TUN-060"}
    idx_cuarentena = 0

    for idx_nuevo in range(9, 61):
        id_caso = f"TUN-{idx_nuevo:03d}"
        i_rel = idx_nuevo - 9
        uso_objetivo = cola_usos[i_rel]
        hw_cfg = CONFIGURACIONES_HARDWARE[i_rel % len(CONFIGURACIONES_HARDWARE)]
        sintoma_tpl = PLANTILLAS_SINTOMAS[i_rel % len(PLANTILLAS_SINTOMAS)]

        tipo_ctrl = str(hw_cfg["tipo_controladora"])
        cat_ctrl = CATALOGO_LIMITES_CONTROLADORAS[tipo_ctrl]
        v_nom = int(hw_cfg["voltaje_nominal_v"])
        cap_ah = int(hw_cfg["capacidad_bateria_ah"])
        pot_kw = float(hw_cfg["potencia_motor_kw"])

        lista_nombres = NOMBRES_CHASIS_POR_USO[uso_objetivo]
        nombre_base = lista_nombres[i_rel % len(lista_nombres)]
        modelo_moto = f"{nombre_base} {v_nom}V {pot_kw:g}kW"

        if uso_objetivo == "Carga / Reparto":
            peso_kg = rng.randint(115, 155)
        elif uso_objetivo == "Mixto / Touring":
            peso_kg = rng.randint(95, 135)
        else:
            peso_kg = rng.randint(70, 98)

        rev_letra = "A" if (idx_nuevo % 2 == 0) else "B"
        especificaciones = EspecificacionesMoto(
            modelo_moto=modelo_moto,
            voltaje_nominal_v=v_nom,
            capacidad_bateria_ah=cap_ah,
            potencia_motor_kw=pot_kw,
            tipo_controladora=tipo_ctrl,
            uso_objetivo=uso_objetivo,  # type: ignore[arg-type]
            peso_piloto_carga_kg=peso_kg,
            referencia_controladora_rev=str(cat_ctrl["referencia_oficial"]),
            referencia_bateria_rev=f"VoltPack-{v_nom}V{cap_ah}Ah-{hw_cfg['quimica']} Rev.{rev_letra}",
            referencia_bms_rev=str(hw_cfg["bms_modelo"]),
            referencia_motor_rev=str(hw_cfg["motor_modelo"]),
            voltaje_max_pack_v=float(hw_cfg["voltaje_max_pack_v"]),
            corriente_descarga_continua_max_a=int(hw_cfg["corriente_descarga_max_a"]),
            corriente_carga_regen_max_a=int(hw_cfg["corriente_regen_max_a"]),
            corriente_bus_controladora_max_a=int(cat_ctrl["corriente_bus_max_a"]),
            corriente_fase_controladora_max_a=int(cat_ctrl["corriente_fase_max_a"]),
            duracion_pico_max_s=int(cat_ctrl["duracion_pico_max_s"]),
            temperatura_max_motor_c=105.0,
            temperatura_max_controladora_c=float(cat_ctrl["temperatura_max_controladora_c"]),
        )

        ventana = calcular_ventana_fisica_segura(
            especificaciones,
            exigir_datos_hardware_completos=True,
        )
        bat_min, bat_max = ventana["corriente_bateria_max_a"]
        fw_min, fw_max = ventana["field_weakening_pct"]
        rampa_min, rampa_max = ventana["rampa_acelerador_ms"]
        regen_min, regen_max = ventana["frenada_regenerativa_pct"]

        # Elegir corriente de batería según perfil de uso dentro de [bat_min, bat_max]
        if uso_objetivo in ("Urbano / Eficiencia", "Carga / Reparto"):
            frac_bat = rng.uniform(0.35, 0.65)
            ratio_objetivo = rng.uniform(2.05, 2.35)
            rampa_objetivo = rng.randint(max(360, rampa_min), 540)
            fw_objetivo = rng.randint(max(3, fw_min), min(10, fw_max))
            regen_objetivo = rng.randint(max(24, regen_min), min(38, regen_max))
        elif uso_objetivo == "Mixto / Touring":
            frac_bat = rng.uniform(0.50, 0.78)
            ratio_objetivo = rng.uniform(2.30, 2.55)
            rampa_objetivo = rng.randint(max(220, rampa_min), 340)
            fw_objetivo = rng.randint(max(12, fw_min), min(24, fw_max))
            regen_objetivo = rng.randint(max(18, regen_min), min(32, regen_max))
        elif uso_objetivo == "Enduro / Off-road":
            frac_bat = rng.uniform(0.60, 0.88)
            ratio_objetivo = rng.uniform(2.45, 2.85)
            rampa_objetivo = rng.randint(max(130, rampa_min), 210)
            fw_objetivo = rng.randint(max(10, fw_min), min(19, fw_max))
            regen_objetivo = rng.randint(max(8, regen_min), min(15, regen_max))
        else:  # Deportivo / Aceleración
            frac_bat = rng.uniform(0.68, 0.94)
            ratio_objetivo = rng.uniform(2.50, 2.90)
            rampa_objetivo = rng.randint(max(120, rampa_min), 190)
            fw_objetivo = rng.randint(max(22, fw_min), min(40, fw_max))
            regen_objetivo = rng.randint(max(18, regen_min), min(30, regen_max))

        corriente_bateria = int(round(bat_min + frac_bat * (bat_max - bat_min)))
        corriente_bateria = max(bat_min, min(corriente_bateria, bat_max))

        ratio_max_ctrl = float(cat_ctrl.get("ratio_fase_bat_max_fabricante", 3.0))
        _, fase_hw_max = ventana["corriente_fase_hw_max_a"]
        fase_min_valida = max(corriente_bateria + 1, int(math.ceil(corriente_bateria * 1.6)))
        fase_max_valida = min(fase_hw_max, int(math.floor(corriente_bateria * ratio_max_ctrl)))
        corriente_fase = int(round(corriente_bateria * ratio_objetivo))
        corriente_fase = max(fase_min_valida, min(corriente_fase, fase_max_valida))

        lim_regen_a = min(
            int(especificaciones.corriente_carga_regen_max_a or 50),
            int(cat_ctrl["corriente_regen_max_a"]),
        )
        max_regen_por_amp = int(math.floor((lim_regen_a * 100.0) / corriente_bateria))
        regen_max_efectivo = min(regen_max, max_regen_por_amp)
        frenada_regen = max(regen_min, min(regen_objetivo, regen_max_efectivo))

        rampa_ms = max(rampa_min, min(rampa_objetivo, rampa_max))
        fw_pct = max(fw_min, min(fw_objetivo, fw_max))

        parametros = ParametrosControladora(
            corriente_bateria_max_a=corriente_bateria,
            corriente_fase_max_a=corriente_fase,
            field_weakening_pct=fw_pct,
            rampa_acelerador_ms=rampa_ms,
            frenada_regenerativa_pct=frenada_regen,
        )

        # Verificar que cumple al 100% la ventana física segura
        validar_restricciones_fisicas(
            especificaciones,
            parametros,
            exigir_datos_hardware_completos=True,
        )

        huella_sha256 = calcular_hash_configuracion(especificaciones, parametros)
        temp_motor = round(rng.uniform(58.0, 94.0), 1)
        temp_ctrl = round(rng.uniform(46.0, min(74.0, float(cat_ctrl["temperatura_max_controladora_c"]) - 5.0)), 1)
        autonomia_km = float(round(rng.uniform(58.0, 122.0), 1))
        duracion_min = rng.choice([20, 25, 30, 35, 40, 45])

        mediciones = MedicionesPruebaTaller(
            temperatura_motor_max_c=temp_motor,
            temperatura_controladora_max_c=temp_ctrl,
            autonomia_real_medida_km=autonomia_km,
            duracion_prueba_min=duracion_min,
            hash_configuracion_probada=huella_sha256,
        )

        ratio_real = corriente_fase / corriente_bateria
        corriente_regen_est = (corriente_bateria * frenada_regen) / 100.0
        notas = (
            f"[Registro sintético de taller] {sintoma_tpl['accion']} "
            f"Configuración sobre {tipo_ctrl} ({v_nom}V / {cap_ah}Ah): línea en {corriente_bateria}A, "
            f"fase en {corriente_fase}A (ratio {ratio_real:.2f}x), Field Weakening al {fw_pct}%, "
            f"rampa en {rampa_ms}ms y regeneración al {frenada_regen}% ({corriente_regen_est:.1f}A <= {lim_regen_a}A máx). "
            f"Telemetría de prueba ({duracion_min} min): motor a {temp_motor}°C, controladora a {temp_ctrl}°C "
            f"y autonomía medida de {autonomia_km} km."
        )

        es_cuarentena = id_caso in ids_en_cuarentena
        if es_cuarentena:
            motivo_q = MOTIVOS_CUARENTENA_TALLER[idx_cuarentena % len(MOTIVOS_CUARENTENA_TALLER)]
            idx_cuarentena += 1
            validado_flag = False
            cuarentena_flag = True
        else:
            motivo_q = None
            validado_flag = True
            cuarentena_flag = False

        mes = ((idx_nuevo - 1) % 11) + 1
        dia = ((idx_nuevo * 3) % 27) + 1
        fecha_str = f"2026-{mes:02d}-{dia:02d}"

        caso_nuevo = CasoTuning(
            id_caso=id_caso,
            fecha=fecha_str,
            tecnico="Técnico de Taller",
            especificaciones=especificaciones,
            parametros_optimos=parametros,
            sintoma_inicial=str(sintoma_tpl["sintoma"]),
            notas_tecnicas=notas,
            validado=validado_flag,
            en_cuarentena=cuarentena_flag,
            motivo_cuarentena=motivo_q,
            mediciones_taller=mediciones,
        )

        if caso_nuevo.validado:
            verificar_criterios_caso_validado(caso_nuevo)

        todos_los_casos.append(caso_nuevo.model_dump(mode="json"))

    return todos_los_casos


def main() -> None:
    """Genera los 60 casos sintéticos, valida su integridad física y actualiza data/casos_historicos.json."""
    casos = generar_casos_sinteticos(semilla=SEMILLA_DETERMINISTA)
    assert len(casos) == 60, f"Se esperaban 60 casos, generados: {len(casos)}"
    RUTA_CASOS_JSON.write_text(
        json.dumps(casos, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Dataset actualizado correctamente en {RUTA_CASOS_JSON} con {len(casos)} casos sintéticos.")


if __name__ == "__main__":
    main()
