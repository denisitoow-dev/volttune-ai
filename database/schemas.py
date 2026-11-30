"""
Esquemas de datos con Pydantic v2 y validación de reglas físicas simplificadas para VoltTune AI.
Sistema de asistencia técnica para taller de movilidad eléctrica con datos sintéticos de referencia.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


def obtener_ruta_raiz() -> Path:
    """Devuelve la ruta absoluta de la raíz del proyecto de forma multiplataforma."""
    return Path(__file__).resolve().parent.parent


class ErrorValidacionFisica(ValueError):
    """Excepción lanzada cuando los parámetros o especificaciones violan las reglas físicas del prototipo."""


class ErrorDatosHardwareIncompletos(ValueError):
    """Excepción lanzada cuando faltan referencias, revisiones o límites de hardware requeridos en el prototipo."""


# Catálogo de límites de referencia del prototipo académico por modelo de controladora.
# NOTA ACADÉMICA: Las relaciones de fase/batería, tasas C y fórmulas de regeneración empleadas en este
# módulo constituyen simplificaciones físicas académicas del prototipo y no certificaciones oficiales de los fabricantes.
CATALOGO_LIMITES_CONTROLADORAS: dict[str, dict[str, Any]] = {
    "Fardriver ND72300": {
        "referencia_oficial": "Fardriver ND72300 Rev.B",
        "voltaje_nominal_min_v": 48,
        "voltaje_nominal_max_v": 72,
        "voltaje_max_absoluto_v": 88.0,
        "corriente_bus_max_a": 110,
        "corriente_fase_max_a": 300,
        "corriente_regen_max_a": 55,
        "duracion_pico_max_s": 10,
        "temperatura_max_controladora_c": 85.0,
        "rampa_min_segura_ms": 120,
    },
    "Fardriver ND96530": {
        "referencia_oficial": "Fardriver ND96530 Rev.B",
        "voltaje_nominal_min_v": 72,
        "voltaje_nominal_max_v": 96,
        "voltaje_max_absoluto_v": 115.0,
        "corriente_bus_max_a": 220,
        "corriente_fase_max_a": 530,
        "corriente_regen_max_a": 80,
        "duracion_pico_max_s": 12,
        "temperatura_max_controladora_c": 85.0,
        "rampa_min_segura_ms": 120,
    },
    "Votol EM-150": {
        "referencia_oficial": "Votol EM-150/2 Rev.1.4",
        "voltaje_nominal_min_v": 48,
        "voltaje_nominal_max_v": 72,
        "voltaje_max_absoluto_v": 90.0,
        "corriente_bus_max_a": 150,
        "corriente_fase_max_a": 400,
        "corriente_regen_max_a": 60,
        "duracion_pico_max_s": 12,
        "temperatura_max_controladora_c": 85.0,
        "rampa_min_segura_ms": 100,
        "fw_max_bateria_pequena_pct": 30,
    },
    "Sabvoton SVMC72150": {
        "referencia_oficial": "Sabvoton SVMC72150 Rev.2.1",
        "voltaje_nominal_min_v": 48,
        "voltaje_nominal_max_v": 72,
        "voltaje_max_absoluto_v": 90.0,
        "corriente_bus_max_a": 150,
        "corriente_fase_max_a": 350,
        "corriente_regen_max_a": 60,
        "duracion_pico_max_s": 10,
        "temperatura_max_controladora_c": 80.0,
        "rampa_min_segura_ms": 100,
        "ratio_fase_bat_max_fabricante": 2.5,
    },
    "Sevcon Gen4": {
        "referencia_oficial": "Sevcon Gen4 Size6 Rev.C",
        "voltaje_nominal_min_v": 72,
        "voltaje_nominal_max_v": 96,
        "voltaje_max_absoluto_v": 116.0,
        "corriente_bus_max_a": 180,
        "corriente_fase_max_a": 500,
        "corriente_regen_max_a": 90,
        "duracion_pico_max_s": 15,
        "temperatura_max_controladora_c": 90.0,
        "rampa_min_segura_ms": 100,
    },
    "Sevcon Gen4 Size6": {
        "referencia_oficial": "Sevcon Gen4 Size6 Rev.C",
        "voltaje_nominal_min_v": 72,
        "voltaje_nominal_max_v": 96,
        "voltaje_max_absoluto_v": 116.0,
        "corriente_bus_max_a": 180,
        "corriente_fase_max_a": 500,
        "corriente_regen_max_a": 90,
        "duracion_pico_max_s": 15,
        "temperatura_max_controladora_c": 90.0,
        "rampa_min_segura_ms": 100,
    },
}


def _validar_escalar_finito_positivo(
    valor: Any,
    nombre_campo: str,
    permitir_float: bool = True,
) -> int | float:
    """Rechaza booleanos, None, NaN, infinitos, ceros y valores negativos (> 0)."""
    if isinstance(valor, bool) or valor is None:
        raise ValueError(f"El campo '{nombre_campo}' debe ser un número real positivo (no booleano ni nulo).")
    if not isinstance(valor, (int, float)):
        raise ValueError(f"El campo '{nombre_campo}' debe ser numérico, recibido: {type(valor).__name__}.")
    if math.isnan(float(valor)) or math.isinf(float(valor)):
        raise ValueError(f"El campo '{nombre_campo}' no puede ser NaN ni infinito.")
    if float(valor) <= 0:
        raise ValueError(f"El campo '{nombre_campo}' debe ser estrictamente mayor que cero (> 0).")
    if not permitir_float:
        if isinstance(valor, float) and not valor.is_integer():
            raise ValueError(f"El campo '{nombre_campo}' debe ser un número entero exacto.")
        return int(valor)
    return float(valor)


def _validar_escalar_finito_no_negativo(
    valor: Any,
    nombre_campo: str,
    permitir_float: bool = True,
) -> int | float:
    """Rechaza booleanos, None, NaN, infinitos y valores negativos, permitiendo el 0 (>= 0)."""
    if isinstance(valor, bool) or valor is None:
        raise ValueError(f"El campo '{nombre_campo}' debe ser un número real no negativo (no booleano ni nulo).")
    if not isinstance(valor, (int, float)):
        raise ValueError(f"El campo '{nombre_campo}' debe ser numérico, recibido: {type(valor).__name__}.")
    if math.isnan(float(valor)) or math.isinf(float(valor)):
        raise ValueError(f"El campo '{nombre_campo}' no puede ser NaN ni infinito.")
    if float(valor) < 0:
        raise ValueError(f"El campo '{nombre_campo}' no puede ser negativo (>= 0).")
    if not permitir_float:
        if isinstance(valor, float) and not valor.is_integer():
            raise ValueError(f"El campo '{nombre_campo}' debe ser un número entero exacto.")
        return int(valor)
    return float(valor)


class EspecificacionesMoto(BaseModel):
    """Especificaciones técnicas del vehículo eléctrico y límites de referencia en el prototipo académico."""

    modelo_moto: str = Field(
        ...,
        min_length=2,
        description="Modelo de la motocicleta (ej. 'VoltTune Urban 5kW', 'VoltTune Enduro Pro 12kW')",
    )
    voltaje_nominal_v: int = Field(
        ...,
        ge=36,
        le=120,
        description="Voltaje nominal del sistema de batería en voltios (36V a 120V)",
    )
    capacidad_bateria_ah: int = Field(
        ...,
        ge=10,
        le=500,
        description="Capacidad nominal de la batería en amperios-hora (Ah)",
    )
    potencia_motor_kw: float = Field(
        ...,
        gt=0.0,
        le=100.0,
        description="Potencia nominal continua del motor eléctrico en kilovatios (kW)",
    )
    tipo_controladora: str = Field(
        ...,
        min_length=2,
        description="Marca y modelo de la controladora",
    )
    uso_objetivo: Literal[
        "Urbano / Eficiencia",
        "Deportivo / Aceleración",
        "Enduro / Off-road",
        "Carga / Reparto",
        "Mixto / Touring",
    ] = Field(
        ...,
        description="Perfil principal de utilización del vehículo",
    )
    peso_piloto_carga_kg: int = Field(
        ...,
        ge=30,
        le=500,
        description="Peso combinado del piloto y la carga habitual en kilogramos (kg)",
    )

    # Identificación de referencias y revisiones de hardware
    referencia_controladora_rev: Optional[str] = Field(
        default=None,
        description="Referencia y revisión de la controladora (ej. 'Fardriver ND72300 Rev.B')",
    )
    referencia_bateria_rev: Optional[str] = Field(
        default=None,
        description="Referencia y revisión del pack de baterías (ej. 'VoltPack-72V60Ah-NCM Rev.A')",
    )
    referencia_bms_rev: Optional[str] = Field(
        default=None,
        description="Referencia y revisión del BMS (ej. 'ANT-BMS-20S120A Rev.3')",
    )
    referencia_motor_rev: Optional[str] = Field(
        default=None,
        description="Referencia y revisión del motor eléctrico (ej. 'QS138-70H-V3 Rev.B')",
    )

    # Límites declarados de hardware para las reglas físicas simplificadas del prototipo
    voltaje_max_pack_v: Optional[float] = Field(
        default=None,
        description="Tensión máxima del pack a plena carga (100% SoC) en voltios (V)",
    )
    corriente_descarga_continua_max_a: Optional[int] = Field(
        default=None,
        description="Corriente máxima de descarga continua admitida por batería/BMS en amperios (A)",
    )
    corriente_carga_regen_max_a: Optional[int] = Field(
        default=None,
        ge=0,
        le=300,
        description="Corriente máxima de carga regenerativa admitida por celdas/BMS en amperios (0 A = regen desactivada)",
    )
    corriente_bus_controladora_max_a: Optional[int] = Field(
        default=None,
        description="Corriente máxima de bus DC declarada para la controladora en amperios (A)",
    )
    corriente_fase_controladora_max_a: Optional[int] = Field(
        default=None,
        description="Corriente máxima de fase declarada para la controladora/motor en amperios (A)",
    )
    duracion_pico_max_s: Optional[int] = Field(
        default=None,
        description="Duración máxima admisible de corriente pico en segundos (s)",
    )
    temperatura_max_motor_c: Optional[float] = Field(
        default=None,
        description="Temperatura máxima admisible declarada del motor en grados Celsius (°C)",
    )
    temperatura_max_controladora_c: Optional[float] = Field(
        default=None,
        description="Temperatura máxima admisible declarada de la controladora (°C)",
    )

    @field_validator(
        "voltaje_nominal_v",
        "capacidad_bateria_ah",
        "peso_piloto_carga_kg",
        mode="before",
    )
    @classmethod
    def _validar_enteros_principales(cls, v: Any, info: Any) -> int:
        return int(_validar_escalar_finito_positivo(v, info.field_name, permitir_float=False))

    @field_validator("potencia_motor_kw", mode="before")
    @classmethod
    def _validar_potencia(cls, v: Any, info: Any) -> float:
        return float(_validar_escalar_finito_positivo(v, info.field_name, permitir_float=True))

    @field_validator(
        "corriente_descarga_continua_max_a",
        "corriente_bus_controladora_max_a",
        "corriente_fase_controladora_max_a",
        "duracion_pico_max_s",
        mode="before",
    )
    @classmethod
    def _validar_enteros_opcionales_positivos(cls, v: Any, info: Any) -> int | None:
        if v is None:
            return None
        return int(_validar_escalar_finito_positivo(v, info.field_name, permitir_float=False))

    @field_validator("corriente_carga_regen_max_a", mode="before")
    @classmethod
    def _validar_regen_opcional_no_negativa(cls, v: Any, info: Any) -> int | None:
        if v is None:
            return None
        return int(_validar_escalar_finito_no_negativo(v, info.field_name, permitir_float=False))

    @field_validator(
        "voltaje_max_pack_v",
        "temperatura_max_motor_c",
        "temperatura_max_controladora_c",
        mode="before",
    )
    @classmethod
    def _validar_floats_opcionales(cls, v: Any, info: Any) -> float | None:
        if v is None:
            return None
        return float(_validar_escalar_finito_positivo(v, info.field_name, permitir_float=True))

    @model_validator(mode="after")
    def _validar_coherencia_interna_especificaciones(self) -> "EspecificacionesMoto":
        if not self.modelo_moto.strip():
            raise ValueError("El campo 'modelo_moto' no puede estar vacío.")
        if not self.tipo_controladora.strip():
            raise ValueError("El campo 'tipo_controladora' no puede estar vacío.")

        if self.voltaje_max_pack_v is not None:
            if self.voltaje_max_pack_v <= self.voltaje_nominal_v:
                raise ValueError(
                    f"La tensión máxima del pack ({self.voltaje_max_pack_v}V) debe ser superior "
                    f"al voltaje nominal ({self.voltaje_nominal_v}V)."
                )
            if self.voltaje_max_pack_v > self.voltaje_nominal_v * 1.25:
                raise ValueError(
                    f"La tensión máxima del pack ({self.voltaje_max_pack_v}V) es incoherente "
                    f"con el voltaje nominal ({self.voltaje_nominal_v}V)."
                )

        if self.temperatura_max_motor_c is not None and self.temperatura_max_motor_c > 110.0:
            raise ValueError(
                f"La temperatura máxima del motor ({self.temperatura_max_motor_c}°C) supera el "
                "umbral crítico de desmagnetización de imanes NdFeB (110°C)."
            )

        if self.temperatura_max_controladora_c is not None and self.temperatura_max_controladora_c > 95.0:
            raise ValueError(
                f"La temperatura máxima de controladora ({self.temperatura_max_controladora_c}°C) "
                "supera el límite térmico seguro de etapa MOSFET (95°C)."
            )

        if self.duracion_pico_max_s is not None and self.duracion_pico_max_s > 60:
            raise ValueError(
                f"La duración máxima de pico ({self.duracion_pico_max_s}s) excede el régimen transitorio (<=60s)."
            )

        if (
            self.corriente_bus_controladora_max_a is not None
            and self.corriente_fase_controladora_max_a is not None
            and self.corriente_fase_controladora_max_a <= self.corriente_bus_controladora_max_a
        ):
            raise ValueError(
                "El límite de corriente de fase de la controladora debe ser mayor que su límite de corriente de bus."
            )

        return self

    def verificar_completitud_hardware_taller(self) -> list[str]:
        """Devuelve la lista de datos esenciales de hardware faltantes."""
        faltantes: list[str] = []
        campos_texto = [
            ("referencia_controladora_rev", "Referencia y revisión de controladora"),
            ("referencia_bateria_rev", "Referencia y revisión de batería"),
            ("referencia_bms_rev", "Referencia y revisión de BMS"),
            ("referencia_motor_rev", "Referencia y revisión de motor"),
        ]
        for atributo, etiqueta in campos_texto:
            valor = getattr(self, atributo)
            if not valor or not str(valor).strip():
                faltantes.append(etiqueta)

        campos_limites = [
            ("voltaje_max_pack_v", "Tensión máxima del pack (V)"),
            ("corriente_descarga_continua_max_a", "Límite de descarga continua de batería/BMS (A)"),
            ("corriente_carga_regen_max_a", "Límite de corriente de carga regenerativa (A)"),
            ("corriente_bus_controladora_max_a", "Límite de corriente de bus de controladora (A)"),
            ("corriente_fase_controladora_max_a", "Límite de corriente de fase de controladora/motor (A)"),
            ("duracion_pico_max_s", "Duración máxima de pico (s)"),
            ("temperatura_max_motor_c", "Temperatura máxima declarada del motor (°C)"),
            ("temperatura_max_controladora_c", "Temperatura máxima declarada de la controladora (°C)"),
        ]
        for atributo, etiqueta in campos_limites:
            if getattr(self, atributo) is None:
                faltantes.append(etiqueta)

        return faltantes

    def datos_hardware_completos(self) -> tuple[bool, list[str]]:
        """Devuelve (True, []) si todos los datos esenciales de hardware están presentes, o (False, faltantes)."""
        faltantes = self.verificar_completitud_hardware_taller()
        return (len(faltantes) == 0, faltantes)


class ParametrosControladora(BaseModel):
    """Parámetros de configuración electrónica de la controladora del motor."""

    corriente_bateria_max_a: int = Field(
        ...,
        gt=0,
        le=500,
        description="Amperios máximos extraídos de la batería - Battery Current (A)",
    )
    corriente_fase_max_a: int = Field(
        ...,
        gt=0,
        le=1200,
        description="Amperios máximos en las fases del motor para par de arranque - Phase Current (A)",
    )
    field_weakening_pct: int = Field(
        ...,
        ge=0,
        le=60,
        description="Porcentaje de debilitamiento de campo para velocidad punta (0% = desactivado, hasta 60%)",
    )
    rampa_acelerador_ms: int = Field(
        ...,
        ge=50,
        le=1000,
        description="Tiempo de respuesta del acelerador en milisegundos (50 ms a 1000 ms)",
    )
    frenada_regenerativa_pct: int = Field(
        ...,
        ge=0,
        le=100,
        description="Porcentaje de retención y regeneración al cortar gas/frenar (0% = desactivada, hasta 100%)",
    )

    @field_validator(
        "corriente_bateria_max_a",
        "corriente_fase_max_a",
        "rampa_acelerador_ms",
        mode="before",
    )
    @classmethod
    def _validar_enteros_positivos(cls, v: Any, info: Any) -> int:
        return int(_validar_escalar_finito_positivo(v, info.field_name, permitir_float=False))

    @field_validator(
        "field_weakening_pct",
        "frenada_regenerativa_pct",
        mode="before",
    )
    @classmethod
    def _validar_enteros_no_negativos(cls, v: Any, info: Any) -> int:
        return int(_validar_escalar_finito_no_negativo(v, info.field_name, permitir_float=False))

    @model_validator(mode="after")
    def _validar_relacion_fase_bateria_intrinsica(self) -> "ParametrosControladora":
        if self.corriente_fase_max_a <= self.corriente_bateria_max_a:
            raise ValueError(
                f"Relación inválida: corriente_fase_max_a ({self.corriente_fase_max_a}A) debe ser "
                f"estrictamente mayor que corriente_bateria_max_a ({self.corriente_bateria_max_a}A)."
            )
        ratio = self.corriente_fase_max_a / self.corriente_bateria_max_a
        if not (1.5 <= ratio <= 3.5):
            raise ValueError(
                f"Ratio fase/batería ({ratio:.2f}x) fuera de los límites físicos simplificados [1.5x, 3.5x]."
            )
        return self


class MedicionesPruebaTaller(BaseModel):
    """Mediciones sintéticas o de prueba vinculadas mediante huella SHA-256 a una configuración."""

    temperatura_motor_max_c: float = Field(
        ...,
        gt=0.0,
        le=110.0,
        description="Temperatura máxima del estator del motor en la prueba (°C)",
    )
    temperatura_controladora_max_c: float = Field(
        ...,
        gt=0.0,
        le=90.0,
        description="Temperatura máxima de la controladora en la prueba (°C)",
    )
    autonomia_real_medida_km: float = Field(
        ...,
        gt=0.0,
        le=500.0,
        description="Autonomía estimada/registrada en la prueba (km)",
    )
    duracion_prueba_min: int = Field(
        ...,
        ge=5,
        le=300,
        description="Duración de la prueba en minutos (mínimo 5 min)",
    )
    hash_configuracion_probada: str = Field(
        ...,
        min_length=16,
        description="Huella SHA-256 de las especificaciones y parámetros exactos asociados",
    )

    @field_validator(
        "temperatura_motor_max_c",
        "temperatura_controladora_max_c",
        "autonomia_real_medida_km",
        mode="before",
    )
    @classmethod
    def _validar_mediciones_float(cls, v: Any, info: Any) -> float:
        return float(_validar_escalar_finito_positivo(v, info.field_name, permitir_float=True))

    @field_validator("duracion_prueba_min", mode="before")
    @classmethod
    def _validar_duracion_int(cls, v: Any, info: Any) -> int:
        return int(_validar_escalar_finito_positivo(v, info.field_name, permitir_float=False))


class CasoTuning(BaseModel):
    """
    Esquema principal de un caso sintético de calibración en el prototipo académico.

    Definición de `validado=True` (y `en_cuarentena=False`):
    Un caso tiene `validado=True` si y solo si:
      (a) sus `especificaciones` y `parametros_optimos` superan `validar_restricciones_fisicas`,
      (b) incluye `mediciones_taller` cuyas temperaturas (`temperatura_motor_max_c` y
          `temperatura_controladora_max_c`) están estrictamente dentro de los límites declarados en
          `especificaciones` (`temperatura_max_motor_c` y `temperatura_max_controladora_c`), y
      (c) su `mediciones_taller.hash_configuracion_probada` coincide exactamente con
          `calcular_hash_configuracion(caso.especificaciones, caso.parametros_optimos)`.
    """

    id_caso: str = Field(
        ...,
        pattern=r"^TUN-\d{3,}$",
        description="Identificador único del caso (ej. 'TUN-001')",
    )
    fecha: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Fecha del registro en formato YYYY-MM-DD",
    )
    tecnico: str = Field(
        default="Técnico de Taller",
        min_length=2,
        description="Identificador o rol del técnico asociado al registro",
    )
    especificaciones: EspecificacionesMoto = Field(
        ...,
        description="Especificaciones técnicas de la motocicleta y perfil del usuario",
    )
    parametros_optimos: ParametrosControladora = Field(
        ...,
        description="Parámetros de controladora registrados en el caso",
    )
    sintoma_inicial: str = Field(
        ...,
        min_length=5,
        description="Problema reportado o comportamiento buscado",
    )
    notas_tecnicas: str = Field(
        ...,
        min_length=10,
        description="Explicación técnica del ajuste y resultado sintético de referencia",
    )
    validado: bool = Field(
        default=True,
        description="True si supera reglas físicas, límites térmicos declarados y huella SHA-256 exacta",
    )
    en_cuarentena: bool = Field(
        default=False,
        description="True si el registro está en cuarentena por exceder límites de referencia",
    )
    motivo_cuarentena: Optional[str] = Field(
        default=None,
        description="Explicación técnica del motivo de cuarentena",
    )
    mediciones_taller: Optional[MedicionesPruebaTaller] = Field(
        default=None,
        description="Mediciones sintéticas de referencia con huella SHA-256",
    )


class RecomendacionIA(BaseModel):
    """Estructura de salida generada por el motor RAG para una consulta de tuning."""

    parametros_recomendados: ParametrosControladora = Field(
        ...,
        description="Parámetros de controladora verificados por los guardrails físicos",
    )
    casos_referencia_ids: list[str] = Field(
        ...,
        description="Lista de identificadores de casos recuperados utilizados como evidencia",
    )
    secciones_wiki_citadas: list[str] = Field(
        ...,
        description="Títulos exactos de las secciones del manual técnico recuperadas y aplicadas",
    )
    justificacion_tecnica: str = Field(
        ...,
        description="Explicación técnica sincronizada exactamente con parametros_recomendados",
    )
    pasos_guiados_tecnico: list[str] = Field(
        ...,
        description="Lista ordenada de pasos prácticos sincronizados con parametros_recomendados",
    )
    recomendacion_aplicable: bool = Field(
        default=True,
        description="True solo si existen todos los datos de hardware requeridos, evidencia suficiente y no hay abstención",
    )
    abstencion: bool = Field(
        default=False,
        description="True si el sistema o el modelo se abstienen por falta de evidencia o violación de reglas",
    )
    motivo_bloqueo_o_abstencion: Optional[str] = Field(
        default=None,
        description="Explicación detallada cuando la recomendación está bloqueada o en abstención",
    )


def calcular_hash_configuracion(
    especificaciones: EspecificacionesMoto,
    parametros: ParametrosControladora,
) -> str:
    """Calcula la huella SHA-256 determinista vinculada a las especificaciones y parámetros exactos."""
    payload = {
        "especificaciones": especificaciones.model_dump(mode="json"),
        "parametros": parametros.model_dump(mode="json"),
    }
    serializado = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serializado.encode("utf-8")).hexdigest()


def calcular_ventana_fisica_segura(
    especificaciones: EspecificacionesMoto,
    exigir_datos_hardware_completos: bool = False,
) -> dict[str, tuple[int, int]]:
    """
    Calcula los intervalos válidos [min, max] para los 5 parámetros aplicando las reglas físicas
    simplificadas del prototipo académico:
    - Tasa C de batería (0.6C a 4.0C), potencia nominal del motor (0.75x a 3.4x) y voltaje.
    - Límites de referencia del catálogo de controladoras (CATALOGO_LIMITES_CONTROLADORAS).
    - Límites declarados en EspecificacionesMoto (batería, BMS, controladora, regeneración, temperatura).
    Si las restricciones no tienen intersección válida, lanza ErrorValidacionFisica con explicación detallada.
    """
    if exigir_datos_hardware_completos:
        faltantes = especificaciones.verificar_completitud_hardware_taller()
        if faltantes:
            raise ErrorDatosHardwareIncompletos(
                "Faltan datos esenciales de hardware para validar el ajuste: "
                + ", ".join(faltantes)
            )

    catalogo_ctrl = CATALOGO_LIMITES_CONTROLADORAS.get(especificaciones.tipo_controladora)

    if catalogo_ctrl is not None:
        v_min_ctrl = int(catalogo_ctrl["voltaje_nominal_min_v"])
        v_max_ctrl = int(catalogo_ctrl["voltaje_nominal_max_v"])
        if not (v_min_ctrl <= especificaciones.voltaje_nominal_v <= v_max_ctrl):
            raise ErrorValidacionFisica(
                f"Incompatibilidad de tensión: la controladora '{especificaciones.tipo_controladora}' "
                f"opera entre {v_min_ctrl}V y {v_max_ctrl}V nominales, pero la moto especifica "
                f"{especificaciones.voltaje_nominal_v}V."
            )
        if (
            especificaciones.voltaje_max_pack_v is not None
            and especificaciones.voltaje_max_pack_v > float(catalogo_ctrl["voltaje_max_absoluto_v"])
        ):
            raise ErrorValidacionFisica(
                f"Sobretensión de pack: voltaje_max_pack_v ({especificaciones.voltaje_max_pack_v}V) "
                f"excede el límite de referencia de '{especificaciones.tipo_controladora}' "
                f"({catalogo_ctrl['voltaje_max_absoluto_v']}V)."
            )
        if (
            especificaciones.corriente_bus_controladora_max_a is not None
            and especificaciones.corriente_bus_controladora_max_a > int(catalogo_ctrl["corriente_bus_max_a"])
        ):
            raise ErrorValidacionFisica(
                f"El límite declarado de corriente de bus ({especificaciones.corriente_bus_controladora_max_a}A) "
                f"supera los {catalogo_ctrl['corriente_bus_max_a']}A de '{especificaciones.tipo_controladora}'."
            )
        if (
            especificaciones.corriente_fase_controladora_max_a is not None
            and especificaciones.corriente_fase_controladora_max_a > int(catalogo_ctrl["corriente_fase_max_a"])
        ):
            raise ErrorValidacionFisica(
                f"El límite declarado de corriente de fase ({especificaciones.corriente_fase_controladora_max_a}A) "
                f"supera los {catalogo_ctrl['corriente_fase_max_a']}A de '{especificaciones.tipo_controladora}'."
            )
        if (
            especificaciones.duracion_pico_max_s is not None
            and especificaciones.duracion_pico_max_s > int(catalogo_ctrl["duracion_pico_max_s"])
        ):
            raise ErrorValidacionFisica(
                f"La duración máxima de pico ({especificaciones.duracion_pico_max_s}s) excede "
                f"los {catalogo_ctrl['duracion_pico_max_s']}s admitidos por '{especificaciones.tipo_controladora}'."
            )
        if (
            especificaciones.temperatura_max_controladora_c is not None
            and especificaciones.temperatura_max_controladora_c > float(catalogo_ctrl["temperatura_max_controladora_c"])
        ):
            raise ErrorValidacionFisica(
                f"La temperatura máxima de controladora ({especificaciones.temperatura_max_controladora_c}°C) "
                f"excede los {catalogo_ctrl['temperatura_max_controladora_c']}°C de '{especificaciones.tipo_controladora}'."
            )

    # 1. Restricciones simplificadas para corriente_bateria_max_a
    min_c_amp = max(20, int(math.ceil(especificaciones.capacidad_bateria_ah * 0.6)))
    max_c_amp = int(math.floor(especificaciones.capacidad_bateria_ah * 4.0))

    min_pot_amp = int(
        math.ceil((0.75 * especificaciones.potencia_motor_kw * 1000.0) / especificaciones.voltaje_nominal_v)
    )
    max_pot_amp = int(
        math.floor((3.4 * especificaciones.potencia_motor_kw * 1000.0) / especificaciones.voltaje_nominal_v)
    )

    cotas_superiores_bat: list[tuple[int, str]] = [
        (max_c_amp, f"Tasa de descarga máxima 4.0C ({max_c_amp}A para {especificaciones.capacidad_bateria_ah}Ah)"),
        (max_pot_amp, f"Potencia eléctrica máxima 3.4x motor ({max_pot_amp}A para {especificaciones.potencia_motor_kw}kW)"),
    ]
    if especificaciones.corriente_descarga_continua_max_a is not None:
        cotas_superiores_bat.append(
            (
                especificaciones.corriente_descarga_continua_max_a,
                f"Descarga continua máx. batería/BMS ({especificaciones.corriente_descarga_continua_max_a}A)",
            )
        )
    if especificaciones.corriente_bus_controladora_max_a is not None:
        cotas_superiores_bat.append(
            (
                especificaciones.corriente_bus_controladora_max_a,
                f"Límite bus DC declarado ({especificaciones.corriente_bus_controladora_max_a}A)",
            )
        )
    if catalogo_ctrl is not None:
        cotas_superiores_bat.append(
            (
                int(catalogo_ctrl["corriente_bus_max_a"]),
                f"Límite bus DC de referencia {especificaciones.tipo_controladora} ({catalogo_ctrl['corriente_bus_max_a']}A)",
            )
        )

    cotas_superiores_fase_hw: list[tuple[int, str]] = [(1200, "Límite absoluto esquema (1200A)")]
    if especificaciones.corriente_fase_controladora_max_a is not None:
        cotas_superiores_fase_hw.append(
            (
                especificaciones.corriente_fase_controladora_max_a,
                f"Límite fase declarado ({especificaciones.corriente_fase_controladora_max_a}A)",
            )
        )
    if catalogo_ctrl is not None:
        cotas_superiores_fase_hw.append(
            (
                int(catalogo_ctrl["corriente_fase_max_a"]),
                f"Límite fase de referencia {especificaciones.tipo_controladora} ({catalogo_ctrl['corriente_fase_max_a']}A)",
            )
        )
    max_fase_hw, motivo_max_fase_hw = min(cotas_superiores_fase_hw, key=lambda x: x[0])

    max_bat_por_fase = int(math.floor(max_fase_hw / 1.6))
    cotas_superiores_bat.append(
        (
            max_bat_por_fase,
            f"Techo de batería impuesto por ratio mínimo de fase 1.6x sobre {motivo_max_fase_hw} ({max_bat_por_fase}A)",
        )
    )

    lim_inf_bat = max(min_c_amp, min_pot_amp)
    motivo_inf_bat = (
        f"Demanda mínima del motor ({min_pot_amp}A para {especificaciones.potencia_motor_kw}kW a {especificaciones.voltaje_nominal_v}V)"
        if min_pot_amp >= min_c_amp
        else f"Tasa C mínima 0.6C ({min_c_amp}A para {especificaciones.capacidad_bateria_ah}Ah)"
    )
    lim_sup_bat, motivo_sup_bat = min(cotas_superiores_bat, key=lambda x: x[0])

    if lim_inf_bat > lim_sup_bat:
        raise ErrorValidacionFisica(
            f"Las restricciones físicas no tienen intersección para corriente_bateria_max_a: "
            f"el mínimo requerido es {lim_inf_bat}A ({motivo_inf_bat}), pero el máximo permitido "
            f"es {lim_sup_bat}A ({motivo_sup_bat}). Redimensiona la controladora, batería o motor."
        )

    # 2. Restricciones para Field Weakening (%) — 0% permitido (desactivado)
    fw_min = 0
    fw_max = 45
    if especificaciones.uso_objetivo in ("Urbano / Eficiencia", "Carga / Reparto"):
        fw_max = 10
    elif especificaciones.uso_objetivo == "Enduro / Off-road":
        fw_max = 20
    elif especificaciones.uso_objetivo == "Mixto / Touring":
        fw_max = 25

    if (
        catalogo_ctrl is not None
        and "fw_max_bateria_pequena_pct" in catalogo_ctrl
        and especificaciones.capacidad_bateria_ah < 60
    ):
        fw_max = min(fw_max, int(catalogo_ctrl["fw_max_bateria_pequena_pct"]))

    # 3. Restricciones para Rampa de Acelerador (ms)
    rampa_min = int(catalogo_ctrl["rampa_min_segura_ms"]) if catalogo_ctrl else 100
    rampa_max = 1000

    # 4. Restricciones para Frenada Regenerativa (%) — 0% permitido (desactivada)
    regen_min = 0
    regen_max = 40
    if especificaciones.uso_objetivo == "Enduro / Off-road":
        regen_max = 15
    elif especificaciones.uso_objetivo in ("Mixto / Touring", "Deportivo / Aceleración"):
        regen_max = 35

    if especificaciones.corriente_carga_regen_max_a is not None and especificaciones.corriente_carga_regen_max_a == 0:
        regen_max = 0

    return {
        "corriente_bateria_max_a": (lim_inf_bat, lim_sup_bat),
        "corriente_fase_hw_max_a": (int(math.ceil(lim_inf_bat * 1.6)), max_fase_hw),
        "field_weakening_pct": (fw_min, fw_max),
        "rampa_acelerador_ms": (rampa_min, rampa_max),
        "frenada_regenerativa_pct": (regen_min, regen_max),
    }


def validar_restricciones_fisicas(
    especificaciones: EspecificacionesMoto,
    parametros: ParametrosControladora,
    exigir_datos_hardware_completos: bool = False,
) -> None:
    """
    Validación física obligatoria compartida por generación, importación y guardado.
    Verifica que los parámetros estén dentro de la intersección de las reglas físicas simplificadas del prototipo.
    """
    ventana = calcular_ventana_fisica_segura(
        especificaciones,
        exigir_datos_hardware_completos=exigir_datos_hardware_completos,
    )
    catalogo_ctrl = CATALOGO_LIMITES_CONTROLADORAS.get(especificaciones.tipo_controladora)

    bat_min, bat_max = ventana["corriente_bateria_max_a"]
    if not (bat_min <= parametros.corriente_bateria_max_a <= bat_max):
        raise ErrorValidacionFisica(
            f"corriente_bateria_max_a ({parametros.corriente_bateria_max_a}A) fuera del rango seguro "
            f"[{bat_min}A, {bat_max}A] para '{especificaciones.tipo_controladora}' y "
            f"batería de {especificaciones.voltaje_nominal_v}V/{especificaciones.capacidad_bateria_ah}Ah."
        )

    ratio_max_ctrl = (
        float(catalogo_ctrl.get("ratio_fase_bat_max_fabricante", 3.0))
        if catalogo_ctrl is not None
        else 3.0
    )
    _, fase_hw_max = ventana["corriente_fase_hw_max_a"]
    fase_min = max(
        parametros.corriente_bateria_max_a + 1,
        int(math.ceil(parametros.corriente_bateria_max_a * 1.6)),
    )
    fase_max = min(
        fase_hw_max,
        int(math.floor(parametros.corriente_bateria_max_a * ratio_max_ctrl)),
    )
    if fase_min > fase_max:
        raise ErrorValidacionFisica(
            f"Sin intersección para corriente_fase_max_a con batería en {parametros.corriente_bateria_max_a}A: "
            f"mínimo requerido {fase_min}A (1.6x), máximo permitido por hardware/ratio {fase_max}A."
        )
    if not (fase_min <= parametros.corriente_fase_max_a <= fase_max):
        raise ErrorValidacionFisica(
            f"corriente_fase_max_a ({parametros.corriente_fase_max_a}A) fuera del rango seguro "
            f"[{fase_min}A, {fase_max}A] (límite hardware: {fase_hw_max}A, ratio máx: {ratio_max_ctrl:.1f}x)."
        )

    fw_min, fw_max = ventana["field_weakening_pct"]
    if not (fw_min <= parametros.field_weakening_pct <= fw_max):
        raise ErrorValidacionFisica(
            f"field_weakening_pct ({parametros.field_weakening_pct}%) fuera del rango seguro "
            f"[{fw_min}%, {fw_max}%] para uso '{especificaciones.uso_objetivo}'."
        )

    rampa_min, rampa_max = ventana["rampa_acelerador_ms"]
    if not (rampa_min <= parametros.rampa_acelerador_ms <= rampa_max):
        raise ErrorValidacionFisica(
            f"rampa_acelerador_ms ({parametros.rampa_acelerador_ms}ms) fuera del rango seguro "
            f"[{rampa_min}ms, {rampa_max}ms] para '{especificaciones.tipo_controladora}'."
        )

    regen_min, regen_max = ventana["frenada_regenerativa_pct"]
    if not (regen_min <= parametros.frenada_regenerativa_pct <= regen_max):
        raise ErrorValidacionFisica(
            f"frenada_regenerativa_pct ({parametros.frenada_regenerativa_pct}%) fuera del rango seguro "
            f"[{regen_min}%, {regen_max}%] para uso '{especificaciones.uso_objetivo}'."
        )

    # Estimación simplificada de corriente de carga regenerativa en amperios
    lim_regen_a: int | None = especificaciones.corriente_carga_regen_max_a
    if catalogo_ctrl is not None:
        ctrl_regen_a = int(catalogo_ctrl["corriente_regen_max_a"])
        lim_regen_a = min(lim_regen_a, ctrl_regen_a) if lim_regen_a is not None else ctrl_regen_a

    if lim_regen_a is not None:
        corriente_regen_estimada_a = (
            parametros.corriente_bateria_max_a * parametros.frenada_regenerativa_pct
        ) / 100.0
        if corriente_regen_estimada_a > float(lim_regen_a):
            raise ErrorValidacionFisica(
                f"La corriente regenerativa estimada ({corriente_regen_estimada_a:.1f}A al "
                f"{parametros.frenada_regenerativa_pct}% de {parametros.corriente_bateria_max_a}A) "
                f"excede el límite declarado de carga regenerativa ({lim_regen_a}A)."
            )


def verificar_criterios_caso_validado(caso: CasoTuning) -> None:
    """
    Verifica matemáticamente la definición de `validado=True` en el prototipo académico:
      (a) `especificaciones` y `parametros_optimos` superan `validar_restricciones_fisicas`,
      (b) incluye `mediciones_taller` cuyas temperaturas (`temperatura_motor_max_c` y
          `temperatura_controladora_max_c`) están estrictamente dentro de los límites declarados en
          `especificaciones` (`temperatura_max_motor_c` y `temperatura_max_controladora_c`), y
      (c) su `mediciones_taller.hash_configuracion_probada` coincide exactamente con
          `calcular_hash_configuracion(caso.especificaciones, caso.parametros_optimos)`.
    """
    validar_restricciones_fisicas(
        caso.especificaciones,
        caso.parametros_optimos,
        exigir_datos_hardware_completos=True,
    )
    if caso.mediciones_taller is None:
        raise ErrorValidacionFisica(
            f"El caso validado {caso.id_caso} debe incluir mediciones_taller con huella SHA-256."
        )
    med = caso.mediciones_taller
    esp = caso.especificaciones
    if esp.temperatura_max_motor_c is not None and med.temperatura_motor_max_c > esp.temperatura_max_motor_c:
        raise ErrorValidacionFisica(
            f"En {caso.id_caso}, temperatura_motor_max_c ({med.temperatura_motor_max_c}°C) supera "
            f"temperatura_max_motor_c declarada ({esp.temperatura_max_motor_c}°C)."
        )
    if (
        esp.temperatura_max_controladora_c is not None
        and med.temperatura_controladora_max_c > esp.temperatura_max_controladora_c
    ):
        raise ErrorValidacionFisica(
            f"En {caso.id_caso}, temperatura_controladora_max_c ({med.temperatura_controladora_max_c}°C) supera "
            f"temperatura_max_controladora_c declarada ({esp.temperatura_max_controladora_c}°C)."
        )
    huella_esperada = calcular_hash_configuracion(caso.especificaciones, caso.parametros_optimos)
    if med.hash_configuracion_probada != huella_esperada:
        raise ErrorValidacionFisica(
            f"En {caso.id_caso}, la huella SHA-256 ({med.hash_configuracion_probada}) no coincide "
            f"con la configuración actual ({huella_esperada})."
        )
