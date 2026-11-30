"""Suite de pruebas aisladas (tmp_path + Chroma temporal + Ollama simulado) y regresiones de validación para VoltTune AI."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import py_compile
import shutil
from typing import Any

from pydantic import ValidationError
import pytest

import database.vector_store as vs_mod
from database import (
    COLECCION_CASOS,
    COLECCION_WIKI,
    CasoTuning,
    ErrorDatosHardwareIncompletos,
    ErrorValidacionFisica,
    EspecificacionesMoto,
    MedicionesPruebaTaller,
    ParametrosControladora,
    RecomendacionIA,
    buscar_casos_similares,
    buscar_secciones_wiki,
    calcular_hash_configuracion,
    calcular_ventana_fisica_segura,
    cargar_casos_json,
    guardar_nuevo_caso_aprendido,
    inicializar_base_vectorial,
    obtener_cliente_chroma,
    obtener_estado_base_vectorial,
    obtener_estado_persistencia_caso,
    obtener_ruta_raiz,
    recuperar_indexaciones_pendientes,
    validar_host_loopback_ollama,
    validar_restricciones_fisicas,
    verificar_criterios_caso_validado,
)
import engine.rag_engine as rag_mod
from engine import (
    aplicar_guardrails_fisicos,
    consultar_asistente_chat,
    generar_recomendacion_rag,
    sincronizar_texto_con_parametros_finales,
    validar_y_filtrar_citas_recuperadas,
    verificar_coherencia_texto_y_parametros,
    verificar_estado_ollama,
)


def _vector_determinista(texto: str, dim: int = 32) -> list[float]:
    """Genera un vector unitario determinista de dimensión fija a partir del hash SHA-256 del texto."""
    semilla = hashlib.sha256(texto.encode("utf-8")).digest()
    valores = [((semilla[i % len(semilla)] / 255.0) * 2.0 - 1.0) for i in range(dim)]
    norma = math.sqrt(sum(v * v for v in valores)) or 1.0
    return [v / norma for v in valores]


class FakeOllamaClient:
    """Cliente Ollama simulado en memoria para aislamiento total de pruebas sin red."""

    def __init__(self, host: str = "http://127.0.0.1:11434", timeout: float = 15.0) -> None:
        self.host = host
        self.timeout = timeout
        self.respuesta_chat_personalizada: dict[str, Any] | None = None
        self.forzar_error_chat: Exception | None = None
        self.forzar_error_embed: Exception | None = None

    def list(self) -> dict[str, Any]:
        return {
            "models": [
                {"model": "llama3.1:latest"},
                {"model": "nomic-embed-text:latest"},
            ]
        }

    def embed(self, model: str, input: str | list[str]) -> dict[str, Any]:
        if self.forzar_error_embed is not None:
            raise self.forzar_error_embed
        textos = [input] if isinstance(input, str) else list(input)
        return {"embeddings": [_vector_determinista(t) for t in textos]}

    def embeddings(self, model: str, prompt: str) -> dict[str, Any]:
        if self.forzar_error_embed is not None:
            raise self.forzar_error_embed
        return {"embedding": _vector_determinista(prompt)}

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        format: Any = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.forzar_error_chat is not None:
            raise self.forzar_error_chat
        if self.respuesta_chat_personalizada is not None:
            return {"message": {"content": json.dumps(self.respuesta_chat_personalizada, ensure_ascii=False)}}

        import re as _re

        texto_prompt = " ".join(m.get("content", "") for m in messages)
        ultimo_mensaje = (messages[-1].get("content", "") if messages else "").lower()

        # Simular decisión estructurada del LLM ante consultas fuera de dominio o físicamente imposibles en los tests
        es_consulta_fuera_dominio_mock = any(
            token in ultimo_mensaje for token in ("quiero que tenga alas", "paella valenciana")
        )
        if es_consulta_fuera_dominio_mock:
            motivo_abs = (
                "No te puedo ayudar a ponerle alas ni con temas ajenos porque en el taller "
                "solo me encargo de la parte eléctrica de la moto."
            )
            if format is None:
                return {"message": {"content": motivo_abs}}
            respuesta_abstencion = {
                "parametros_recomendados": {
                    "corriente_bateria_max_a": 70,
                    "corriente_fase_max_a": 155,
                    "field_weakening_pct": 8,
                    "rampa_acelerador_ms": 400,
                    "frenada_regenerativa_pct": 15,
                },
                "casos_referencia_ids": [],
                "secciones_wiki_citadas": [],
                "justificacion_tecnica": motivo_abs,
                "pasos_guiados_tecnico": [],
                "recomendacion_aplicable": False,
                "abstencion": True,
                "motivo_bloqueo_o_abstencion": motivo_abs,
            }
            return {"message": {"content": json.dumps(respuesta_abstencion, ensure_ascii=False)}}

        if format is None:
            return {
                "message": {
                    "content": (
                        "Para ajustar la corriente de fase y la rampa en esta controladora evitando saturación "
                        "térmica en el estator, conviene mantener un equilibrio progresivo y vigilar la temperatura."
                    )
                }
            }

        # Respuesta simulada estructurada por defecto respetando la ventana física inyectada en el prompt
        ids_en_prompt = _re.findall(r"TUN-\d{3}", texto_prompt)
        caso_default = ids_en_prompt[0] if ids_en_prompt else "TUN-001"
        secciones_en_prompt = _re.findall(r"SECCIÓN \d+:[^\n\"|\]]+", texto_prompt)
        wiki_default = (
            secciones_en_prompt[0].strip()
            if secciones_en_prompt
            else "SECCIÓN 1: Reglas de Seguridad Térmica y Relación Fase/Batería"
        )
        m_bat = _re.search(r"Corriente bater[ií]a:\s*\[(\d+)\s*A,\s*(\d+)\s*A\]", texto_prompt)
        bat_min_prompt = int(m_bat.group(1)) if m_bat else 70
        bat_max_prompt = int(m_bat.group(2)) if m_bat else 100
        bat_val = max(bat_min_prompt, min(70, bat_max_prompt))
        fase_val = max(155, int(bat_val * 2.2))

        respuesta_default = {
            "parametros_recomendados": {
                "corriente_bateria_max_a": bat_val,
                "corriente_fase_max_a": fase_val,
                "field_weakening_pct": 8,
                "rampa_acelerador_ms": 400,
                "frenada_regenerativa_pct": 15,
            },
            "casos_referencia_ids": [caso_default],
            "secciones_wiki_citadas": [wiki_default],
            "justificacion_tecnica": (
                f"Ajuste calculado dentro de la ventana segura con corriente máxima de batería en {bat_val}A, "
                f"corriente de fase del motor en {fase_val}A, debilitamiento de campo en 8%, "
                f"rampa del acelerador en 400ms y frenada regenerativa en 15% según {caso_default}."
            ),
            "pasos_guiados_tecnico": [
                "1. Sube la motocicleta al caballete y comprueba los sensores del motor.",
                f"2. Ajusta la corriente máxima de batería en {bat_val}A y la corriente de fase del motor en {fase_val}A.",
                "3. Configura el debilitamiento de campo en 8% para cuidar la temperatura.",
                "4. Fija la rampa del acelerador en 400ms y la frenada regenerativa en 15%.",
                "5. Realiza una vuelta de prueba verificando que el motor no se caliente.",
            ],
            "recomendacion_aplicable": True,
            "abstencion": False,
        }
        return {"message": {"content": json.dumps(respuesta_default, ensure_ascii=False)}}


@pytest.fixture(autouse=True)
def entorno_aislado_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeOllamaClient:
    """
    Aísla todos los tests redirigiendo datos y ChromaDB a tmp_path y simulando Ollama en memoria.
    Garantiza que ningún test modifique data/casos_historicos.json ni database/chroma_db reales.
    """
    raiz_real = obtener_ruta_raiz()
    dir_data_tmp = tmp_path / "data"
    dir_db_tmp = tmp_path / "database" / "chroma_db"
    dir_data_tmp.mkdir(parents=True, exist_ok=True)
    dir_db_tmp.mkdir(parents=True, exist_ok=True)

    ruta_casos_tmp = dir_data_tmp / "casos_historicos.json"
    ruta_wiki_tmp = dir_data_tmp / "wiki_tecnica.md"
    ruta_pendientes_tmp = dir_data_tmp / ".pending_chroma_sync.json"

    shutil.copy2(raiz_real / "data" / "casos_historicos.json", ruta_casos_tmp)
    shutil.copy2(raiz_real / "data" / "wiki_tecnica.md", ruta_wiki_tmp)

    monkeypatch.setattr(vs_mod, "RUTA_CHROMA", dir_db_tmp)
    monkeypatch.setattr(vs_mod, "RUTA_CASOS_JSON", ruta_casos_tmp)
    monkeypatch.setattr(vs_mod, "RUTA_WIKI_MD", ruta_wiki_tmp)
    monkeypatch.setattr(vs_mod, "RUTA_PENDIENTES_SYNC", ruta_pendientes_tmp)

    fake_client = FakeOllamaClient()

    def _mock_obtener_cliente_ollama(host: str | None = None, timeout_s: float = 15.0) -> FakeOllamaClient:
        host_val = validar_host_loopback_ollama(host)
        fake_client.host = host_val
        fake_client.timeout = timeout_s
        return fake_client

    monkeypatch.setattr(vs_mod, "obtener_cliente_ollama", _mock_obtener_cliente_ollama)
    monkeypatch.setattr(rag_mod, "obtener_cliente_ollama", _mock_obtener_cliente_ollama)
    return fake_client


def _crear_moto_completa_urbana() -> EspecificacionesMoto:
    """Devuelve una instancia de EspecificacionesMoto con todas las referencias y límites documentados."""
    return EspecificacionesMoto(
        modelo_moto="VoltTune Urban 5kW",
        voltaje_nominal_v=72,
        capacidad_bateria_ah=60,
        potencia_motor_kw=5.0,
        tipo_controladora="Votol EM-150",
        uso_objetivo="Urbano / Eficiencia",
        peso_piloto_carga_kg=80,
        referencia_controladora_rev="Votol EM-150/2 Rev.1.4",
        referencia_bateria_rev="VoltPack-72V60Ah-NCM Rev.A",
        referencia_bms_rev="ANT-BMS-20S120A Rev.3",
        referencia_motor_rev="QS138-50H-V2 Rev.B",
        voltaje_max_pack_v=84.0,
        corriente_descarga_continua_max_a=100,
        corriente_carga_regen_max_a=40,
        corriente_bus_controladora_max_a=150,
        corriente_fase_controladora_max_a=400,
        duracion_pico_max_s=12,
        temperatura_max_motor_c=105.0,
        temperatura_max_controladora_c=85.0,
    )


def test_integridad_casos_historicos_y_cuarentena_nd72300() -> None:
    """
    Verifica que los 60 casos de data/casos_historicos.json (TUN-001 a TUN-060, conservando
    TUN-001 a TUN-008 intactos, con 54 casos activos y 6 en cuarentena) cumplen el esquema,
    tienen mediciones_taller con hash SHA-256 exacto y ventana física segura, y comprueba la
    cuarentena/rechazo de ND72300 mediante un caso sintético en tmp_path.
    """
    todos_casos = cargar_casos_json(solo_validados=False)
    assert len(todos_casos) == 60

    ids_esperados = [f"TUN-{i:03d}" for i in range(1, 61)]
    ids = [c.id_caso for c in todos_casos]
    assert ids == ids_esperados

    # Los 8 casos base (TUN-001 a TUN-008) deben seguir activos y validados
    for c_base in todos_casos[:8]:
        assert c_base.validado is True
        assert c_base.en_cuarentena is False

    casos_activos = cargar_casos_json(solo_validados=True)
    assert len(casos_activos) == 54

    for c in todos_casos:
        assert c.especificaciones.datos_hardware_completos() == (True, [])
        validar_restricciones_fisicas(c.especificaciones, c.parametros_optimos, exigir_datos_hardware_completos=True)
        assert c.mediciones_taller is not None
        hash_esperado = calcular_hash_configuracion(c.especificaciones, c.parametros_optimos)
        assert c.mediciones_taller.hash_configuracion_probada == hash_esperado

    for c in casos_activos:
        assert c.validado is True
        assert c.en_cuarentena is False
        assert c.motivo_cuarentena is None

    # Testear lógica de cuarentena e importación con un caso sintético TUN-099 sobre ND72300 en el tmp_path aislado
    datos_tmp = json.loads(vs_mod.RUTA_CASOS_JSON.read_text(encoding="utf-8"))
    caso_sintetico_cuarentena = json.loads(json.dumps(datos_tmp[2]))  # Copia base de TUN-003
    caso_sintetico_cuarentena["id_caso"] = "TUN-099"
    caso_sintetico_cuarentena["especificaciones"]["tipo_controladora"] = "Fardriver ND72300"
    caso_sintetico_cuarentena["especificaciones"]["referencia_controladora_rev"] = "Fardriver ND72300 Rev.B"
    caso_sintetico_cuarentena["especificaciones"]["corriente_bus_controladora_max_a"] = 110
    caso_sintetico_cuarentena["especificaciones"]["corriente_fase_controladora_max_a"] = 300
    caso_sintetico_cuarentena["especificaciones"]["duracion_pico_max_s"] = 10
    caso_sintetico_cuarentena["validado"] = False
    caso_sintetico_cuarentena["en_cuarentena"] = True
    caso_sintetico_cuarentena["motivo_cuarentena"] = "Excede 110 A DC y 300 A Fase de Fardriver ND72300."
    datos_tmp.append(caso_sintetico_cuarentena)
    vs_mod.RUTA_CASOS_JSON.write_text(json.dumps(datos_tmp), encoding="utf-8")

    # Con en_cuarentena=True y validado=False, cargar_casos_json(solo_validados=True) debe excluir TUN-099
    activos_filtrados = cargar_casos_json(solo_validados=True)
    assert len(activos_filtrados) == 54
    assert "TUN-099" not in [c.id_caso for c in activos_filtrados]

    # Si se intenta activar TUN-099 (135A/380A en ND72300) como validado=True, debe ser rechazado
    datos_tmp[-1]["validado"] = True
    datos_tmp[-1]["en_cuarentena"] = False
    vs_mod.RUTA_CASOS_JSON.write_text(json.dumps(datos_tmp), encoding="utf-8")
    with pytest.raises(ErrorValidacionFisica):
        cargar_casos_json(solo_validados=True)


def test_relacion_matematica_fase_bateria() -> None:
    """Verifica que todo caso activo cumple corriente_fase_max_a > corriente_bateria_max_a y ratio en [1.6, 3.0]."""
    casos = cargar_casos_json(solo_validados=True)
    for caso in casos:
        bateria_a = caso.parametros_optimos.corriente_bateria_max_a
        fase_a = caso.parametros_optimos.corriente_fase_max_a
        assert fase_a > bateria_a
        ratio = fase_a / bateria_a
        assert 1.6 <= ratio <= 3.0
        if caso.especificaciones.tipo_controladora == "Sabvoton SVMC72150":
            assert ratio <= 2.5


def test_coherencia_electrica_potencia_y_bateria() -> None:
    """Verifica coherencia de voltaje (36-120V), tasa C (0.6-4.0C), potencia y límites de bus/fase/regeneración."""
    casos = cargar_casos_json(solo_validados=True)
    for caso in casos:
        esp = caso.especificaciones
        param = caso.parametros_optimos

        assert 36 <= esp.voltaje_nominal_v <= 120
        tasa_c = param.corriente_bateria_max_a / esp.capacidad_bateria_ah
        assert 0.6 <= tasa_c <= 4.0

        potencia_electrica_kw = (esp.voltaje_nominal_v * param.corriente_bateria_max_a) / 1000.0
        assert 0.75 * esp.potencia_motor_kw <= potencia_electrica_kw <= 3.4 * esp.potencia_motor_kw

        assert esp.corriente_bus_controladora_max_a is not None
        assert param.corriente_bateria_max_a <= esp.corriente_bus_controladora_max_a
        assert esp.corriente_fase_controladora_max_a is not None
        assert param.corriente_fase_max_a <= esp.corriente_fase_controladora_max_a


def test_limites_seguridad_por_uso_objetivo() -> None:
    """Verifica límites estrictos de Field Weakening y regeneración según el uso objetivo alineados con el manual técnico."""
    casos = cargar_casos_json(solo_validados=True)
    for caso in casos:
        uso = caso.especificaciones.uso_objetivo
        param = caso.parametros_optimos

        if uso in ("Urbano / Eficiencia", "Carga / Reparto"):
            assert param.field_weakening_pct <= 10
        elif uso == "Enduro / Off-road":
            assert param.field_weakening_pct <= 20
            assert param.frenada_regenerativa_pct <= 15
        elif uso == "Mixto / Touring":
            assert param.field_weakening_pct <= 25


def test_rechazo_ceros_negativos_nan_inf_y_fuera_de_rango() -> None:
    """Valida que los esquemas Pydantic rechacen ceros en corrientes principales, valores negativos, NaN, infinitos y booleanos."""
    for valor_invalido in [0, -10, float("nan"), float("inf"), float("-inf"), True, False]:
        with pytest.raises(ValidationError):
            ParametrosControladora(
                corriente_bateria_max_a=valor_invalido,  # type: ignore[arg-type]
                corriente_fase_max_a=160,
                field_weakening_pct=10,
                rampa_acelerador_ms=300,
                frenada_regenerativa_pct=25,
            )
        with pytest.raises(ValidationError):
            EspecificacionesMoto(
                modelo_moto="VoltTune Test",
                voltaje_nominal_v=72,
                capacidad_bateria_ah=60,
                potencia_motor_kw=valor_invalido,  # type: ignore[arg-type]
                tipo_controladora="Votol EM-150",
                uso_objetivo="Urbano / Eficiencia",
                peso_piloto_carga_kg=80,
            )

    # Negativos y booleanos en field_weakening_pct o frenada_regenerativa_pct deben ser rechazados (0% sí es válido)
    for valor_inv_pct in [-1, True, False]:
        with pytest.raises(ValidationError):
            ParametrosControladora(
                corriente_bateria_max_a=70,
                corriente_fase_max_a=150,
                field_weakening_pct=valor_inv_pct,  # type: ignore[arg-type]
                rampa_acelerador_ms=300,
                frenada_regenerativa_pct=25,
            )


def test_rechazo_restricciones_sin_interseccion() -> None:
    """Valida que el motor físico rechace configuraciones cuyas restricciones eléctricas y de hardware no tienen intersección válida."""
    # Motor de 20 kW a 72V exige mínimo ceil(0.75 * 20000 / 72) = 209A, pero Fardriver ND72300 solo admite 110A de bus
    moto_incompatible = EspecificacionesMoto(
        modelo_moto="VoltTune Incompatible 20kW",
        voltaje_nominal_v=72,
        capacidad_bateria_ah=80,
        potencia_motor_kw=20.0,
        tipo_controladora="Fardriver ND72300",
        uso_objetivo="Deportivo / Aceleración",
        peso_piloto_carga_kg=85,
    )
    with pytest.raises(ErrorValidacionFisica, match="no tienen intersección"):
        calcular_ventana_fisica_segura(moto_incompatible)

    param_dummy = ParametrosControladora(
        corriente_bateria_max_a=100,
        corriente_fase_max_a=220,
        field_weakening_pct=20,
        rampa_acelerador_ms=150,
        frenada_regenerativa_pct=20,
    )
    with pytest.raises(ErrorValidacionFisica, match="no tienen intersección"):
        aplicar_guardrails_fisicos(moto_incompatible, param_dummy)


def test_bloqueo_por_datos_hardware_incompletos() -> None:
    """Valida que la falta de referencias o límites documentados de hardware bloquee la aplicabilidad de la recomendación."""
    inicializar_base_vectorial(forzar_reindexado=True)
    moto_incompleta = EspecificacionesMoto(
        modelo_moto="VoltTune Sin Datos HW",
        voltaje_nominal_v=72,
        capacidad_bateria_ah=60,
        potencia_motor_kw=5.0,
        tipo_controladora="Votol EM-150",
        uso_objetivo="Urbano / Eficiencia",
        peso_piloto_carga_kg=80,
    )
    assert len(moto_incompleta.verificar_completitud_hardware_taller()) > 0

    with pytest.raises(ErrorDatosHardwareIncompletos):
        calcular_ventana_fisica_segura(moto_incompleta, exigir_datos_hardware_completos=True)

    resultado = generar_recomendacion_rag(moto_incompleta, "Ajuste urbano suave")
    rec: RecomendacionIA = resultado["recomendacion"]
    assert rec.recomendacion_aplicable is False
    assert resultado["modo_operacion"] == "bloqueado_datos_incompletos"
    assert "BLOQUEO" in (rec.motivo_bloqueo_o_abstencion or "")


def test_estructura_wiki_tecnica_sin_contradicciones() -> None:
    """Verifica la presencia de las 5 secciones del manual técnico y la coherencia de los límites declarados por controladora."""
    contenido = vs_mod.RUTA_WIKI_MD.read_text(encoding="utf-8")
    for num in range(1, 6):
        assert f"## SECCIÓN {num}:" in contenido

    assert "110 A" in contenido and "300 A" in contenido
    assert "TUN-003" in contenido and "TUN-004" in contenido and "cuarentena" in contenido.lower()


def test_inicializacion_sincronizacion_y_retirada_en_chroma() -> None:
    """Verifica la inicialización de ChromaDB con los casos activos y la eliminación automática de registros obsoletos al reindexar."""
    conteo = inicializar_base_vectorial(forzar_reindexado=True)
    assert conteo["casos_indexados"] == 54
    assert conteo["secciones_wiki_indexadas"] == 5

    # Inyectar artificialmente un documento fantasma ('TUN-999') en ChromaDB y verificar que reindexar lo elimina
    cliente = obtener_cliente_chroma()
    col_casos = cliente.get_collection(name=COLECCION_CASOS)
    col_casos.upsert(
        ids=["TUN-999"],
        embeddings=[_vector_determinista("fantasma")],
        documents=["Caso fantasma obsoleto"],
        metadatas=[{"id_caso": "TUN-999"}],
    )
    assert "TUN-999" in (col_casos.get(include=[]).get("ids") or [])

    nuevo_conteo = inicializar_base_vectorial(forzar_reindexado=True)
    assert nuevo_conteo["casos_indexados"] == 54
    ids_tras_sync = col_casos.get(include=[]).get("ids") or []
    assert "TUN-999" not in ids_tras_sync
    for idx in range(1, 9):
        assert f"TUN-00{idx}" in ids_tras_sync


def test_busqueda_semantica_casos_y_wiki() -> None:
    """Verifica que buscar_casos_similares y buscar_secciones_wiki devuelvan casos activos con telemetría válida."""
    inicializar_base_vectorial(forzar_reindexado=True)
    moto = _crear_moto_completa_urbana()
    casos = buscar_casos_similares(moto, "Tirones en ciudad y falta de autonomía", top_k=5)
    assert len(casos) == 5
    for item in casos:
        c: CasoTuning = item["caso"]
        assert c.validado is True
        assert c.en_cuarentena is False
        assert c.mediciones_taller is not None

    secciones = buscar_secciones_wiki("relación corriente de fase y batería", top_k=2)
    assert len(secciones) == 2


def test_guardrails_fisicos_motor_rag() -> None:
    """Verifica que aplicar_guardrails_fisicos recorte parámetros dentro de los límites físicos y del fabricante."""
    moto_urbana = _crear_moto_completa_urbana()
    param_extremos = ParametrosControladora(
        corriente_bateria_max_a=140,
        corriente_fase_max_a=420,
        field_weakening_pct=40,
        rampa_acelerador_ms=80,
        frenada_regenerativa_pct=60,
    )
    seguros = aplicar_guardrails_fisicos(moto_urbana, param_extremos, exigir_datos_hardware_completos=True)
    assert seguros.corriente_bateria_max_a <= 100  # Límite descarga BMS de moto_urbana
    assert seguros.field_weakening_pct <= 10       # Límite Urbano / Eficiencia
    assert seguros.rampa_acelerador_ms >= 100      # Límite Votol EM-150
    assert (seguros.corriente_bateria_max_a * seguros.frenada_regenerativa_pct) / 100.0 <= 40.0  # Regen máx 40A


def test_sincronizacion_texto_parametros_y_rechazo_citas_falsas(
    entorno_aislado_tmp: FakeOllamaClient,
) -> None:
    """Verifica la sincronización del texto con los parámetros recortados por guardrails, el filtrado de citas inexistentes y la abstención sin evidencia."""
    inicializar_base_vectorial(forzar_reindexado=True)
    moto = _crear_moto_completa_urbana()

    casos_previos = buscar_casos_similares(moto, "Ajuste urbano suave", top_k=3)
    wiki_previa = buscar_secciones_wiki("Ajuste urbano suave", top_k=3)
    id_real_recuperado = casos_previos[0]["caso"].id_caso
    wiki_real_recuperada = wiki_previa[0]["titulo_seccion"]

    # Simular que el LLM propone 95A / 260A / 25% FW (que será recortado por guardrails a <=10% FW)
    # y mezcla una cita real recuperada con citas no recuperadas/inventadas (TUN-888, TUN-999, SECCIÓN 99)
    entorno_aislado_tmp.respuesta_chat_personalizada = {
        "parametros_recomendados": {
            "corriente_bateria_max_a": 95,
            "corriente_fase_max_a": 260,
            "field_weakening_pct": 25,
            "rampa_acelerador_ms": 380,
            "frenada_regenerativa_pct": 30,
        },
        "casos_referencia_ids": [id_real_recuperado, "TUN-888", "TUN-999"],
        "secciones_wiki_citadas": [
            wiki_real_recuperada,
            "SECCIÓN 99: Inventada",
        ],
        "justificacion_tecnica": "Propongo corriente_bateria_max_a=95A y field_weakening_pct=25% según TUN-999.",
        "pasos_guiados_tecnico": ["1. Poner field_weakening_pct=25%"],
    }

    res = generar_recomendacion_rag(moto, "Ajuste urbano suave", exigir_datos_hardware_completos=True)
    rec: RecomendacionIA = res["recomendacion"]

    # El guardrail recortó field_weakening_pct a 10%, y el texto/pasos deben usar exactamente 10% y NO citar TUN-888 ni TUN-999
    assert rec.parametros_recomendados.field_weakening_pct == 10
    assert rec.casos_referencia_ids == [id_real_recuperado]
    assert "TUN-888" not in rec.casos_referencia_ids
    assert "TUN-999" not in rec.casos_referencia_ids
    assert "SECCIÓN 99: Inventada" not in rec.secciones_wiki_citadas
    verificar_coherencia_texto_y_parametros(rec, res["casos_recuperados"], res["wiki_recuperada"])

    # Si alguien adultera el texto para introducir una contradicción con los parámetros finales, debe fallar
    rec_contradictoria = rec.model_copy(
        update={"justificacion_tecnica": "Configuración final: corriente_bateria_max_a=999A."}
    )
    with pytest.raises(ErrorValidacionFisica):
        verificar_coherencia_texto_y_parametros(rec_contradictoria)

    # Si no hay evidencia en ChromaDB (ej. fallo de recuperación), el sistema debe abstenerse sin inventar citas
    entorno_aislado_tmp.forzar_error_embed = RuntimeError("Fallo simulado de embeddings")
    res_abs = generar_recomendacion_rag(moto, "Consulta sin embeddings")
    rec_abs: RecomendacionIA = res_abs["recomendacion"]
    assert rec_abs.abstencion is True
    assert rec_abs.recomendacion_aplicable is False
    assert rec_abs.casos_referencia_ids == []
    assert rec_abs.secciones_wiki_citadas == []
    assert res_abs["modo_operacion"] == "abstencion_sin_evidencia"
    entorno_aislado_tmp.forzar_error_embed = None


def test_guardado_transaccional_idempotente_concurrencia_y_recuperacion_parcial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifica el rechazo de notas precargadas, la validación de huella SHA-256, la idempotencia, la seguridad concurrente y la recuperación ante fallos de ChromaDB."""
    inicializar_base_vectorial(forzar_reindexado=True)
    moto = _crear_moto_completa_urbana()
    param = ParametrosControladora(
        corriente_bateria_max_a=72,
        corriente_fase_max_a=160,
        field_weakening_pct=8,
        rampa_acelerador_ms=410,
        frenada_regenerativa_pct=30,
    )
    hash_valido = calcular_hash_configuracion(moto, param)
    mediciones = MedicionesPruebaTaller(
        temperatura_motor_max_c=68.5,
        temperatura_controladora_max_c=54.0,
        autonomia_real_medida_km=86.0,
        duracion_prueba_min=25,
        hash_configuracion_probada=hash_valido,
    )

    # 1. Rechazar texto precargado '78°C'
    with pytest.raises(ErrorValidacionFisica, match="precargadas"):
        guardar_nuevo_caso_aprendido(
            especificaciones=moto,
            parametros_optimos=param,
            sintoma_inicial="Ajuste urbano de prueba.",
            notas_tecnicas="Temperatura de estator estabilizada en 78°C, entrega de par progresiva.",
            mediciones_taller=mediciones,
        )

    # 2. Rechazar si los parámetros cambian después de haberse validado la prueba (hash distinto)
    param_modificados = param.model_copy(update={"corriente_fase_max_a": 170})
    with pytest.raises(ErrorValidacionFisica, match="revalidar"):
        guardar_nuevo_caso_aprendido(
            especificaciones=moto,
            parametros_optimos=param_modificados,
            sintoma_inicial="Ajuste urbano de prueba.",
            notas_tecnicas="Prueba dinámica en circuito urbano de 25 min con estator en 68.5°C reales.",
            mediciones_taller=mediciones,
        )

    # 3. Guardado idempotente: llamar dos veces con el mismo contenido devuelve el mismo ID sin duplicar
    caso_1 = guardar_nuevo_caso_aprendido(
        especificaciones=moto,
        parametros_optimos=param,
        sintoma_inicial="Ajuste urbano de prueba idempotente.",
        notas_tecnicas="Prueba dinámica en circuito urbano de 25 min con estator en 68.5°C reales.",
        mediciones_taller=mediciones,
        exigir_datos_hardware_completos=True,
    )
    caso_2 = guardar_nuevo_caso_aprendido(
        especificaciones=moto,
        parametros_optimos=param,
        sintoma_inicial="Ajuste urbano de prueba idempotente.",
        notas_tecnicas="Prueba dinámica en circuito urbano de 25 min con estator en 68.5°C reales.",
        mediciones_taller=mediciones,
        exigir_datos_hardware_completos=True,
    )
    assert caso_1.id_caso == caso_2.id_caso == "TUN-061"

    # 4. Simular fallo parcial de ChromaDB durante el guardado y verificar recuperación posterior
    fn_chroma_original = vs_mod.obtener_cliente_chroma

    def _fallo_chroma() -> Any:
        raise RuntimeError("Fallo simulado de conexión a ChromaDB en mitad del guardado")

    monkeypatch.setattr(vs_mod, "obtener_cliente_chroma", _fallo_chroma)
    param_parcial = param.model_copy(update={"corriente_fase_max_a": 165})
    med_parcial = mediciones.model_copy(
        update={"hash_configuracion_probada": calcular_hash_configuracion(moto, param_parcial)}
    )
    caso_parcial = guardar_nuevo_caso_aprendido(
        especificaciones=moto,
        parametros_optimos=param_parcial,
        sintoma_inicial="Caso guardado con Chroma caído.",
        notas_tecnicas="Medición real en banco de rodillos durante 25 minutos: estator 69.0°C.",
        mediciones_taller=med_parcial,
    )
    assert caso_parcial.id_caso == "TUN-062"
    assert vs_mod.RUTA_PENDIENTES_SYNC.exists()

    # Restaurar ChromaDB (dentro del entorno aislado tmp_path) y ejecutar recuperar_indexaciones_pendientes()
    monkeypatch.setattr(vs_mod, "obtener_cliente_chroma", fn_chroma_original)
    info_rec = recuperar_indexaciones_pendientes()
    assert "TUN-062" in info_rec["recuperados"]
    assert not vs_mod.RUTA_PENDIENTES_SYNC.exists()

    # 5. Prueba de concurrencia: 4 hilos guardando casos distintos simultáneamente
    def _guardar_en_hilo(indice: int) -> str:
        p_hilo = ParametrosControladora(
            corriente_bateria_max_a=65 + indice,
            corriente_fase_max_a=150 + indice * 2,
            field_weakening_pct=6,
            rampa_acelerador_ms=400 + indice * 10,
            frenada_regenerativa_pct=28,
        )
        h_hilo = calcular_hash_configuracion(moto, p_hilo)
        m_hilo = MedicionesPruebaTaller(
            temperatura_motor_max_c=64.0 + indice,
            temperatura_controladora_max_c=50.0 + indice,
            autonomia_real_medida_km=85.0,
            duracion_prueba_min=20,
            hash_configuracion_probada=h_hilo,
        )
        c = guardar_nuevo_caso_aprendido(
            especificaciones=moto,
            parametros_optimos=p_hilo,
            sintoma_inicial=f"Prueba concurrente hilo #{indice} en taller.",
            notas_tecnicas=f"Resultado real medido en hilo #{indice}: temperatura final {64.0 + indice}°C.",
            mediciones_taller=m_hilo,
        )
        return c.id_caso

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids_concurrentes = list(pool.map(_guardar_en_hilo, range(1, 5)))

    assert len(set(ids_concurrentes)) == 4
    assert sorted(ids_concurrentes) == ["TUN-063", "TUN-064", "TUN-065", "TUN-066"]


def test_loopback_ollama_errores_y_dependencias_multiplataforma() -> None:
    """Verifica la validación estricta de direcciones loopback IPv4/IPv6 para Ollama, la compilación del módulo de interfaz y la declaración de dependencias."""
    assert validar_host_loopback_ollama("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert validar_host_loopback_ollama("http://localhost:11434") == "http://localhost:11434"
    assert validar_host_loopback_ollama("http://[::1]:11434") == "http://[::1]:11434"
    assert validar_host_loopback_ollama("::1") == "http://[::1]"
    assert validar_host_loopback_ollama("[::1]") == "http://[::1]"

    for host_externo in ["http://192.168.1.25:11434", "https://api.openai.com", "http://10.0.0.5:11434"]:
        with pytest.raises(ValueError, match="loopback"):
            validar_host_loopback_ollama(host_externo)
        estado_rechazado = verificar_estado_ollama(host=host_externo)
        assert estado_rechazado["ollama_activo"] is False

    raiz = obtener_ruta_raiz()
    ruta_main = raiz / "app" / "main.py"
    ruta_req = raiz / "requirements.txt"

    py_compile.compile(str(ruta_main), doraise=True)
    codigo_app = ruta_main.read_text(encoding="utf-8")
    assert "Aplicar Guardrails físicos automáticamente al guardar" not in codigo_app

    reqs = ruta_req.read_text(encoding="utf-8")
    for dep in ("streamlit", "chromadb", "ollama", "pydantic", "pandas", "pytest"):
        assert dep in reqs


def test_integracion_ui_preajustes_y_autocompletado_hardware() -> None:
    """Verifica que app/main.py compila y que todos los preajustes de demo tienen datos_hardware_completos()[0] == True y pasan validar_restricciones_fisicas."""
    from app.main import (
        PREAJUSTES_DEMO,
        autocompletar_hardware_por_controladora,
        calcular_margenes_seguridad_hardware,
        construir_especificaciones_desde_preset,
        generar_dataframe_curva_acelerador,
        generar_ficha_tecnica_markdown,
    )

    raiz = obtener_ruta_raiz()
    ruta_main = raiz / "app" / "main.py"
    py_compile.compile(str(ruta_main), doraise=True)
    codigo_app = ruta_main.read_text(encoding="utf-8")

    # Verificar presencia de elementos clave de UX/seguridad, diseño minimalista y terminología honesta en app/main.py
    assert "Especificaciones avanzadas de componentes" in codigo_app
    assert "Verificación completa de componentes" in codigo_app
    assert "Huella SHA-256 (`hash_configuracion_probada`)" in codigo_app
    assert "Firma criptográfica SHA-256" not in codigo_app
    assert "Guardar ajuste" in codigo_app
    assert "Descargar ficha (.md)" in codigo_app
    assert "VoltTune AI" in codigo_app
    assert '"Asistente"' in codigo_app
    assert '"Motocicleta"' in codigo_app
    assert '"Curvas"' in codigo_app
    assert "#00E676" in codigo_app and "#212121" in codigo_app

    param_semilla = ParametrosControladora(
        corriente_bateria_max_a=80,
        corriente_fase_max_a=180,
        field_weakening_pct=15,
        rampa_acelerador_ms=300,
        frenada_regenerativa_pct=25,
    )

    # Verificar todos los preajustes de demo y herramientas visuales
    for nombre_preset in PREAJUSTES_DEMO:
        esp = construir_especificaciones_desde_preset(nombre_preset)
        completo, faltantes = esp.datos_hardware_completos()
        assert completo is True, f"El preset '{nombre_preset}' tiene campos faltantes: {faltantes}"
        assert faltantes == []

        ventana = calcular_ventana_fisica_segura(esp, exigir_datos_hardware_completos=True)
        assert ventana["corriente_bateria_max_a"][0] <= ventana["corriente_bateria_max_a"][1]

        param_seguros = aplicar_guardrails_fisicos(
            esp,
            param_semilla,
            exigir_datos_hardware_completos=True,
        )
        validar_restricciones_fisicas(
            esp,
            param_seguros,
            exigir_datos_hardware_completos=True,
        )
        margenes = calcular_margenes_seguridad_hardware(esp, param_seguros)
        assert 0.0 < float(margenes["uso_dc_pct"]) <= 100.0
        assert 0.0 < float(margenes["uso_fase_pct"]) <= 100.0

        df_curva = generar_dataframe_curva_acelerador(param_seguros, param_semilla, id_hist="TUN-001")
        assert len(df_curva) == 41

        rec_demo = RecomendacionIA(
            parametros_recomendados=param_seguros,
            casos_referencia_ids=["TUN-001"],
            secciones_wiki_citadas=["SECCIÓN 1: Reglas de Seguridad Térmica y Relación Fase/Batería"],
            justificacion_tecnica="Justificación de prueba.",
            pasos_guiados_tecnico=["Paso 1"],
        )
        ficha_md = generar_ficha_tecnica_markdown(esp, rec_demo, sintoma="Prueba demo")
        assert "ORDEN DE TALLER Y FICHA TÉCNICA DE AJUSTE" in ficha_md
        assert "Prototipo académico con datos sintéticos" in ficha_md
        assert "Huella SHA-256 (`hash_configuracion_probada`)" in ficha_md
        assert calcular_hash_configuracion(esp, param_seguros) in ficha_md

    # Verificar autocompletado directo para las 5 controladoras principales (incluida Fardriver ND96530)
    config_controladoras = [
        ("Fardriver ND72300", 72, 75, 8.0, "Enduro / Off-road"),
        ("Fardriver ND96530", 72, 80, 12.0, "Deportivo / Aceleración"),
        ("Votol EM-150", 72, 60, 5.0, "Urbano / Eficiencia"),
        ("Sabvoton SVMC72150", 60, 55, 4.0, "Carga / Reparto"),
        ("Sevcon Gen4 Size6", 96, 70, 15.0, "Deportivo / Aceleración"),
    ]
    for ctrl, v_nom, cap_ah, pot_kw, uso in config_controladoras:
        hw = autocompletar_hardware_por_controladora(ctrl, v_nom, cap_ah, pot_kw)
        esp_ctrl = EspecificacionesMoto(
            modelo_moto=f"VoltTune Demo {ctrl}",
            voltaje_nominal_v=v_nom,
            capacidad_bateria_ah=cap_ah,
            potencia_motor_kw=pot_kw,
            tipo_controladora=ctrl,
            uso_objetivo=uso,  # type: ignore[arg-type]
            peso_piloto_carga_kg=85,
            **hw,
        )
        assert esp_ctrl.datos_hardware_completos() == (True, [])
        param_ok = aplicar_guardrails_fisicos(esp_ctrl, param_semilla, exigir_datos_hardware_completos=True)
        validar_restricciones_fisicas(esp_ctrl, param_ok, exigir_datos_hardware_completos=True)

    # Verificar ejecución completa de la interfaz con AppTest (incluyendo cálculo activo y envío de chat sin IDs duplicados)
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ruta_main), default_timeout=15)
    at.run()
    assert len(at.exception) == 0
    if len(at.chat_input) > 0:
        at.chat_input[0].set_value("¿Cómo ajusto la corriente de fase y rampa en esta controladora?").run()
        assert len(at.exception) == 0
        # Segunda ejecución tras st.rerun() con resultado_rag activo en todas las pestañas:
        at.run()
        assert len(at.exception) == 0
        # Enviar segunda consulta de seguimiento en el chat con resultado_rag ya activo:
        at.chat_input[0].set_value("¿Cómo verifico que no haya saturación térmica en el estator?").run()
        assert len(at.exception) == 0
        # Enviar petición imposible ("quiero que tenga alas"): debe ocultar tarjetas (0 métricas) y limpiar resultado_rag
        at.chat_input[0].set_value("quiero que tenga alas").run()
        assert len(at.exception) == 0
        assert at.session_state["resultado_rag"] is None
        assert len(at.metric) == 0


def test_coherencia_datos_sinteticos_y_criterios_validado() -> None:
    """
    Verifica la coherencia matemática y térmica de los casos sintéticos en data/casos_historicos.json
    (temperaturas dentro de límites declarados y huellas SHA-256 exactas) y que
    verificar_criterios_caso_validado rechace excesos térmicos o discrepancias de huella SHA-256.
    """
    casos = cargar_casos_json(solo_validados=True)
    assert len(casos) == 54
    for c in casos:
        verificar_criterios_caso_validado(c)
        assert c.mediciones_taller is not None
        assert c.especificaciones.temperatura_max_motor_c is not None
        assert c.especificaciones.temperatura_max_controladora_c is not None
        assert c.mediciones_taller.temperatura_motor_max_c <= c.especificaciones.temperatura_max_motor_c
        assert c.mediciones_taller.temperatura_controladora_max_c <= c.especificaciones.temperatura_max_controladora_c
        assert c.mediciones_taller.hash_configuracion_probada == calcular_hash_configuracion(
            c.especificaciones, c.parametros_optimos
        )

    # Si una medición sintética supera temperatura_max_motor_c declarada (ej. 102°C > 100°C en TUN-006), debe fallar
    caso_6 = casos[5]
    med_exceso = caso_6.mediciones_taller.model_copy(update={"temperatura_motor_max_c": 102.0})  # type: ignore[union-attr]
    caso_invalido_temp = caso_6.model_copy(update={"mediciones_taller": med_exceso})
    with pytest.raises(ErrorValidacionFisica, match="temperatura_motor_max_c"):
        verificar_criterios_caso_validado(caso_invalido_temp)


def test_preservacion_abstencion_y_recomendacion_no_aplicable(
    entorno_aislado_tmp: FakeOllamaClient,
) -> None:
    """
    Verifica que generar_recomendacion_rag preserve estrictamente abstencion=True,
    recomendacion_aplicable=False y motivo_bloqueo_o_abstencion cuando el LLM se abstiene
    o cuando las citas devueltas no pertenecen a las fuentes recuperadas.
    """
    inicializar_base_vectorial(forzar_reindexado=True)
    moto = _crear_moto_completa_urbana()

    # Caso A: El LLM devuelve explícitamente abstencion=True y recomendacion_aplicable=False
    motivo_llm = "Abstención del modelo: síntoma contradictorio con la evidencia recuperada."
    entorno_aislado_tmp.respuesta_chat_personalizada = {
        "parametros_recomendados": {
            "corriente_bateria_max_a": 70,
            "corriente_fase_max_a": 155,
            "field_weakening_pct": 8,
            "rampa_acelerador_ms": 400,
            "frenada_regenerativa_pct": 30,
        },
        "casos_referencia_ids": ["TUN-001"],
        "secciones_wiki_citadas": ["SECCIÓN 1: Reglas de Seguridad Térmica y Relación Fase/Batería"],
        "justificacion_tecnica": "El modelo decide abstenerse.",
        "pasos_guiados_tecnico": ["1. Revisar manualmente."],
        "recomendacion_aplicable": False,
        "abstencion": True,
        "motivo_bloqueo_o_abstencion": motivo_llm,
    }
    res_abs = generar_recomendacion_rag(moto, "Síntoma ambiguo de prueba", exigir_datos_hardware_completos=True)
    rec_abs: RecomendacionIA = res_abs["recomendacion"]
    assert rec_abs.abstencion is True
    assert rec_abs.recomendacion_aplicable is False
    assert rec_abs.motivo_bloqueo_o_abstencion == motivo_llm
    assert res_abs["modo_operacion"] == "abstencion_modelo"

    # Caso B: El LLM devuelve solo citas inventadas que no pertenecen a las fuentes recuperadas
    entorno_aislado_tmp.respuesta_chat_personalizada = {
        "parametros_recomendados": {
            "corriente_bateria_max_a": 70,
            "corriente_fase_max_a": 155,
            "field_weakening_pct": 8,
            "rampa_acelerador_ms": 400,
            "frenada_regenerativa_pct": 30,
        },
        "casos_referencia_ids": ["TUN-999"],
        "secciones_wiki_citadas": ["SECCIÓN 99: Inexistente"],
        "justificacion_tecnica": "Citas inventadas.",
        "pasos_guiados_tecnico": ["1. Paso"],
        "recomendacion_aplicable": True,
        "abstencion": False,
    }
    res_citas = generar_recomendacion_rag(moto, "Ajuste urbano", exigir_datos_hardware_completos=True)
    rec_citas: RecomendacionIA = res_citas["recomendacion"]
    assert rec_citas.abstencion is True
    assert rec_citas.recomendacion_aplicable is False
    assert res_citas["modo_operacion"] == "abstencion_citas_invalidas"
    assert rec_citas.casos_referencia_ids == []
    assert rec_citas.secciones_wiki_citadas == []
    entorno_aislado_tmp.respuesta_chat_personalizada = None


def test_actualizacion_chroma_al_modificar_contenido_o_metadata_mismo_id() -> None:
    """
    Verifica que inicializar_base_vectorial(forzar_reindexado=False) compare huella_sha256
    y actualice en ChromaDB cualquier caso o sección del manual técnico cuyo texto o metadatos
    cambien manteniendo el mismo identificador (TUN-001 o WIKI-SEC-1).
    """
    inicializar_base_vectorial(forzar_reindexado=True)
    cliente = obtener_cliente_chroma()
    col_casos = cliente.get_collection(name=COLECCION_CASOS)
    col_wiki = cliente.get_collection(name=COLECCION_WIKI)

    antes_caso = col_casos.get(ids=["TUN-001"], include=["documents", "metadatas"])
    huella_caso_antes = antes_caso["metadatas"][0]["huella_sha256"]

    antes_wiki = col_wiki.get(ids=["WIKI-SEC-1"], include=["documents", "metadatas"])
    huella_wiki_antes = antes_wiki["metadatas"][0]["huella_sha256"]

    # Modificar notas_tecnicas de TUN-001 en disco manteniendo id_caso="TUN-001"
    datos_json = json.loads(vs_mod.RUTA_CASOS_JSON.read_text(encoding="utf-8"))
    datos_json[0]["notas_tecnicas"] += " [Nota adicional para verificar actualización por huella SHA-256]."
    vs_mod.RUTA_CASOS_JSON.write_text(json.dumps(datos_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # Modificar el texto de la SECCIÓN 1 de la Wiki manteniendo su encabezado
    texto_wiki = vs_mod.RUTA_WIKI_MD.read_text(encoding="utf-8")
    texto_wiki_mod = texto_wiki.replace(
        "## SECCIÓN 1: Reglas de Seguridad Térmica y Relación Fase/Batería",
        "## SECCIÓN 1: Reglas de Seguridad Térmica y Relación Fase/Batería\n\nNota añadida para test de sincronización SHA-256.",
    )
    vs_mod.RUTA_WIKI_MD.write_text(texto_wiki_mod, encoding="utf-8")

    # Llamar con forzar_reindexado=False: debe detectar el cambio de huella_sha256 y hacer upsert
    inicializar_base_vectorial(forzar_reindexado=False)

    despues_caso = col_casos.get(ids=["TUN-001"], include=["documents", "metadatas"])
    assert despues_caso["metadatas"][0]["huella_sha256"] != huella_caso_antes
    assert "Nota adicional para verificar actualización por huella SHA-256" in despues_caso["documents"][0]

    despues_wiki = col_wiki.get(ids=["WIKI-SEC-1"], include=["documents", "metadatas"])
    assert despues_wiki["metadatas"][0]["huella_sha256"] != huella_wiki_antes
    assert "Nota añadida para test de sincronización SHA-256" in despues_wiki["documents"][0]


def test_abstencion_asistente_chat_sin_evidencia_wiki(
    entorno_aislado_tmp: FakeOllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifica que consultar_asistente_chat y generar_recomendacion_rag se abstengan de forma
    conversacional y sin emitir pasos ante peticiones imposibles ("quiero que tenga alas"),
    ajenas al dominio o sin evidencia en el manual técnico, y que los pasos válidos no usen
    paréntesis técnicos ni nombres internos de variables.
    """
    inicializar_base_vectorial(forzar_reindexado=True)
    moto = _crear_moto_completa_urbana()

    # 0. Verificar que justificacion_tecnica y pasos_guiados_tecnico son naturales, sin () ni nombres de variables internas
    res_valida = generar_recomendacion_rag(moto, "Quiero que acelere suave en ciudad", exigir_datos_hardware_completos=True)
    rec_valida: RecomendacionIA = res_valida["recomendacion"]
    assert len(rec_valida.pasos_guiados_tecnico) == 5
    variables_internas = (
        "corriente_bateria_max_a",
        "corriente_fase_max_a",
        "field_weakening_pct",
        "rampa_acelerador_ms",
        "frenada_regenerativa_pct",
    )
    for var_name in variables_internas:
        assert var_name not in rec_valida.justificacion_tecnica
    for paso in rec_valida.pasos_guiados_tecnico:
        assert "(" not in paso and ")" not in paso
        for var_name in variables_internas:
            assert var_name not in paso

    # 1. Petición imposible ("quiero que tenga alas"): no debe dar pasos ni recomendar parámetros
    res_alas = generar_recomendacion_rag(moto, "quiero que tenga alas", exigir_datos_hardware_completos=True)
    rec_alas: RecomendacionIA = res_alas["recomendacion"]
    assert rec_alas.abstencion is True
    assert rec_alas.recomendacion_aplicable is False
    assert rec_alas.pasos_guiados_tecnico == []

    resp_alas_chat = consultar_asistente_chat(
        mensaje_usuario="quiero que tenga alas",
        especificaciones=moto,
    )
    assert "alas" in resp_alas_chat.lower()
    assert "ABSTENCIÓN DEL ASISTENTE" not in resp_alas_chat
    assert "(" not in resp_alas_chat and ")" not in resp_alas_chat

    # 2. Consulta totalmente ajena al dominio en la base de conocimiento
    resp_fuera_dominio = consultar_asistente_chat(
        mensaje_usuario="¿Cuál es la receta de la paella valenciana tradicional?",
        especificaciones=moto,
    )
    assert any(k in resp_fuera_dominio.lower() for k in ("solo me encargo", "no te puedo ayudar", "parte eléctrica"))

    # 3. Cuando buscar_secciones_wiki devuelve lista vacía
    monkeypatch.setattr(rag_mod, "buscar_secciones_wiki", lambda consulta, top_k=2: [])
    resp_vacia = consultar_asistente_chat(
        mensaje_usuario="¿Cómo ajusto la corriente de fase y rampa en esta Votol?",
        especificaciones=moto,
    )
    assert "prefiero no inventarme" in resp_vacia.lower()

    # 4. Cuando la distancia semántica supera UMBRAL_DISTANCIA_WIKI_CHAT
    monkeypatch.setattr(
        rag_mod,
        "buscar_secciones_wiki",
        lambda consulta, top_k=2: [
            {
                "id_seccion": "WIKI-SEC-1",
                "titulo_seccion": "SECCIÓN 1",
                "contenido": "Contenido sobre fase y batería.",
                "distancia": 9.99,
            }
        ],
    )
    resp_lejana = consultar_asistente_chat(
        mensaje_usuario="¿Cómo ajusto la corriente de fase y batería?",
        especificaciones=moto,
    )
    assert "prefiero no recomendarte" in resp_lejana.lower()


def test_ast_sin_llamadas_globales_ollama_y_url_ipv6() -> None:
    """
    Inspecciona el AST de database/ y engine/ para confirmar que no existe ninguna llamada global
    directa a ollama.chat, ollama.embed, ollama.embeddings u ollama.list, que se utiliza
    obtener_cliente_ollama y que IPv6 conserva los corchetes http://[::1]:11434.
    """
    raiz = obtener_ruta_raiz()
    archivos_verificar = [
        raiz / "database" / "vector_store.py",
        raiz / "database" / "schemas.py",
        raiz / "engine" / "rag_engine.py",
    ]
    metodos_prohibidos = {"chat", "embed", "embeddings", "list"}

    for ruta_py in archivos_verificar:
        arbol = ast.parse(ruta_py.read_text(encoding="utf-8"), filename=str(ruta_py))
        for nodo in ast.walk(arbol):
            if isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Attribute):
                if isinstance(nodo.func.value, ast.Name) and nodo.func.value.id == "ollama":
                    assert nodo.func.attr not in metodos_prohibidos, (
                        f"Llamada global prohibida 'ollama.{nodo.func.attr}' encontrada en {ruta_py}"
                    )

    assert validar_host_loopback_ollama("http://[::1]:11434") == "http://[::1]:11434"
    assert validar_host_loopback_ollama("http://[::1]") == "http://[::1]"
    assert validar_host_loopback_ollama("::1") == "http://[::1]"


def test_validez_field_weakening_y_regeneracion_desactivados_cero_pct() -> None:
    """
    Verifica que field_weakening_pct=0, frenada_regenerativa_pct=0 y corriente_carga_regen_max_a=0
    sean aceptados como estados desactivados válidos en esquemas, ventana física, guardrails y validación.
    """
    moto = _crear_moto_completa_urbana().model_copy(update={"corriente_carga_regen_max_a": 0})
    ventana = calcular_ventana_fisica_segura(moto, exigir_datos_hardware_completos=True)
    assert ventana["field_weakening_pct"][0] == 0
    assert ventana["frenada_regenerativa_pct"] == (0, 0)

    param_cero = ParametrosControladora(
        corriente_bateria_max_a=70,
        corriente_fase_max_a=155,
        field_weakening_pct=0,
        rampa_acelerador_ms=400,
        frenada_regenerativa_pct=0,
    )
    validar_restricciones_fisicas(moto, param_cero, exigir_datos_hardware_completos=True)
    recortados = aplicar_guardrails_fisicos(moto, param_cero, exigir_datos_hardware_completos=True)
    assert recortados.field_weakening_pct == 0
    assert recortados.frenada_regenerativa_pct == 0


def test_invalidacion_resultado_previo_ui_y_estados_persistencia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifica que ejecutar_calculo_rag_en_sesion invalide el resultado previo cuando un nuevo cálculo falla,
    y que obtener_estado_persistencia_caso distinga entre guardado_en_json, pendiente_indexar_chroma e indexado_en_chroma.
    """
    from app.main import ejecutar_calculo_rag_en_sesion

    inicializar_base_vectorial(forzar_reindexado=True)
    moto_valida = _crear_moto_completa_urbana()
    sesion_simulada: dict[str, Any] = {}

    # 1. Primer cálculo válido pobla sesion_simulada["resultado_rag"]
    res_ok = ejecutar_calculo_rag_en_sesion(
        datos_especificaciones=moto_valida,
        sintoma="Ajuste urbano suave",
        exigir_auditoria_hw=True,
        estado_sesion=sesion_simulada,
    )
    assert sesion_simulada["resultado_rag"] is res_ok
    assert sesion_simulada["especificaciones_actuales"] == moto_valida

    # 2. Segundo cálculo inválido (voltaje negativo) lanza excepción e invalida inmediatamente resultado_rag
    datos_invalidos = moto_valida.model_dump()
    datos_invalidos["voltaje_nominal_v"] = -72
    with pytest.raises(ValidationError):
        ejecutar_calculo_rag_en_sesion(
            datos_especificaciones=datos_invalidos,
            sintoma="Cálculo fallido",
            exigir_auditoria_hw=True,
            estado_sesion=sesion_simulada,
        )
    assert sesion_simulada["resultado_rag"] is None
    assert sesion_simulada["especificaciones_actuales"] is None

    # 3. Verificar distinción de estados de persistencia (JSON vs Pendiente vs Indexado en ChromaDB)
    estado_tun1 = obtener_estado_persistencia_caso("TUN-001")
    assert estado_tun1["guardado_en_json"] is True
    assert estado_tun1["pendiente_indexar_chroma"] is False
    assert estado_tun1["indexado_en_chroma"] is True
    assert estado_tun1["estado"] == "indexado_en_chroma"

    # Simular caída de ChromaDB al guardar un nuevo caso -> estado debe ser 'pendiente_indexar_chroma'
    fn_chroma_orig = vs_mod.obtener_cliente_chroma
    monkeypatch.setattr(
        vs_mod,
        "obtener_cliente_chroma",
        lambda: (_ for _ in ()).throw(RuntimeError("ChromaDB caído")),
    )
    param_nuevo = ParametrosControladora(
        corriente_bateria_max_a=70,
        corriente_fase_max_a=155,
        field_weakening_pct=0,
        rampa_acelerador_ms=400,
        frenada_regenerativa_pct=0,
    )
    hash_nuevo = calcular_hash_configuracion(moto_valida, param_nuevo)
    med_nueva = MedicionesPruebaTaller(
        temperatura_motor_max_c=65.0,
        temperatura_controladora_max_c=52.0,
        autonomia_real_medida_km=87.0,
        duracion_prueba_min=25,
        hash_configuracion_probada=hash_nuevo,
    )
    caso_pend = guardar_nuevo_caso_aprendido(
        especificaciones=moto_valida,
        parametros_optimos=param_nuevo,
        sintoma_inicial="Prueba con FW y Regen en 0%.",
        notas_tecnicas="Caso sintético guardado mientras ChromaDB estaba caído.",
        mediciones_taller=med_nueva,
        exigir_datos_hardware_completos=True,
    )
    monkeypatch.setattr(vs_mod, "obtener_cliente_chroma", fn_chroma_orig)
    estado_pend = obtener_estado_persistencia_caso(caso_pend.id_caso)
    assert estado_pend["guardado_en_json"] is True
    assert estado_pend["pendiente_indexar_chroma"] is True
    assert estado_pend["indexado_en_chroma"] is False
    assert estado_pend["estado"] == "pendiente_indexar_chroma"

    # Al recuperar las indexaciones pendientes, pasa a 'indexado_en_chroma'
    recuperar_indexaciones_pendientes()
    estado_final = obtener_estado_persistencia_caso(caso_pend.id_caso)
    assert estado_final["guardado_en_json"] is True
    assert estado_final["pendiente_indexar_chroma"] is False
    assert estado_final["indexado_en_chroma"] is True
    assert estado_final["estado"] == "indexado_en_chroma"


def test_lecturas_puras_vector_store_sin_reindexado_ni_rehash_disco(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifica que buscar_casos_similares() y buscar_secciones_wiki() actúan como operaciones
    puras de lectura sobre ChromaDB y NO vuelven a invocar inicializar_base_vectorial()
    ni re-hashean ni leen archivos de disco en cada consulta.
    """
    inicializar_base_vectorial(forzar_reindexado=True)
    moto = _crear_moto_completa_urbana()

    llamadas_disco = {
        "inicializar_base_vectorial": 0,
        "cargar_casos_json": 0,
        "hash_caso": 0,
        "hash_wiki": 0,
    }

    def _spy_inicializar(*args: Any, **kwargs: Any) -> dict[str, int]:
        llamadas_disco["inicializar_base_vectorial"] += 1
        raise AssertionError("buscar_* no debe invocar inicializar_base_vectorial()")

    def _spy_cargar_json(*args: Any, **kwargs: Any) -> list[CasoTuning]:
        llamadas_disco["cargar_casos_json"] += 1
        raise AssertionError("buscar_* no debe leer casos_historicos.json de disco")

    def _spy_hash_caso(*args: Any, **kwargs: Any) -> str:
        llamadas_disco["hash_caso"] += 1
        raise AssertionError("buscar_* no debe recalcular huellas SHA-256 de casos")

    def _spy_hash_wiki(*args: Any, **kwargs: Any) -> str:
        llamadas_disco["hash_wiki"] += 1
        raise AssertionError("buscar_* no debe recalcular huellas SHA-256 de la Wiki")

    monkeypatch.setattr(vs_mod, "inicializar_base_vectorial", _spy_inicializar)
    monkeypatch.setattr(vs_mod, "cargar_casos_json", _spy_cargar_json)
    monkeypatch.setattr(vs_mod, "_calcular_huella_sincronizacion_caso", _spy_hash_caso)
    monkeypatch.setattr(vs_mod, "_calcular_huella_sincronizacion_wiki", _spy_hash_wiki)

    casos = buscar_casos_similares(moto, "Tirones en ciudad y falta de autonomía", top_k=3)
    secciones = buscar_secciones_wiki("relación corriente de fase y batería", top_k=2)

    assert len(casos) == 3
    assert len(secciones) == 2
    assert llamadas_disco == {
        "inicializar_base_vectorial": 0,
        "cargar_casos_json": 0,
        "hash_caso": 0,
        "hash_wiki": 0,
    }


def test_preservacion_justificacion_y_pasos_llm_y_nota_recorte_guardrail(
    entorno_aislado_tmp: FakeOllamaClient,
) -> None:
    """
    Verifica que cuando el LLM respeta la ventana física segura inyectada en el prompt,
    su justificacion_tecnica y pasos_guiados_tecnico se conservan íntegramente sin ser
    sobreescritos por una plantilla fija, y que solo se añade la nota de ajuste de seguridad
    cuando un guardrail determinista tiene que recortar un valor numérico.
    """
    inicializar_base_vectorial(forzar_reindexado=True)
    moto = _crear_moto_completa_urbana()

    casos_previos = buscar_casos_similares(moto, "Ajuste urbano progresivo", top_k=3)
    wiki_previa = buscar_secciones_wiki("Ajuste urbano progresivo", top_k=3)
    id_caso_real = casos_previos[0]["caso"].id_caso
    titulo_wiki_real = wiki_previa[0]["titulo_seccion"]

    justificacion_original_llm = (
        f"Razonamiento propio del LLM: para suavizar la entrega en tráfico urbano con referencia en {id_caso_real}, "
        "fijamos una corriente máxima de batería en 72A y corriente de fase del motor en 160A con rampa del acelerador en 410ms."
    )
    pasos_originales_llm = [
        "1. Verificar en caballete la alineación de sensores Hall de la Votol EM-150.",
        "2. Programar corriente máxima de batería en 72A y corriente de fase del motor en 160A.",
        "3. Configurar debilitamiento de campo en 8%, rampa del acelerador en 410ms y frenada regenerativa en 28%.",
    ]

    # 1. Cuando los parámetros del LLM están dentro de la ventana física segura: preserva texto y pasos exactos
    entorno_aislado_tmp.respuesta_chat_personalizada = {
        "parametros_recomendados": {
            "corriente_bateria_max_a": 72,
            "corriente_fase_max_a": 160,
            "field_weakening_pct": 8,
            "rampa_acelerador_ms": 410,
            "frenada_regenerativa_pct": 28,
        },
        "casos_referencia_ids": [id_caso_real],
        "secciones_wiki_citadas": [titulo_wiki_real],
        "justificacion_tecnica": justificacion_original_llm,
        "pasos_guiados_tecnico": pasos_originales_llm,
        "recomendacion_aplicable": True,
        "abstencion": False,
    }

    res_intacto = generar_recomendacion_rag(moto, "Ajuste urbano progresivo", exigir_datos_hardware_completos=True)
    rec_intacto: RecomendacionIA = res_intacto["recomendacion"]

    assert rec_intacto.justificacion_tecnica == justificacion_original_llm
    assert "Nota de ajuste de seguridad" not in rec_intacto.justificacion_tecnica
    assert rec_intacto.pasos_guiados_tecnico == pasos_originales_llm

    # 2. Cuando el LLM excede un límite físico (ej. field_weakening_pct=28% > 10% máx urbano): conserva base + añade nota de recorte
    entorno_aislado_tmp.respuesta_chat_personalizada = {
        "parametros_recomendados": {
            "corriente_bateria_max_a": 72,
            "corriente_fase_max_a": 160,
            "field_weakening_pct": 28,
            "rampa_acelerador_ms": 410,
            "frenada_regenerativa_pct": 25,
        },
        "casos_referencia_ids": [id_caso_real],
        "secciones_wiki_citadas": [titulo_wiki_real],
        "justificacion_tecnica": f"El modelo sugiere debilitamiento de campo en 28% basándose en {id_caso_real}.",
        "pasos_guiados_tecnico": ["1. Ajustar debilitamiento de campo en 28% y probar."],
        "recomendacion_aplicable": True,
        "abstencion": False,
    }

    res_recortado = generar_recomendacion_rag(moto, "Ajuste urbano progresivo", exigir_datos_hardware_completos=True)
    rec_recortado: RecomendacionIA = res_recortado["recomendacion"]

    assert rec_recortado.parametros_recomendados.field_weakening_pct == 10
    assert "El modelo sugiere debilitamiento de campo en 10%" in rec_recortado.justificacion_tecnica
    assert "Nota de ajuste de seguridad" in rec_recortado.justificacion_tecnica
    assert "de 28% a 10%" in rec_recortado.justificacion_tecnica
    assert rec_recortado.pasos_guiados_tecnico == ["1. Ajustar debilitamiento de campo en 10% y probar."]
    entorno_aislado_tmp.respuesta_chat_personalizada = None



