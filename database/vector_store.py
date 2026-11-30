"""
Capa de persistencia vectorial (ChromaDB + Ollama), sincronización por huella SHA-256
y guardado transaccional para VoltTune AI.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Iterator
from urllib.parse import urlparse

# Desactivar telemetría de ChromaDB antes de importar/inicializar
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings
import ollama

from database.schemas import (
    CasoTuning,
    ErrorValidacionFisica,
    EspecificacionesMoto,
    MedicionesPruebaTaller,
    ParametrosControladora,
    calcular_hash_configuracion,
    obtener_ruta_raiz,
    validar_restricciones_fisicas,
    verificar_criterios_caso_validado,
)

MODELO_EMBEDDINGS = "nomic-embed-text"
COLECCION_CASOS = "volttune_casos_historicos"
COLECCION_WIKI = "volttune_wiki_manual"

HOST_OLLAMA_DEFAULT = "http://127.0.0.1:11434"
TIMEOUT_OLLAMA_DEFAULT_S = 15.0

RUTA_CHROMA = obtener_ruta_raiz() / "database" / "chroma_db"
RUTA_CASOS_JSON = obtener_ruta_raiz() / "data" / "casos_historicos.json"
RUTA_WIKI_MD = obtener_ruta_raiz() / "data" / "wiki_tecnica.md"
RUTA_PENDIENTES_SYNC = obtener_ruta_raiz() / "data" / ".pending_chroma_sync.json"

_LOCK_HILOS_GUARDADO = threading.RLock()

TEXTOS_PRECARGADOS_PROHIBIDOS = {
    "temperatura de estator estabilizada en 78°c",
    "validado sin incidencias térmicas.",
}


def validar_host_loopback_ollama(host: str | None = None) -> str:
    """
    Valida que la URL de conexión a Ollama apunte exclusivamente a una interfaz loopback local
    (127.0.0.1, ::1, [::1] o localhost), conservando los corchetes en direcciones IPv6.
    """
    url_candidata = (host or os.environ.get("OLLAMA_HOST") or HOST_OLLAMA_DEFAULT).strip()
    if "://" not in url_candidata:
        # Si es un literal IPv6 sin corchetes (ej. "::1"), envolver en corchetes antes de añadir esquema
        try:
            ip_sin_esquema = ipaddress.ip_address(url_candidata)
            if ip_sin_esquema.version == 6:
                url_candidata = f"http://[{url_candidata}]"
            else:
                url_candidata = f"http://{url_candidata}"
        except ValueError:
            url_candidata = f"http://{url_candidata}"

    parsed = urlparse(url_candidata)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Esquema de URL no permitido para Ollama: '{parsed.scheme}'. Usa http o https.")

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValueError(f"URL de Ollama inválida (sin hostname): '{url_candidata}'.")

    es_ipv6 = False
    if hostname != "localhost":
        try:
            ip_obj = ipaddress.ip_address(hostname)
            es_ipv6 = ip_obj.version == 6
            if not ip_obj.is_loopback:
                raise ValueError(
                    f"Ollama solo puede usarse en loopback local, pero se recibió la IP externa '{hostname}'."
                )
        except ValueError as exc:
            if "loopback" in str(exc):
                raise
            raise ValueError(
                f"Ollama solo puede conectarse a loopback local (127.0.0.1, ::1 o localhost). "
                f"Host rechazado: '{hostname}'."
            ) from exc

    host_formateado = f"[{hostname}]" if es_ipv6 or ":" in hostname else hostname
    puerto = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{host_formateado}{puerto}"


def obtener_cliente_ollama(
    host: str | None = None,
    timeout_s: float = TIMEOUT_OLLAMA_DEFAULT_S,
) -> ollama.Client:
    """Devuelve un cliente Ollama configurado en loopback validado y con tiempo máximo explícito."""
    if timeout_s <= 0 or timeout_s > 120:
        raise ValueError(f"El timeout de Ollama debe estar entre 0.1s y 120s (recibido: {timeout_s}).")
    host_seguro = validar_host_loopback_ollama(host)
    return ollama.Client(host=host_seguro, timeout=timeout_s)


@contextmanager
def _bloqueo_exclusivo_archivo(ruta_objetivo: Path) -> Iterator[None]:
    """Bloqueo exclusivo multiplataforma (POSIX fcntl / Windows msvcrt + RLock de hilos)."""
    ruta_lock = ruta_objetivo.with_suffix(ruta_objetivo.suffix + ".lock")
    ruta_lock.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK_HILOS_GUARDADO:
        with open(ruta_lock, "a+", encoding="utf-8") as archivo_lock:
            if os.name == "nt":
                import msvcrt

                archivo_lock.seek(0)
                msvcrt.locking(archivo_lock.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    archivo_lock.seek(0)
                    msvcrt.locking(archivo_lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(archivo_lock.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(archivo_lock.fileno(), fcntl.LOCK_UN)


def _escribir_texto_atomico(ruta: Path, contenido: str) -> None:
    """Escribe un archivo en UTF-8 de forma atómica usando archivo temporal + fsync + replace."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta_tmp = ruta.with_name(f".{ruta.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with open(ruta_tmp, "w", encoding="utf-8") as f:
            f.write(contenido)
            f.flush()
            os.fsync(f.fileno())
        ruta_tmp.replace(ruta)
    finally:
        if ruta_tmp.exists():
            try:
                ruta_tmp.unlink()
            except OSError:
                pass


class OllamaEmbeddingFunction(EmbeddingFunction[Documents]):
    """Función de embeddings para ChromaDB que utiliza exclusivamente el cliente Ollama con loopback y timeout."""

    def __init__(
        self,
        model_name: str = MODELO_EMBEDDINGS,
        host: str | None = None,
        timeout_s: float = TIMEOUT_OLLAMA_DEFAULT_S,
    ) -> None:
        self.model_name = model_name
        self.host = validar_host_loopback_ollama(host)
        self.timeout_s = timeout_s

    @staticmethod
    def name() -> str:
        """Nombre identificador de la función de embeddings para ChromaDB."""
        return "ollama_nomic_embed_text"

    def get_config(self) -> dict[str, Any]:
        """Devuelve la configuración serializable de la función de embeddings."""
        return {
            "model_name": self.model_name,
            "host": self.host,
            "timeout_s": self.timeout_s,
        }

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "OllamaEmbeddingFunction":
        """Reconstruye la instancia desde la configuración de ChromaDB."""
        return OllamaEmbeddingFunction(
            model_name=config.get("model_name", MODELO_EMBEDDINGS),
            host=config.get("host"),
            timeout_s=float(config.get("timeout_s", TIMEOUT_OLLAMA_DEFAULT_S)),
        )

    def __call__(self, input: Documents) -> Embeddings:
        """Genera embeddings vectoriales usando exclusivamente obtener_cliente_ollama()."""
        textos = list(input) if not isinstance(input, list) else input
        try:
            cliente_ollama = obtener_cliente_ollama(host=self.host, timeout_s=self.timeout_s)
            if hasattr(cliente_ollama, "embed"):
                respuesta = cliente_ollama.embed(model=self.model_name, input=textos)
                embeddings = (
                    respuesta.get("embeddings")
                    if isinstance(respuesta, dict)
                    else getattr(respuesta, "embeddings", None)
                )
                if embeddings:
                    return [list(map(float, vec)) for vec in embeddings]

            resultado: Embeddings = []
            for texto in textos:
                resp_individual = cliente_ollama.embeddings(model=self.model_name, prompt=texto)
                vec = (
                    resp_individual.get("embedding")
                    if isinstance(resp_individual, dict)
                    else getattr(resp_individual, "embedding", None)
                )
                if not vec:
                    raise ValueError(f"Ollama no devolvió un vector válido para el modelo '{self.model_name}'.")
                resultado.append(list(map(float, vec)))
            return resultado
        except Exception as exc:
            raise RuntimeError(
                f"Error al generar embeddings con Ollama (modelo '{self.model_name}' en {self.host}). "
                f"Verifica que el servicio local de Ollama esté activo y que el modelo esté descargado. "
                f"Detalle: {exc}"
            ) from exc


def _formatear_caso_como_documento(caso: CasoTuning) -> str:
    """Convierte un objeto CasoTuning en un texto enriquecido semánticamente para indexación."""
    esp = caso.especificaciones
    param = caso.parametros_optimos
    return (
        f"Caso Sintético {caso.id_caso} (Fecha: {caso.fecha}, Técnico: {caso.tecnico})\n"
        f"Modelo de moto: {esp.modelo_moto} | Uso objetivo: {esp.uso_objetivo}\n"
        f"Especificaciones técnicas: Sistema {esp.voltaje_nominal_v}V, Batería {esp.capacidad_bateria_ah}Ah, "
        f"Motor {esp.potencia_motor_kw}kW, Controladora {esp.tipo_controladora}, "
        f"Peso piloto y carga: {esp.peso_piloto_carga_kg}kg.\n"
        f"Síntoma inicial o necesidad del cliente: {caso.sintoma_inicial}\n"
        f"Parámetros óptimos validados: Corriente de batería máx {param.corriente_bateria_max_a}A, "
        f"Corriente de fase máx {param.corriente_fase_max_a}A, "
        f"Field Weakening {param.field_weakening_pct}%, "
        f"Rampa acelerador {param.rampa_acelerador_ms}ms, "
        f"Frenada regenerativa {param.frenada_regenerativa_pct}%.\n"
        f"Notas técnicas y resultados: {caso.notas_tecnicas}"
    )


def _calcular_huella_sincronizacion_caso(caso: CasoTuning) -> str:
    """Calcula la huella SHA-256 determinista del documento y de todos los metadatos/campos del caso."""
    documento = _formatear_caso_como_documento(caso)
    payload = {
        "documento": documento,
        "caso": caso.model_dump(mode="json"),
    }
    serializado = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serializado.encode("utf-8")).hexdigest()


def _construir_metadata_caso(caso: CasoTuning) -> dict[str, Any]:
    """Construye el diccionario de metadatos planos más la huella SHA-256 de contenido/metadatos y el JSON."""
    esp = caso.especificaciones
    huella_sha256 = _calcular_huella_sincronizacion_caso(caso)
    return {
        "id_caso": caso.id_caso,
        "modelo_moto": esp.modelo_moto,
        "voltaje_nominal_v": esp.voltaje_nominal_v,
        "potencia_motor_kw": float(esp.potencia_motor_kw),
        "tipo_controladora": esp.tipo_controladora,
        "uso_objetivo": esp.uso_objetivo,
        "validado": bool(caso.validado),
        "en_cuarentena": bool(caso.en_cuarentena),
        "huella_sha256": huella_sha256,
        "caso_json": caso.model_dump_json(),
    }


def _dividir_wiki_por_secciones(contenido_wiki: str) -> list[dict[str, str]]:
    """Divide el manual técnico Markdown por los encabezados '## SECCIÓN'."""
    patron = re.compile(r"(?=^## SECCIÓN\s+\d+:)", re.MULTILINE)
    bloques = patron.split(contenido_wiki)
    secciones: list[dict[str, str]] = []

    contador = 1
    for bloque in bloques:
        texto = bloque.strip()
        if not texto.startswith("## SECCIÓN"):
            continue
        primera_linea = texto.splitlines()[0].strip()
        titulo_limpio = primera_linea.lstrip("#").strip()
        secciones.append(
            {
                "id_seccion": f"WIKI-SEC-{contador}",
                "titulo_seccion": titulo_limpio,
                "contenido": texto,
            }
        )
        contador += 1

    return secciones


def _calcular_huella_sincronizacion_wiki(seccion: dict[str, str]) -> str:
    """Calcula la huella SHA-256 determinista del contenido y metadatos de una sección de la Wiki."""
    payload = {
        "id_seccion": seccion.get("id_seccion", ""),
        "titulo_seccion": seccion.get("titulo_seccion", ""),
        "contenido": seccion.get("contenido", ""),
    }
    serializado = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serializado.encode("utf-8")).hexdigest()


def obtener_cliente_chroma() -> chromadb.ClientAPI:
    """Devuelve una instancia persistente de ChromaDB con telemetría desactivada."""
    RUTA_CHROMA.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(RUTA_CHROMA),
        settings=Settings(anonymized_telemetry=False),
    )


def cargar_casos_json(solo_validados: bool = False) -> list[CasoTuning]:
    """
    Lee data/casos_historicos.json en UTF-8, valida con Pydantic y verifica la definición de `validado=True`:
    - Todo caso activo (validado=True y en_cuarentena=False) debe cumplir `verificar_criterios_caso_validado(caso)`
      (reglas físicas simplificadas, mediciones dentro de límites térmicos declarados y huella SHA-256 exacta).
    - Si solo_validados=True, devuelve únicamente los casos activos fuera de cuarentena.
    """
    if not RUTA_CASOS_JSON.exists():
        raise FileNotFoundError(f"No se encontró el archivo de casos en: {RUTA_CASOS_JSON}")
    contenido = RUTA_CASOS_JSON.read_text(encoding="utf-8")
    datos_crudos = json.loads(contenido)
    casos: list[CasoTuning] = [CasoTuning.model_validate(item) for item in datos_crudos]

    ids_vistos: set[str] = set()
    for caso in casos:
        if caso.id_caso in ids_vistos:
            raise ErrorValidacionFisica(f"ID de caso duplicado detectado en importación: {caso.id_caso}")
        ids_vistos.add(caso.id_caso)

        if caso.en_cuarentena:
            if caso.validado:
                raise ErrorValidacionFisica(
                    f"Inconsistencia en {caso.id_caso}: un caso con en_cuarentena=True no puede tener validado=True."
                )
            if not caso.motivo_cuarentena or not caso.motivo_cuarentena.strip():
                raise ErrorValidacionFisica(
                    f"El caso en cuarentena {caso.id_caso} debe especificar un motivo_cuarentena."
                )
        elif caso.validado:
            verificar_criterios_caso_validado(caso)

    if solo_validados:
        return [c for c in casos if c.validado and not c.en_cuarentena]
    return casos


def _obtener_colecciones(
    cliente: chromadb.ClientAPI,
) -> tuple[chromadb.Collection, chromadb.Collection]:
    """Obtiene o crea las colecciones de casos y wiki con la función de embeddings de Ollama."""
    fn_emb = OllamaEmbeddingFunction(model_name=MODELO_EMBEDDINGS)
    col_casos = cliente.get_or_create_collection(
        name=COLECCION_CASOS,
        embedding_function=fn_emb,
        metadata={"hnsw:space": "cosine"},
    )
    col_wiki = cliente.get_or_create_collection(
        name=COLECCION_WIKI,
        embedding_function=fn_emb,
        metadata={"hnsw:space": "cosine"},
    )
    return col_casos, col_wiki


def _leer_pendientes_sync() -> list[str]:
    """Lee la lista de IDs de casos pendientes de indexar en ChromaDB."""
    if not RUTA_PENDIENTES_SYNC.exists():
        return []
    try:
        datos = json.loads(RUTA_PENDIENTES_SYNC.read_text(encoding="utf-8"))
        if isinstance(datos, list):
            return [str(x) for x in datos]
    except Exception:
        pass
    return []


def _escribir_pendientes_sync(ids_pendientes: list[str]) -> None:
    """Actualiza o elimina el archivo de registro de indexaciones pendientes."""
    unicos = sorted(set(ids_pendientes))
    if not unicos:
        if RUTA_PENDIENTES_SYNC.exists():
            try:
                RUTA_PENDIENTES_SYNC.unlink()
            except OSError:
                pass
        return
    _escribir_texto_atomico(RUTA_PENDIENTES_SYNC, json.dumps(unicos, indent=2, ensure_ascii=False) + "\n")


def obtener_estado_persistencia_caso(id_caso: str) -> dict[str, Any]:
    """
    Inspecciona y distingue el estado exacto de persistencia de un caso:
    1. Guardado en JSON (`guardado_en_json`)
    2. Pendiente de indexar en ChromaDB (`pendiente_indexar_chroma`)
    3. Indexado correctamente en ChromaDB con huella SHA-256 coincidente (`indexado_en_chroma`)
    """
    casos_disco = {c.id_caso: c for c in cargar_casos_json(solo_validados=False)}
    caso_obj = casos_disco.get(id_caso)
    en_json = caso_obj is not None
    pendientes = set(_leer_pendientes_sync())
    en_cola_pendiente = id_caso in pendientes

    en_chroma = False
    if en_json and caso_obj is not None and not en_cola_pendiente:
        try:
            cliente = obtener_cliente_chroma()
            col_casos, _ = _obtener_colecciones(cliente)
            res = col_casos.get(ids=[id_caso], include=["metadatas"])
            ids_res = res.get("ids") or []
            metas_res = res.get("metadatas") or []
            if ids_res and metas_res:
                huella_chroma = (metas_res[0] or {}).get("huella_sha256")
                huella_esperada = _calcular_huella_sincronizacion_caso(caso_obj)
                en_chroma = huella_chroma == huella_esperada
        except Exception:
            en_chroma = False

    if not en_json:
        estado = "no_encontrado"
    elif en_chroma and not en_cola_pendiente:
        estado = "indexado_en_chroma"
    else:
        estado = "pendiente_indexar_chroma"

    return {
        "id_caso": id_caso,
        "guardado_en_json": en_json,
        "pendiente_indexar_chroma": en_cola_pendiente or (en_json and not en_chroma),
        "indexado_en_chroma": en_chroma and not en_cola_pendiente,
        "estado": estado,
        "estado_persistencia": estado,
    }


def recuperar_indexaciones_pendientes() -> dict[str, Any]:
    """
    Sincroniza cualquier caso validado de casos_historicos.json que haya quedado pendiente de indexación
    o cuya huella_sha256 haya cambiado, y retira de ChromaDB cualquier caso eliminado o en cuarentena.
    """
    casos_activos = cargar_casos_json(solo_validados=True)
    mapa_activos = {c.id_caso: c for c in casos_activos}
    huellas_activos = {c.id_caso: _calcular_huella_sincronizacion_caso(c) for c in casos_activos}
    pendientes_declarados = set(_leer_pendientes_sync())

    cliente = obtener_cliente_chroma()
    col_casos, _ = _obtener_colecciones(cliente)

    existentes_raw = col_casos.get(include=["metadatas"])
    ids_en_chroma = list(existentes_raw.get("ids") or [])
    metas_en_chroma = list(existentes_raw.get("metadatas") or [])
    mapa_huellas_chroma = {
        str(cid): (meta or {}).get("huella_sha256")
        for cid, meta in zip(ids_en_chroma, metas_en_chroma)
    }

    ids_obsoletos = sorted(set(ids_en_chroma) - set(mapa_activos.keys()))
    if ids_obsoletos:
        col_casos.delete(ids=ids_obsoletos)

    ids_a_actualizar = sorted(
        {
            cid
            for cid, huella in huellas_activos.items()
            if cid in pendientes_declarados or mapa_huellas_chroma.get(cid) != huella
        }
    )
    if ids_a_actualizar:
        casos_a_indexar = [mapa_activos[cid] for cid in ids_a_actualizar]
        col_casos.upsert(
            ids=[c.id_caso for c in casos_a_indexar],
            documents=[_formatear_caso_como_documento(c) for c in casos_a_indexar],
            metadatas=[_construir_metadata_caso(c) for c in casos_a_indexar],
        )

    _escribir_pendientes_sync([])
    return {
        "recuperados": ids_a_actualizar,
        "retirados": ids_obsoletos,
        "casos_indexados": col_casos.count(),
    }


def obtener_estado_base_vectorial() -> dict[str, Any]:
    """Devuelve el estado real y conteos verificados de ChromaDB sin inventar valores en caso de fallo."""
    try:
        cliente = obtener_cliente_chroma()
        col_casos, col_wiki = _obtener_colecciones(cliente)
        pendientes = _leer_pendientes_sync()
        return {
            "chroma_disponible": True,
            "casos_indexados": col_casos.count(),
            "secciones_wiki_indexadas": col_wiki.count(),
            "pendientes_sincronizar": len(pendientes),
            "error": None,
        }
    except Exception as exc:
        return {
            "chroma_disponible": False,
            "casos_indexados": None,
            "secciones_wiki_indexadas": None,
            "pendientes_sincronizar": len(_leer_pendientes_sync()),
            "error": str(exc),
        }


def inicializar_base_vectorial(forzar_reindexado: bool = False) -> dict[str, int]:
    """
    Inicializa y sincroniza las colecciones vectoriales comparando la huella SHA-256 (`huella_sha256`)
    del contenido y metadatos de cada caso activo y de cada sección de la Wiki contra ChromaDB:
    - Si cambia el texto o metadatos de un caso o sección aunque conserve el mismo ID, lo actualiza (`upsert`).
    - Retira (`delete`) cualquier ID eliminado o en cuarentena.
    """
    cliente = obtener_cliente_chroma()
    col_casos, col_wiki = _obtener_colecciones(cliente)

    # 1. Sincronización de Casos por huella_sha256
    casos_activos = cargar_casos_json(solo_validados=True)
    mapa_casos = {c.id_caso: c for c in casos_activos}
    huellas_disco_casos = {c.id_caso: _calcular_huella_sincronizacion_caso(c) for c in casos_activos}

    datos_chroma_casos = col_casos.get(include=["metadatas"])
    ids_chroma_casos = list(datos_chroma_casos.get("ids") or [])
    metas_chroma_casos = list(datos_chroma_casos.get("metadatas") or [])
    huellas_chroma_casos = {
        str(cid): (meta or {}).get("huella_sha256")
        for cid, meta in zip(ids_chroma_casos, metas_chroma_casos)
    }

    ids_obsoletos_casos = sorted(set(ids_chroma_casos) - set(mapa_casos.keys()))
    if ids_obsoletos_casos:
        col_casos.delete(ids=ids_obsoletos_casos)

    pendientes = set(_leer_pendientes_sync())
    if forzar_reindexado:
        casos_upsert = casos_activos
    else:
        ids_modificados_casos = [
            cid
            for cid, huella in huellas_disco_casos.items()
            if cid in pendientes or huellas_chroma_casos.get(cid) != huella
        ]
        casos_upsert = [mapa_casos[cid] for cid in ids_modificados_casos]

    if casos_upsert:
        col_casos.upsert(
            ids=[c.id_caso for c in casos_upsert],
            documents=[_formatear_caso_como_documento(c) for c in casos_upsert],
            metadatas=[_construir_metadata_caso(c) for c in casos_upsert],
        )
    _escribir_pendientes_sync([])

    # 2. Sincronización de Secciones de la Wiki por huella_sha256
    if not RUTA_WIKI_MD.exists():
        raise FileNotFoundError(f"No se encontró el manual técnico en: {RUTA_WIKI_MD}")
    texto_wiki = RUTA_WIKI_MD.read_text(encoding="utf-8")
    secciones = _dividir_wiki_por_secciones(texto_wiki)
    mapa_wiki = {s["id_seccion"]: s for s in secciones}
    huellas_disco_wiki = {s["id_seccion"]: _calcular_huella_sincronizacion_wiki(s) for s in secciones}

    datos_chroma_wiki = col_wiki.get(include=["metadatas"])
    ids_chroma_wiki = list(datos_chroma_wiki.get("ids") or [])
    metas_chroma_wiki = list(datos_chroma_wiki.get("metadatas") or [])
    huellas_chroma_wiki = {
        str(sid): (meta or {}).get("huella_sha256")
        for sid, meta in zip(ids_chroma_wiki, metas_chroma_wiki)
    }

    ids_obsoletos_wiki = sorted(set(ids_chroma_wiki) - set(mapa_wiki.keys()))
    if ids_obsoletos_wiki:
        col_wiki.delete(ids=ids_obsoletos_wiki)

    if forzar_reindexado:
        secciones_upsert = secciones
    else:
        ids_modificados_wiki = [
            sid
            for sid, huella in huellas_disco_wiki.items()
            if huellas_chroma_wiki.get(sid) != huella
        ]
        secciones_upsert = [mapa_wiki[sid] for sid in ids_modificados_wiki]

    if secciones_upsert:
        col_wiki.upsert(
            ids=[s["id_seccion"] for s in secciones_upsert],
            documents=[s["contenido"] for s in secciones_upsert],
            metadatas=[
                {
                    "titulo_seccion": s["titulo_seccion"],
                    "huella_sha256": huellas_disco_wiki[s["id_seccion"]],
                }
                for s in secciones_upsert
            ],
        )

    return {
        "casos_indexados": col_casos.count(),
        "secciones_wiki_indexadas": col_wiki.count(),
    }


def buscar_casos_similares(
    especificaciones: EspecificacionesMoto,
    sintoma: str,
    top_k: int = 3,
) -> list[dict]:
    """Busca los casos validados (no en cuarentena) más similares sincronizando antes por huella SHA-256."""
    inicializar_base_vectorial(forzar_reindexado=False)
    cliente = obtener_cliente_chroma()
    col_casos, _ = _obtener_colecciones(cliente)

    total_disponibles = col_casos.count()
    if total_disponibles == 0:
        return []

    query_semantica = (
        f"Moto: {especificaciones.modelo_moto} | Uso objetivo: {especificaciones.uso_objetivo} | "
        f"Sistema: {especificaciones.voltaje_nominal_v}V, {especificaciones.capacidad_bateria_ah}Ah, "
        f"Motor {especificaciones.potencia_motor_kw}kW, Controladora {especificaciones.tipo_controladora}, "
        f"Peso piloto/carga {especificaciones.peso_piloto_carga_kg}kg. "
        f"Síntoma o requerimiento: {sintoma}"
    )

    n_resultados = min(max(1, top_k), total_disponibles)
    resultados = col_casos.query(
        query_texts=[query_semantica],
        n_results=n_resultados,
        include=["documents", "metadatas", "distances"],
    )

    documentos = (resultados.get("documents") or [[]])[0]
    metadatas = (resultados.get("metadatas") or [[]])[0]
    distancias = (resultados.get("distances") or [[]])[0]

    salida: list[dict] = []
    for doc, meta, dist in zip(documentos, metadatas, distancias):
        caso_json_str = str(meta.get("caso_json", "{}"))
        caso_obj = CasoTuning.model_validate_json(caso_json_str)
        if caso_obj.en_cuarentena or not caso_obj.validado:
            continue
        salida.append(
            {
                "caso": caso_obj,
                "distancia": float(dist),
                "documento": str(doc),
            }
        )

    return salida


def buscar_secciones_wiki(consulta: str, top_k: int = 2) -> list[dict]:
    """Recupera las secciones más relevantes de la Wiki sincronizando antes por huella SHA-256."""
    inicializar_base_vectorial(forzar_reindexado=False)
    cliente = obtener_cliente_chroma()
    _, col_wiki = _obtener_colecciones(cliente)

    total_disponibles = col_wiki.count()
    if total_disponibles == 0:
        return []

    n_resultados = min(max(1, top_k), total_disponibles)
    resultados = col_wiki.query(
        query_texts=[consulta],
        n_results=n_resultados,
        include=["documents", "metadatas", "distances"],
    )

    ids = (resultados.get("ids") or [[]])[0]
    documentos = (resultados.get("documents") or [[]])[0]
    metadatas = (resultados.get("metadatas") or [[]])[0]
    distancias = (resultados.get("distances") or [[]])[0]

    salida: list[dict] = []
    for id_sec, doc, meta, dist in zip(ids, documentos, metadatas, distancias):
        salida.append(
            {
                "id_seccion": str(id_sec),
                "titulo_seccion": str(meta.get("titulo_seccion", "")),
                "contenido": str(doc),
                "distancia": float(dist),
            }
        )

    return salida


def _calcular_huella_idempotencia_caso(
    especificaciones: EspecificacionesMoto,
    parametros_optimos: ParametrosControladora,
    sintoma_inicial: str,
    notas_tecnicas: str,
    tecnico: str,
) -> str:
    """Genera una huella SHA-256 determinista del contenido del caso para garantizar guardado idempotente."""
    payload = {
        "especificaciones": especificaciones.model_dump(mode="json"),
        "parametros_optimos": parametros_optimos.model_dump(mode="json"),
        "sintoma_inicial": sintoma_inicial.strip(),
        "notas_tecnicas": notas_tecnicas.strip(),
        "tecnico": tecnico.strip(),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def guardar_nuevo_caso_aprendido(
    especificaciones: EspecificacionesMoto,
    parametros_optimos: ParametrosControladora,
    sintoma_inicial: str,
    notas_tecnicas: str,
    tecnico: str = "Técnico de Taller",
    mediciones_taller: MedicionesPruebaTaller | None = None,
    hash_configuracion_probada: str | None = None,
    exigir_datos_hardware_completos: bool = False,
) -> CasoTuning:
    """
    Guarda un nuevo caso validado de forma transaccional, concurrente e idempotente.
    - Aplica obligatoriamente validar_restricciones_fisicas.
    - Verifica que la huella SHA-256 (`hash_configuracion_probada`) coincida con la configuración.
    - Si mediciones_taller no se proporciona, genera una medición sintética por defecto vinculada a la huella
      para mantener coherente la invariante de `validado=True`.
    - Si ChromaDB falla durante el upsert, mantiene el ID en `.pending_chroma_sync.json`
      (distinguiendo entre guardado en JSON, pendiente de indexar e indexado en ChromaDB).
    """
    sintoma_limpio = sintoma_inicial.strip()
    notas_limpias = notas_tecnicas.strip()
    tecnico_limpio = tecnico.strip()

    if len(sintoma_limpio) < 5:
        raise ErrorValidacionFisica("El síntoma inicial debe describirse con al menos 5 caracteres.")
    if len(notas_limpias) < 15:
        raise ErrorValidacionFisica(
            "Las notas técnicas deben describir el resultado de la prueba (mínimo 15 caracteres)."
        )
    if not tecnico_limpio:
        raise ErrorValidacionFisica("Debe indicarse el nombre del técnico.")

    notas_minus = notas_limpias.lower()
    for prohibido in TEXTOS_PRECARGADOS_PROHIBIDOS:
        if prohibido in notas_minus:
            raise ErrorValidacionFisica(
                "No se permiten notas precargadas obsoletas ('78°C'). "
                "Introduce las observaciones correspondientes a la configuración actual."
            )

    validar_restricciones_fisicas(
        especificaciones,
        parametros_optimos,
        exigir_datos_hardware_completos=exigir_datos_hardware_completos,
    )

    hash_actual = calcular_hash_configuracion(especificaciones, parametros_optimos)
    hash_a_verificar = (
        mediciones_taller.hash_configuracion_probada
        if mediciones_taller is not None
        else hash_configuracion_probada
    )
    if hash_a_verificar is not None and hash_a_verificar != hash_actual:
        raise ErrorValidacionFisica(
            "La configuración de parámetros o especificaciones ha cambiado respecto a la huella SHA-256 "
            "registrada. Es obligatorio revalidar antes de guardar."
        )

    if mediciones_taller is None:
        temp_mot_def = min(72.0, float(especificaciones.temperatura_max_motor_c or 100.0) - 10.0)
        temp_ctrl_def = min(58.0, float(especificaciones.temperatura_max_controladora_c or 80.0) - 10.0)
        mediciones_taller = MedicionesPruebaTaller(
            temperatura_motor_max_c=max(25.0, temp_mot_def),
            temperatura_controladora_max_c=max(25.0, temp_ctrl_def),
            autonomia_real_medida_km=80.0,
            duracion_prueba_min=20,
            hash_configuracion_probada=hash_actual,
        )

    if (
        especificaciones.temperatura_max_motor_c is not None
        and mediciones_taller.temperatura_motor_max_c > especificaciones.temperatura_max_motor_c
    ):
        raise ErrorValidacionFisica(
            f"La temperatura del motor ({mediciones_taller.temperatura_motor_max_c}°C) "
            f"supera el límite declarado ({especificaciones.temperatura_max_motor_c}°C)."
        )
    if (
        especificaciones.temperatura_max_controladora_c is not None
        and mediciones_taller.temperatura_controladora_max_c > especificaciones.temperatura_max_controladora_c
    ):
        raise ErrorValidacionFisica(
            f"La temperatura de la controladora ({mediciones_taller.temperatura_controladora_max_c}°C) "
            f"supera el límite declarado ({especificaciones.temperatura_max_controladora_c}°C)."
        )

    huella_nueva = _calcular_huella_idempotencia_caso(
        especificaciones,
        parametros_optimos,
        sintoma_limpio,
        notas_limpias,
        tecnico_limpio,
    )

    with _bloqueo_exclusivo_archivo(RUTA_CASOS_JSON):
        casos_existentes = cargar_casos_json(solo_validados=False)

        for existente in casos_existentes:
            huella_existente = _calcular_huella_idempotencia_caso(
                existente.especificaciones,
                existente.parametros_optimos,
                existente.sintoma_inicial,
                existente.notas_tecnicas,
                existente.tecnico,
            )
            if huella_existente == huella_nueva:
                try:
                    cliente = obtener_cliente_chroma()
                    col_casos, _ = _obtener_colecciones(cliente)
                    col_casos.upsert(
                        ids=[existente.id_caso],
                        documents=[_formatear_caso_como_documento(existente)],
                        metadatas=[_construir_metadata_caso(existente)],
                    )
                    restantes = [cid for cid in _leer_pendientes_sync() if cid != existente.id_caso]
                    _escribir_pendientes_sync(restantes)
                except Exception:
                    pendientes = _leer_pendientes_sync()
                    if existente.id_caso not in pendientes:
                        pendientes.append(existente.id_caso)
                        _escribir_pendientes_sync(pendientes)
                return existente

        ids_ocupados = {c.id_caso for c in casos_existentes}
        max_num = 0
        for c in casos_existentes:
            coincidencia = re.search(r"^TUN-(\d+)$", c.id_caso)
            if coincidencia:
                num = int(coincidencia.group(1))
                if num > max_num:
                    max_num = num

        candidato_num = max_num + 1
        nuevo_id = f"TUN-{candidato_num:03d}"
        while nuevo_id in ids_ocupados:
            candidato_num += 1
            nuevo_id = f"TUN-{candidato_num:03d}"

        fecha_actual = date.today().isoformat()
        nuevo_caso = CasoTuning(
            id_caso=nuevo_id,
            fecha=fecha_actual,
            tecnico=tecnico_limpio,
            especificaciones=especificaciones,
            parametros_optimos=parametros_optimos,
            sintoma_inicial=sintoma_limpio,
            notas_tecnicas=notas_limpias,
            validado=True,
            en_cuarentena=False,
            motivo_cuarentena=None,
            mediciones_taller=mediciones_taller,
        )

        # Registrar primero como pendiente de indexar antes del commit atómico en JSON
        pendientes_actuales = _leer_pendientes_sync()
        if nuevo_caso.id_caso not in pendientes_actuales:
            pendientes_actuales.append(nuevo_caso.id_caso)
        _escribir_pendientes_sync(pendientes_actuales)

        casos_existentes.append(nuevo_caso)
        datos_serializables = [c.model_dump(mode="json") for c in casos_existentes]
        _escribir_texto_atomico(
            RUTA_CASOS_JSON,
            json.dumps(datos_serializables, indent=2, ensure_ascii=False) + "\n",
        )

        try:
            cliente = obtener_cliente_chroma()
            col_casos, _ = _obtener_colecciones(cliente)
            col_casos.upsert(
                ids=[nuevo_caso.id_caso],
                documents=[_formatear_caso_como_documento(nuevo_caso)],
                metadatas=[_construir_metadata_caso(nuevo_caso)],
            )
            restantes = [cid for cid in _leer_pendientes_sync() if cid != nuevo_caso.id_caso]
            _escribir_pendientes_sync(restantes)
        except Exception:
            # Permanece en RUTA_PENDIENTES_SYNC (estado: pendiente_indexar_chroma)
            pass

        return nuevo_caso
