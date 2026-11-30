# MANUAL TÉCNICO DE CALIBRACIÓN Y TUNING — VOLTTUNE AI (TALLER DE MOVILIDAD ELÉCTRICA · DATOS SINTÉTICOS)

Documento de referencia técnica con **datos 100 % sintéticos y reglas físicas simplificadas** para la parametrización de controladoras BLDC/PMSM en motocicletas eléctricas dentro de un entorno de taller de movilidad eléctrica. Ningún ajuste debe declararse aplicable únicamente por capacidad en Ah o ratio fase/batería: el sistema exige verificar la referencia y revisión de controladora, batería, BMS y motor junto con sus límites declarados en el catálogo sintético, vinculando cada ajuste mediante su **huella SHA-256** (`hash_configuracion_probada`).

> **Nota sobre simplificaciones físicas académicas del prototipo:** Las fórmulas de relación Fase/Batería (`1.6x` a `3.0x`), tasa de descarga C (`0.6C` a `4.0C`), ventana de potencia (`0.75x` a `3.4x`) y estimación lineal de corriente regenerativa (`corriente_bateria_max_a * frenada_regenerativa_pct / 100`) son **simplificaciones físicas académicas del prototipo**, diseñadas para validar la coherencia matemática y el sistema de *guardrails* deterministas, y no constituyen especificaciones oficiales de ningún fabricante.

---

## SECCIÓN 1: Reglas de Seguridad Térmica y Relación Fase/Batería

El equilibrio entre la corriente de línea o bus DC de batería (`corriente_bateria_max_a`) y la corriente de fase del motor (`corriente_fase_max_a`) determina el par de arranque y el estrés térmico modelado en el estator, los MOSFETs de la controladora y el paquete de celdas.

### 1.1 Relación entre Corriente de Fase y Corriente de Batería (Simplificación Física Académica)
- **Envolvente física obligatoria (`1.6x` a `3.0x`):** En toda configuración operativa de este prototipo académico, `corriente_fase_max_a` debe ser estrictamente mayor que `corriente_bateria_max_a`, manteniéndose dentro de la envolvente simplificada de **1.6x a 3.0x** (y hasta **2.5x** máximo en controladoras Sabvoton SVMC72150).
- **Ventanas nominales de diseño según perfil:**
  - **Relación conservadora (`2.0x` a `2.3x`):** Recomendada para perfiles `Urbano / Eficiencia` y `Carga / Reparto`. Reduce las pérdidas resistivas ($I^2 \cdot R$) en el bobinado del estator durante arrancadas continuas con carga pesada.
  - **Relación media (`2.4x` a `2.7x`):** Configuración equilibrada para `Mixto / Touring`, ofreciendo empuje lineal en recuperaciones sin penalizar térmicamente el cobre.
  - **Relación de alto par (`2.7x` a `3.0x`):** Destinada a `Deportivo / Aceleración` y `Enduro / Off-road`, siempre que no se supere el límite máximo de corriente de fase declarado para la controladora y el motor.

### 1.2 Límites Térmicos del Motor, Controladora y Duración de Pico
- **Umbral crítico de desmagnetización del motor (`110°C`):** Los imanes permanentes de neodimio (NdFeB grados N38SH / N42UH) sufren pérdidas irreversibles de flujo magnético si el rotor/estator supera los **110°C**. La temperatura máxima declarada del motor (`temperatura_max_motor_c`) nunca puede fijarse por encima de **110°C**, y en las mediciones sintéticas de taller (mínimo 15 minutos) la sonda NTC/KTY84 debe situarse por debajo de `temperatura_max_motor_c` (habitualmente entre **50°C y 100°C**).
- **Temperatura máxima de controladora (`80°C` a `90°C` según modelo):** La etapa de potencia MOSFET no debe superar el límite térmico declarado de cada modelo (`80°C` en Sabvoton, `85°C` en Fardriver y Votol, `90°C` en Sevcon Gen4).
- **Duración máxima de pico (`10 s` a `15 s`):** Las corrientes máximas de fase y línea solo pueden sostenerse durante la ventana transitoria declarada en el catálogo del prototipo (`duracion_pico_max_s` entre **10 s y 15 s**).

### 1.3 Protección del BMS, Tensión Máxima del Pack y Tasa C (Simplificación Física Académica)
- **Tasa de descarga C admisible (`0.6C` a `4.0C`):** Según la regla física simplificada del prototipo, la corriente de línea `corriente_bateria_max_a` debe situarse dentro del rango **0.6C a 4.0C** respecto a `capacidad_bateria_ah`, manteniendo una potencia eléctrica de bus (`voltaje_nominal_v * corriente_bateria_max_a / 1000`) entre **0.75x y 3.4x** la potencia nominal continua del motor (`potencia_motor_kw`).
- **Respeto estricto a límites de BMS y bus de controladora:** `corriente_bateria_max_a` jamás puede exceder `corriente_descarga_continua_max_a` (batería/BMS) ni `corriente_bus_controladora_max_a` (límite de bus DC declarado para la controladora). Si la demanda mínima del motor supera cualquiera de estos techos, la configuración es físicamente incompatible y debe rechazarse.

---

## SECCIÓN 2: Debilitamiento de Campo (Field Weakening)

El parámetro `field_weakening_pct` inyecta corriente reactiva en el eje directo ($I_d$ negativo) para contrarrestar la fuerza contraelectromotriz (Back-EMF) a altas RPM.

### 2.1 Impacto en Consumo, Temperatura a Altas RPM y Desactivación (`0%`)
- Incrementar `field_weakening_pct` eleva el consumo de corriente de línea y el calentamiento del estator a velocidad máxima.
- Se permite configurar `field_weakening_pct` en **`0%` (desactivado)** cuando no se desea debilitamiento de campo, sin superar nunca el techo operativo del prototipo de **45%** en taller (límite absoluto de esquema Pydantic: **60%**).

### 2.2 Límites Máximos Obligatorios según Uso Objetivo
- **Urbano / Eficiencia y Carga / Reparto (`0%` a `10%`):**
  - El límite máximo permitido es **10%** (pudiendo dejarse en `0%` desactivado). En reparto y tráfico urbano evita sobreconsumos inútiles y protege la autonomía.
- **Enduro / Off-road (`0%` a `20%`):**
  - El límite máximo permitido es **20%**, aportando elasticidad en enlaces de pista sin comprometer la temperatura en zonas lentas.
- **Mixto / Touring (`0%` a `25%`):**
  - El límite máximo permitido es **25%**, suficiente para mantener cruceros interurbanos estables con margen de adelantamiento.
- **Deportivo / Aceleración (`0%` a `45%`):**
  - El límite máximo permitido en el prototipo es **45%** (siempre que la batería sea de al menos 60Ah en controladoras Votol).

---

## SECCIÓN 3: Curvas de Acelerador (rampa_acelerador_ms) y Ergonomía

El parámetro `rampa_acelerador_ms` regula el tiempo de interpolación en milisegundos (entre **50 ms y 1000 ms**, con mínimo de **100 ms a 120 ms** según controladora) desde el giro del puño Hall hasta la entrega del par objetivo.

### 3.1 Rampa Alta (`350 ms` a `600 ms`) — Suavidad, Lluvia y Reparto
- **Aplicación:** Perfiles `Urbano / Eficiencia` y `Carga / Reparto`.
- **Comportamiento técnico:** Amortigua los transitorios de corriente (`dI/dt`), protege la transmisión secundaria con carga pesada y evita pérdidas de tracción sobre asfalto húmedo.

### 3.2 Rampa Media (`200 ms` a `350 ms`) — Uso Mixto y Touring
- **Aplicación:** Perfil `Mixto / Touring`.
- **Comportamiento técnico:** Respuesta progresiva y directa para conducción interurbana con acompañante o equipaje.

### 3.3 Rampa Baja (`100 ms` a `200 ms`) — Respuesta Directa en Circuito y Enduro
- **Aplicación:** Perfiles `Deportivo / Aceleración` y `Enduro / Off-road`.
- **Comportamiento técnico:** Respuesta inmediata para superar obstáculos en trialera o salir de curva en circuito. En controladoras **Fardriver ND72300** y **Fardriver ND96530** nunca debe bajarse de **120 ms** para evitar impacto mecánico en el eje estriado.

---

## SECCIÓN 4: Frenada Regenerativa (frenada_regenerativa_pct) y Protección del BMS

El parámetro `frenada_regenerativa_pct` define el porcentaje de retención electromagnética y recarga hacia el paquete de baterías al cortar gas o accionar el freno (`0%` equivale a frenada regenerativa desactivada).

### 4.1 Restricciones de Corriente de Carga Regenerativa y SoC (Simplificación Física Académica)
- **Límite de amperios de regeneración (`corriente_carga_regen_max_a`):** Mediante la regla física simplificada del prototipo, la corriente regenerativa estimada (`corriente_bateria_max_a * frenada_regenerativa_pct / 100`) nunca puede superar el límite declarado de carga regenerativa admitido por el BMS/celdas ni el límite de regeneración de la controladora. Si `corriente_carga_regen_max_a == 0`, entonces `frenada_regenerativa_pct` debe ser obligatoriamente `0%` (regeneración desactivada).
- **Protección con batería al 95%-100% SoC o celdas frías (<5°C):** Una regeneración excesiva con el pack lleno dispara el corte por sobretensión del BMS (`voltaje_max_pack_v`) y en frío favorece el *lithium plating*, casos en los que también es válido fijar `frenada_regenerativa_pct = 0%`.

### 4.2 Límites Máximos Obligatorios por Escenario de Conducción
- **Ciudad y Reparto (`Urbano / Eficiencia` y `Carga / Reparto`: `0%` a `40%`):**
  - Rango habitual de **25% a 40%** (máximo permitido **40%**, mínimo **0%** desactivado), optimizando la recuperación de energía entre semáforos y reduciendo el desgaste de pastillas.
- **Mixto / Touring y Deportivo (`0%` a `35%`):**
  - Rango habitual de **20% a 35%** (máximo permitido **35%**, mínimo **0%** desactivado), emulando el freno motor natural en apoyos de carretera o circuito.
- **Enduro / Off-road (`0%` a `15%`):**
  - El límite máximo permitido es **15%** (rango habitual **0% a 15%**). Superar el 15% en tierra suelta, barro o descensos pedregosos provoca el bloqueo de la rueda trasera al cortar gas.

---

## SECCIÓN 5: Particularidades y Límites Declarados por Controladora (Fardriver, Votol, Sabvoton, Sevcon)

En este prototipo académico es obligatorio verificar que las especificaciones del vehículo y los parámetros recomendados respeten los límites declarados en el catálogo de referencia (`CATALOGO_LIMITES_CONTROLADORAS`) para cada modelo y revisión:

### 5.1 Fardriver ND72300 y ND96530 (Referencias del catálogo: `Fardriver ND72300 Rev.B` y `Fardriver ND96530 Rev.B`)
- **Límites eléctricos y térmicos declarados (`Fardriver ND72300 Rev.B`):**
  - Tensión nominal admisible: **48V a 72V** (tensión máxima absoluta del pack: **88.0V**).
  - Corriente máxima de bus DC (`corriente_bateria_max_a`): **110 A**.
  - Corriente máxima de fase (`corriente_fase_max_a`): **300 A** (duración máxima de pico: **10 s**).
  - Corriente máxima de regeneración: **55 A** | Temperatura máxima de controladora: **85°C**.
- **Límites eléctricos y térmicos declarados (`Fardriver ND96530 Rev.B` — Alta Potencia Enduro/Sport):**
  - Tensión nominal admisible: **72V a 96V** (tensión máxima absoluta del pack: **115.0V**).
  - Corriente máxima de bus DC (`corriente_bateria_max_a`): **220 A**.
  - Corriente máxima de fase (`corriente_fase_max_a`): **530 A** (duración máxima de pico: **12 s**).
  - Corriente máxima de regeneración: **80 A** | Temperatura máxima de controladora: **85°C**.
- **Regla de dimensionamiento:** Cualquier ajuste que requiera más de **110 A de bus DC** o **300 A de fase** (como en los casos sintéticos `TUN-003` Enduro Pro 12kW a `135A/380A` y `TUN-004` Street RS 10kW a `150A/420A`) debe dimensionarse sobre la `Fardriver ND96530 Rev.B` o `Sevcon Gen4 Size6 Rev.C`, quedando automáticamente bloqueado o en cuarentena si se intenta aplicar sobre una `ND72300 Rev.B`.
- **Calibración y rampa:** Ejecutar rutina *Auto-Learn* con rueda trasera en caballete. Mantener `rampa_acelerador_ms >= 120 ms` con *Start Softness* activo.

### 5.2 Votol EM-150 (Referencia del catálogo: `Votol EM-150/2 Rev.1.4`)
- **Límites eléctricos y térmicos declarados:**
  - Tensión nominal admisible: **48V a 72V** (tensión máxima absoluta del pack: **90.0V**).
  - Corriente máxima de bus DC (`corriente_bateria_max_a`): **150 A**.
  - Corriente máxima de fase (`corriente_fase_max_a`): **400 A** (duración máxima de pico: **12 s**).
  - Corriente máxima de regeneración: **60 A** | Temperatura máxima de controladora: **85°C**.
- **Calibración y particularidades:** Configurar ángulo de fase en **120°** y *Hall Shift Angle* en **-60°** (verificar consumo en vacío < 3.5 A en caballete). En baterías de capacidad inferior a **60 Ah**, no superar el **30%** de `field_weakening_pct` para evitar oscilaciones armónicas.

### 5.3 Sabvoton SVMC72150 (Referencia del catálogo: `Sabvoton SVMC72150 Rev.2.1`)
- **Límites eléctricos y térmicos declarados:**
  - Tensión nominal admisible: **48V a 72V** (tensión máxima absoluta del pack: **90.0V**).
  - Corriente máxima de bus DC (`corriente_bateria_max_a`): **150 A**.
  - Corriente máxima de fase (`corriente_fase_max_a`): **350 A** (duración máxima de pico: **10 s**).
  - Relación máxima Fase/Batería en el catálogo: **2.5x** (`corriente_fase_max_a <= 2.5 * corriente_bateria_max_a`).
  - Corriente máxima de regeneración: **60 A** | Temperatura máxima de controladora: **80°C**.
- **Calibración y particularidades:** Ejecutar obligatoriamente el `Hall Angle Test` tras cualquier intervención en rueda o estator (desviación admisible < ±2°). Activar *Slide Recharge* progresivo.

### 5.4 Sevcon Gen4 (Referencia del catálogo: `Sevcon Gen4 Size6 Rev.C`)
- **Límites eléctricos y térmicos declarados:**
  - Tensión nominal admisible: **72V a 96V** (tensión máxima absoluta del pack: **116.0V**).
  - Corriente máxima de bus DC (`corriente_bateria_max_a`): **180 A**.
  - Corriente máxima de fase (`corriente_fase_max_a`): **500 A** (duración máxima de pico: **15 s**).
  - Corriente máxima de regeneración: **90 A** | Temperatura máxima de controladora: **90°C**.
- **Calibración y particularidades:** Calibrar el *Motor Offset Angle* mediante software DVT con perfil DCF de referencia del taller y verificar mapa de recorte térmico de estator (inicio a 95°C, corte límite a 110°C).
