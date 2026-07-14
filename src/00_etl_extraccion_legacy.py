# ==========================================
# Fase 0: Pipeline ETL Directo a DBF (Bypass FoxPro) - Versión Blindada
# ==========================================
from dbfread import DBF
import pandas as pd
import numpy as np
import os
import re
import warnings

# Silenciar las advertencias de migración de Pandas 3.0 para mantener la consola limpia
warnings.filterwarnings('ignore', category=FutureWarning)

print("🏭 Iniciando Pipeline ETL DataOps: Extracción nativa desde repositorio Chilarom...")

# Ruta física directa a la base de datos de FoxPro
RUTA_FOXPRO = r'C:\Desarrollo\Chilarom\datos'

# Definimos las tablas físicas exactas que necesitamos leer
TABLAS_REQUERIDAS = [
    'CLRORDPR', 'CLRHMOVI', 'AABINSUM', 'AABESTEC', 'AINCONSU', 
    'AABGENER', 'APLRIMAQ', 'APLRIMAT', 'MERMAS'
]

def extraer_tabla_dbf(nombre_tabla):
    ruta_completa = os.path.join(RUTA_FOXPRO, f'{nombre_tabla}.DBF')
    if not os.path.exists(ruta_completa):
        ruta_completa = os.path.join(RUTA_FOXPRO, f'{nombre_tabla}.dbf')
        if not os.path.exists(ruta_completa):
            print(f"⚠️ ADVERTENCIA: Tabla {nombre_tabla} no encontrada.")
            return pd.DataFrame()
            
    print(f"⏳ Extrayendo {nombre_tabla}.DBF a memoria RAM...")
    try:
        # TRUCO MAESTRO PARA AABINSUM: 
        # raw=True fuerza a dbfread a devolver TODO como bytes, saltando cualquier intento
        # de convertir a flotante y fallar miserablemente.
        # Luego lo decodificamos manualmente de forma segura.
        
        # Leemos los registros crudos (yields lists of bytes)
        table = DBF(ruta_completa, encoding='latin-1', ignore_missing_memofile=True, raw=True, load=True)
        
        # Función para decodificar bytes ignorando errores y limpiando nulos (\x00)
        def decode_safe(val):
            if isinstance(val, bytes):
                return val.decode('latin-1', errors='ignore').replace('\x00', '').strip()
            return str(val).strip() if val is not None else ""

        # Construir la lista de diccionarios decodificados
        records = []
        for row in table:
            decoded_row = {k: decode_safe(v) for k, v in row.items()}
            records.append(decoded_row)
            
        df = pd.DataFrame(records)
        df.columns = df.columns.str.strip().str.upper()
        
        # Limpieza estándar
        df = df.replace(['nan', '', 'None'], pd.NA)
            
        print(f"✅ {nombre_tabla} cargada. Filas: {len(df):,}")
        return df
    except Exception as e:
        print(f"💥 Error al leer {nombre_tabla}: {e}")
        return pd.DataFrame()

# ---------------------------------------------------------
# 1. EXTRACCIÓN A MEMORIA
# ---------------------------------------------------------
db = {}
for tabla in TABLAS_REQUERIDAS:
    db[tabla] = extraer_tabla_dbf(tabla)

# ---------------------------------------------------------
# 2. TRANSFORMACIÓN Y CRUCES RELACIONALES
# ---------------------------------------------------------
print("\n⚙️ Ejecutando transformaciones en memoria (Replicando lógica SQL Legacy)...")
dataframes_ml = {}

CLIENTES_TOP = ["003", "065", "011", "002", "085", "091", "007", "046", "147", "124"]

def unificar_llave(op, sec):
    op_str = re.sub(r'\D', '', str(op))
    sec_str = re.sub(r'\D', '', str(sec))
    op_int = int(op_str) if op_str else 0
    sec_int = int(sec_str) if sec_str else 0
    return int(f"{op_int}{sec_int:02d}")

# B. CONSTRUCCIÓN DE LA TABLA CORE
if not db['CLRHMOVI'].empty and not db['CLRORDPR'].empty:
    print("🔄 Ensamblando matriz principal (CLRHMOVI + CLRORDPR)...")
    df_movi = db['CLRHMOVI']
    df_orde = db['CLRORDPR']
    
    df_core = pd.merge(
        df_movi, 
        df_orde[['ORP_OP', 'ORP_SECUEN', 'ORP_PEDIDO', 'ORP_FECPED', 'ORP_FECORC', 'ORP_FECENT', 'ORP_STOCK', 'ORP_CANPED', 'ORP_FECCIE', 'ORP_VIGENT']], 
        left_on=['MOV_OP', 'MOV_SEC'], 
        right_on=['ORP_OP', 'ORP_SECUEN'], 
        how='inner'
    )
    
    df_core['ORP_FECPED'] = pd.to_datetime(df_core['ORP_FECPED'], errors='coerce')
    df_core = df_core[
        (df_core['MOV_CLIEN'].isin(CLIENTES_TOP)) & 
        (df_core['ORP_FECPED'].dt.year >= 2023)
    ].copy()
    
    df_core['LLAVE_MAESTRA'] = df_core.apply(lambda row: unificar_llave(row['MOV_OP'], row['MOV_SEC']), axis=1)
    df_core['ORP_FECENT'] = pd.to_datetime(df_core['ORP_FECENT'], errors='coerce')
    dataframes_ml['movimientos'] = df_core
    print(f"🎯 Matriz Core ensamblada. Registros válidos: {len(df_core):,}")

# C. PREPARACIÓN DE TABLAS SECUNDARIAS
if not db['AABGENER'].empty:
    print("🔄 Preparando Ingeniería de Ciclos...")
    dataframes_ml['ciclos'] = db['AABGENER']

# Función segura para partir llaves "OP_SEC" o "OP" sin importar si son float, str o nulos
def extraer_op(val):
    s = str(val).split('.')[0].strip() # Quita decimales si los hay
    if '_' in s: return s.split('_')[0]
    return s if s != 'nan' and s != '<NA>' else '0'

def extraer_sec(val):
    s = str(val).split('.')[0].strip()
    if '_' in s: return s.split('_')[1]
    return '0'

if not db['APLRIMAQ'].empty:
    print("🔄 Preparando Incidentes de Máquinas...")
    df_maq = db['APLRIMAQ'].copy()
    if 'RMQ_OPSEC' in df_maq.columns:
        # Usamos apply en lugar de .str.split() para blindar contra tipos de datos mixtos
        df_maq['OP_TMP'] = df_maq['RMQ_OPSEC'].apply(extraer_op)
        df_maq['SEC_TMP'] = df_maq['RMQ_OPSEC'].apply(extraer_sec)
        df_maq['LLAVE_MAESTRA'] = df_maq.apply(lambda row: unificar_llave(row['OP_TMP'], row['SEC_TMP']), axis=1)
    dataframes_ml['incidentes_maquinas'] = df_maq

if not db['APLRIMAT'].empty:
    print("🔄 Preparando Incidentes de Matrices...")
    df_mat = db['APLRIMAT'].copy()
    if 'RIM_OPSEC' in df_mat.columns:
        df_mat['OP_TMP'] = df_mat['RIM_OPSEC'].apply(extraer_op)
        df_mat['SEC_TMP'] = df_mat['RIM_OPSEC'].apply(extraer_sec)
        df_mat['LLAVE_MAESTRA'] = df_mat.apply(lambda row: unificar_llave(row['OP_TMP'], row['SEC_TMP']), axis=1)
    dataframes_ml['incidentes_moldes'] = df_mat

if not db['AINCONSU'].empty:
    print("🔄 Preparando Consumos...")
    df_con = db['AINCONSU'].copy()
    df_con['LLAVE_MAESTRA'] = df_con.apply(lambda row: unificar_llave(row['CS_NUMOP'], row['CS_OPSECU']), axis=1)
    dataframes_ml['consumos'] = df_con

if not db['MERMAS'].empty:
    print("🔄 Preparando Mermas...")
    df_mer = db['MERMAS'].copy()
    df_mer['LLAVE_MAESTRA'] = df_mer.apply(lambda row: unificar_llave(row['MEROP'], row['MERSEC']), axis=1)
    dataframes_ml['mermas'] = df_mer

# ---------------------------------------------------------
# 3. CARGA (Load) - Exportar Checkpoints Limpios a CSV
# ---------------------------------------------------------
print("\n💾 Exportando DataFrames limpios a CSV físicos como punto de control...")
RUTA_SALIDA = 'C:/Estudio/UNIR/TFE/Laboratorio/data/limpios'

if not os.path.exists(RUTA_SALIDA):
    os.makedirs(RUTA_SALIDA)

for nombre_fuente, df_limpio in dataframes_ml.items():
    if not df_limpio.empty:
        ruta_archivo = f"{RUTA_SALIDA}/etl_limpio_{nombre_fuente}.csv"
        df_limpio.to_csv(ruta_archivo, index=False, sep=',', encoding='utf-8')
        print(f"  -> Guardado: etl_limpio_{nombre_fuente}.csv ({len(df_limpio):,} filas)")

print(f"\n✅ Todos los checkpoints ETL fueron guardados en: {RUTA_SALIDA}")