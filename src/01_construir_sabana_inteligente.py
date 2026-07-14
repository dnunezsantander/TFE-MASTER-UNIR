"""
CONSTRUCCIÓN DE SÁBANA INTELIGENTE RESTRUCTURADA V4.0 (PURE PANDAS) - CHILAROM S.A.
===================================================================
- BYPASS ABSOLUTO DE FEATURETOOLS: DFS matemático replicado en Pandas nativo.
- Inmune al bug de Copy-on-Write (CoW) de Pandas 3.0.
- Ejecución en milisegundos y eficiencia de RAM al 100%.
"""

import pandas as pd
import numpy as np
import csv
import warnings
import re
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings('ignore')

# ==========================================
# 0. CONFIGURACIÓN
# ==========================================
PATH = 'C:/Estudio/UNIR/TFE/Laboratorio/data'

FILE_MOVIMIENTOS = f'{PATH}/limpios/etl_limpio_movimientos.csv'
FILE_CICLOS = f'{PATH}/limpios/etl_limpio_ciclos.csv'
FILE_MERMAS = f'{PATH}/limpios/etl_limpio_mermas.csv'
FILE_CONSUMOS = f'{PATH}/202606_QUERY_CONSUMO_INSUMO.CSV'

# ==========================================
# 1. EXTRACCIÓN DE DATOS (ETL)
# ==========================================

def extraer_movimientos():
    print("📂 Extrayendo movimientos desde checkpoint limpio...")
    df = pd.read_csv(FILE_MOVIMIENTOS, sep=',', encoding='utf-8', on_bad_lines='skip', low_memory=False)
    
    df['OPSEC'] = df['LLAVE_MAESTRA'].astype(str).str.replace('.0', '', regex=False).str.strip()
    df['ID_LINEA_OP'] = df['OPSEC']
    
    limite_inferior = pd.to_datetime('2000-01-01')
    limite_superior = pd.to_datetime('2050-12-31')
    
    cols_fecha = ['ORP_FECPED', 'ORP_FECENT', 'MOV_FECPRD']
    for col in cols_fecha:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            df.loc[(df[col] < limite_inferior) | (df[col] > limite_superior), col] = pd.NaT
            
    df['TIMESTAMP_LECTURA'] = pd.to_datetime(df['MOV_FECPRD'].dt.strftime('%Y-%m-%d') + ' ' + df['MOV_HORPRD'].astype(str).str.strip(), errors='coerce')
    df.loc[(df['TIMESTAMP_LECTURA'] < limite_inferior) | (df['TIMESTAMP_LECTURA'] > limite_superior), 'TIMESTAMP_LECTURA'] = pd.NaT
    
    df = df.dropna(subset=['ORP_FECPED'])
    df = df.sort_values(by=['ID_LINEA_OP', 'TIMESTAMP_LECTURA'])
    df_target = df.groupby('ID_LINEA_OP').tail(1).reset_index(drop=True)
    
    df_target['LT_REAL_DIAS'] = (df_target['TIMESTAMP_LECTURA'] - df_target['ORP_FECPED']).dt.total_seconds() / (24 * 3600)
    df_target['CLIENTE_ID'] = df_target['MOV_COMPO'].astype(str).str[:3]
    df_target['COMPONENTE_ID'] = df_target['MOV_COMPO'].astype(str).str.strip()
    df_target['CUMPLIDO'] = (df_target['TIMESTAMP_LECTURA'] <= df_target['ORP_FECENT']).astype(int)
    
    print(f"   ✅ Movimientos listos: {len(df_target)} registros base.")
    return df_target

def extraer_consumos():
    print("📂 Extrayendo consumos desde SQL Legacy y unificando a OPSEC...")
    df = pd.read_csv(FILE_CONSUMOS, sep=',', encoding='latin-1', quoting=csv.QUOTE_NONE, on_bad_lines='skip')
    df.columns = df.columns.str.replace('"', '').str.strip().str.upper()
    
    def unificar_llave(op, sec):
        op_str = re.sub(r'\D', '', str(op))
        sec_str = re.sub(r'\D', '', str(sec))
        op_int = int(op_str) if op_str else 0
        sec_int = int(sec_str) if sec_str else 0
        return str(int(f"{op_int}{sec_int:02d}"))
        
    df['OPSEC'] = df.apply(lambda row: unificar_llave(row.get('CS_NUMOP',''), row.get('CS_OPSECU','')), axis=1)
    
    def clasificando_rol(row):
        familia = str(row.get('FAMILIA', ''))
        giro = str(row.get('GIRO', ''))
        if 'RESINAS' in familia or 'RESINA' in giro:
            return 'RESINA_BASE'
        elif 'MASTER' in str(row.get('SUBFAMI', '')) or 'MASTERBATCH' in giro:
            return 'MASTERBATCH_COLOR'
        return 'OTRO_ADITIVO'
    
    df['ROL_QUIMICO'] = df.apply(clasificando_rol, axis=1)
    df_pivot = df[df['ROL_QUIMICO'] != 'OTRO_ADITIVO'].pivot_table(
        index='OPSEC', columns='ROL_QUIMICO', values='INS_CODLIB', aggfunc='first'
    ).reset_index()
    return df_pivot

def extraer_ciclos():
    print("📂 Extrayendo especificaciones técnicas de ciclos...")
    df = pd.read_csv(FILE_CICLOS, sep=',', encoding='utf-8', on_bad_lines='skip')
    df['GEN_COMPO'] = df['GEN_COMPO'].astype(str).str.strip()
    df['MOLDE_ID'] = df['GEN_NUMMAT'].astype(str).str.strip()
    df['GEN_FECHA'] = pd.to_datetime(df['GEN_FECHA'], errors='coerce')
    df = df.sort_values(by=['GEN_COMPO', 'GEN_FECHA']).drop_duplicates(subset=['GEN_COMPO'], keep='last')
    df['CICLO'] = pd.to_numeric(df['CICLO'], errors='coerce').fillna(df['CICLO'].median())
    df['CAVIDAD'] = pd.to_numeric(df['CAVIDAD'], errors='coerce').replace(0, 1).fillna(1)
    return df[['GEN_COMPO', 'MOLDE_ID', 'CICLO', 'CAVIDAD']]

def extraer_mermas():
    print("📂 Extrayendo mermas y unificando a OPSEC...")
    df = pd.read_csv(FILE_MERMAS, sep=',', encoding='utf-8', on_bad_lines='skip')
    df['OPSEC'] = df['LLAVE_MAESTRA'].astype(str).str.replace('.0', '', regex=False).str.strip()
    df['MERKG'] = pd.to_numeric(df['MERKG'], errors='coerce').fillna(0)
    return df.groupby('OPSEC')['MERKG'].sum().reset_index().rename(columns={'MERKG': 'TOTAL_MERMA_KG'})

# ==========================================
# 2. PURE PANDAS FEATURE ENGINEERING (DFS)
# ==========================================

def generar_features_automatizados(df_movimientos, df_consumos, df_ciclos, df_mermas):
    print("\n" + "="*70)
    print("🚀 INICIANDO INGENIERÍA DE VARIABLES (DFS NATIVO EN PANDAS)")
    print("="*70)
    
    df_ops = df_movimientos.copy()
    
    # Cruces Relacionales exactos
    df_ops['OPSEC'] = df_ops['OPSEC'].astype(str).str.replace('.0', '', regex=False).str.strip()
    df_ops['MOV_COMPO'] = df_ops['MOV_COMPO'].astype(str).str.replace('.0', '', regex=False).str.strip()
    
    df_ops = pd.merge(df_ops, df_mermas, on='OPSEC', how='left')
    df_ops['TOTAL_MERMA_KG'] = df_ops['TOTAL_MERMA_KG'].fillna(0)
    
    df_ops = pd.merge(df_ops, df_consumos, on='OPSEC', how='left')
    df_ops = pd.merge(df_ops, df_ciclos, left_on='MOV_COMPO', right_on='GEN_COMPO', how='left')
    
    # Variables derivadas
    df_ops['EMBALAJE_CONCAT'] = df_ops['OPSEC'] + ' ' + df_ops['MOV_EMBA1'].astype(str) + '/' + df_ops['MOV_EMBA2'].astype(str)
    df_ops['COMP_TIPO_ID'] = df_ops['MOV_COMPO'].str[:1]
    df_ops['COMP_MOLDE_BASE_ID'] = df_ops['MOV_COMPO'].str[1:6]
    df_ops['CLIENTE_ID'] = df_ops['MOV_COMPO'].str[6:9]
    df_ops['COLOR_ID'] = df_ops['MOV_COMPO'].str[9:12]
    df_ops['PROCESO_ID'] = df_ops['MOV_COMPO'].str[12:13]
    df_ops['MOLDE_ID'] = df_ops['COMP_MOLDE_BASE_ID'].fillna('DESCONOCIDO')
    
    df_ops['HORAS_INYECCION_REAL'] = (df_ops['ORP_CANPED'] / df_ops['CAVIDAD']) * (df_ops['CICLO'] / 3600)
    df_ops['TIEMPO_TEORICO_DIAS'] = df_ops['HORAS_INYECCION_REAL'] / 24
    
    # Limpieza
    df_ops['ORP_FECPED'] = pd.to_datetime(df_ops['ORP_FECPED'], errors='coerce')
    df_ops = df_ops.dropna(subset=['ID_LINEA_OP', 'ORP_FECPED']).drop_duplicates(subset=['ID_LINEA_OP'])
    
    # ------------------------------------------------------------------
    # REPLICANDO FEATURETOOLS (DFS) CON PANDAS GROUPBY
    # ------------------------------------------------------------------
    print("⚙️ Generando variables temporales (mes, día de la semana)...")
    df_ops['ORP_FECPED_MONTH'] = df_ops['ORP_FECPED'].dt.month
    df_ops['ORP_FECPED_WEEKDAY'] = df_ops['ORP_FECPED'].dt.weekday

    cols_numericas = ['ORP_CANPED', 'CAVIDAD', 'CICLO', 'HORAS_INYECCION_REAL', 'TIEMPO_TEORICO_DIAS', 'LT_REAL_DIAS', 'CUMPLIDO', 'TOTAL_MERMA_KG']
    
    agrupadores = {
        'CLIENTE_ID': 'CLIENTE',
        'MOV_COMPO': 'COMPONENTE',
        'MOLDE_ID': 'MOLDE'
    }

    print("⚙️ Extrayendo patrones ocultos (mean, std, median, count) por entidades de negocio...")
    df_features = df_ops.copy()

    for col_grupo, prefijo in agrupadores.items():
        agregaciones = df_ops.groupby(col_grupo)[cols_numericas].agg(['mean', 'std', 'median', 'count'])
        # Aplanar nombres para que queden como: MEAN_CLIENTE_CUMPLIDO
        agregaciones.columns = [f"{c[1].upper()}_{prefijo}_{c[0]}" for c in agregaciones.columns]
        agregaciones = agregaciones.reset_index()
        df_features = pd.merge(df_features, agregaciones, on=col_grupo, how='left')

    df_features = df_features.sort_values(by='ORP_FECPED').reset_index(drop=True)
    
    print(f"   ✅ DFS replicado matemáticamente de manera exitosa: {df_features.shape[1]} columnas generadas.")
    return df_features

# ==========================================
# 3. CÁLCULO DE PESOS
# ==========================================

def inyectar_pesos_negocio(df_sabana):
    print("⚖️ Calculando scores de rendimiento del negocio...")
    comp_cumplimiento = [c for c in df_sabana.columns if 'MEAN' in c and 'CUMPLIDO' in c]
    comp_std = [c for c in df_sabana.columns if 'STD' in c and 'LT_REAL_DIAS' in c]
    comp_count = [c for c in df_sabana.columns if 'COUNT' in c and 'LT_REAL_DIAS' in c]
    comp_mean = [c for c in df_sabana.columns if 'MEAN' in c and 'LT_REAL_DIAS' in c]
    
    if comp_cumplimiento and comp_std and comp_count and comp_mean:
        scaler = MinMaxScaler()
        c_cumpl = df_sabana[comp_cumplimiento[0]].fillna(0.5)
        c_std = 1 - scaler.fit_transform(df_sabana[[comp_std[0]]].fillna(df_sabana[comp_std[0]].max() or 1))
        c_count = scaler.fit_transform(df_sabana[[comp_count[0]]].fillna(1))
        c_mean = 1 - scaler.fit_transform(df_sabana[[comp_mean[0]]].fillna(df_sabana[comp_mean[0]].max() or 1))
        df_sabana['PESO_COMPONENTE'] = (c_cumpl * 0.35 + c_std.ravel() * 0.25 + c_count.ravel() * 0.20 + c_mean.ravel() * 0.20)
    else:
        df_sabana['PESO_COMPONENTE'] = 0.5
        
    return df_sabana

if __name__ == "__main__":
    print("=" * 70)
    print("   CONSTRUCCIÓN DE SÁBANA AUTOMATIZADA V4.0 (PANDAS NATIVE)")
    print("=" * 70)
    
    df_movimientos = extraer_movimientos()
    df_consumos = extraer_consumos()
    df_ciclos = extraer_ciclos()
    df_mermas = extraer_mermas()
    
    df_sabana_ft = generar_features_automatizados(df_movimientos, df_consumos, df_ciclos, df_mermas)
    df_sabana_ft = inyectar_pesos_negocio(df_sabana_ft)
    
    print("\n🧼 Aplicando formateo numérico para exportación...")
    df_final = df_sabana_ft.copy()
    
    columnas_flotantes = df_final.select_dtypes(include=['float64', 'float32']).columns.tolist()
    for col in columnas_flotantes:
        df_final[col] = df_final[col].apply(lambda x: f"{x:.6f}".replace('.', ',') if pd.notna(x) else "")
    
    ruta_salida = f'{PATH}/03_matriz_modelado_final.csv'
    df_final.to_csv(ruta_salida, index=False, sep=';', encoding='latin-1')
    
    print(f"\n✅ Matriz Final generada exitosamente.")
    print(f"📊 Dimensiones finales listas para Machine Learning: {df_final.shape[0]} registros x {df_final.shape[1]} columnas.")
    print("=" * 70)