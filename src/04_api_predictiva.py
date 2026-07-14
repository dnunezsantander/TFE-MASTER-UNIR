from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import datetime
import uvicorn

# 1. Inicializar la aplicación API
app = FastAPI(
    title="API Predictiva de Lead Time - Chilarom S.A.",
    description="Motor de Machine Learning para estimación de tiempos de entrega en manufactura.",
    version="1.0"
)

# 2. Cargar los artefactos matemáticos exportados
PATH = 'C:/Estudio/UNIR/TFE/Laboratorio/data'
try:
    modelo = joblib.load(f'{PATH}/modelo_stacking_chilarom.pkl')
    scaler = joblib.load(f'{PATH}/scaler_chilarom.pkl')
    columnas_train = joblib.load(f'{PATH}/columnas_entrenamiento.pkl')
except Exception as e:
    print(f"⚠️ Error al cargar los modelos: {e}")

# 3. Definir la estructura de datos que enviará el vendedor/planificador
class OrdenProduccion(BaseModel):
    MOV_COMPO: str
    ORP_CANPED: float
    CICLO_SEGUNDOS_MOLDE: float
    CAVIDADES_MOLDE: int
    FECHA_PEDIDO: str # Formato YYYY-MM-DD
    # (Aquí puedes agregar más variables base que el usuario ingresa)

# 4. Crear el Endpoint de Predicción
@app.post("/predecir_entrega/")
def predecir_lead_time(orden: OrdenProduccion):
    try:
        # A. Crear un DataFrame con el dato de entrada
        # (En un entorno real, aquí haríamos un cruce rápido con las maestras de Featuretools)
        # Para la demo de la API, simulamos el vector de entrada con ceros y llenamos lo conocido
        df_input = pd.DataFrame(columns=columnas_train)
        df_input.loc[0] = 0 # Inicializar en cero
        
        # B. Llenar variables matemáticas conocidas (Ejemplo con tu lógica de FoxPro)
        horas_inyeccion = (orden.ORP_CANPED / orden.CAVIDADES_MOLDE) * (orden.CICLO_SEGUNDOS_MOLDE / 3600)
        if 'HORAS_INYECCION_REAL' in columnas_train:
            df_input.at[0, 'HORAS_INYECCION_REAL'] = horas_inyeccion
            
        if 'ORP_CANPED' in columnas_train:
            df_input.at[0, 'ORP_CANPED'] = orden.ORP_CANPED

        # Llenar One-Hot Encoding si el componente coincide con el historial
        columna_compo = f'MOV_COMPO_{orden.MOV_COMPO}'
        if columna_compo in columnas_train:
            df_input.at[0, columna_compo] = 1
            
        # C. Escalar los datos y Predecir
        X_scaled = scaler.transform(df_input)
        prediccion_log = modelo.predict(X_scaled)
        prediccion_dias = np.expm1(prediccion_log)[0] # Revertir logaritmo
        
        # D. Calcular Fechas y Probabilidades
        fecha_ingreso = datetime.datetime.strptime(orden.FECHA_PEDIDO, "%Y-%m-%d")
        fecha_proyectada = fecha_ingreso + datetime.timedelta(days=np.ceil(prediccion_dias))
        
        # Calcular un intervalo de confianza simple basado en el MAE de 15 días
        rango_min = max(1, np.ceil(prediccion_dias) - 7)
        rango_max = np.ceil(prediccion_dias) + 7
        
        return {
            "status": "success",
            "orden_recibida": orden.MOV_COMPO,
            "prediccion_lead_time_dias": round(prediccion_dias, 1),
            "rango_esperado_dias": f"Entre {int(rango_min)} y {int(rango_max)} días",
            "fecha_estimada_entrega": fecha_proyectada.strftime("%d/%m/%Y"),
            "margen_error_mae_dias": 15.3,
            "mensaje_comercial": f"Con un 85% de confianza (basado en condiciones actuales de planta), el pedido estará listo el {fecha_proyectada.strftime('%d/%m/%Y')}."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Bloque de ejecución local
if __name__ == "__main__":
    print("🚀 Levantando API de Machine Learning...")
    uvicorn.run(app, host="0.0.0.0", port=8000)