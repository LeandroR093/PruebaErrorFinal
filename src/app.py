import streamlit as st
import pandas as pd
import pickle
import json

st.set_page_config(page_title="Predicción de Mercado AI", page_icon="📈", layout="centered")

# --- CARGAR MODELO Y DICCIONARIO ---
@st.cache_resource
def cargar_archivos():
    # Cargamos el modelo
    with open('models/modelo_financiero_prueba_xgb.pkl', 'rb') as archivo_modelo:
        modelo = pickle.load(archivo_modelo)
    
    # Cargamos el diccionario de 500 empresas
    with open('src/diccionario_tickers.json', 'r') as archivo_json:
        diccionario = json.load(archivo_json)
        
    return modelo, diccionario

modelo, diccionario_tickers = cargar_archivos()

st.title("📈 Oráculo Financiero AI")
st.markdown("Ingresa los indicadores técnicos para predecir si la acción cerrará al alza o a la baja.")
st.divider()

# --- FORMULARIO ---
with st.sidebar.form(key='formulario_datos'):
    st.header("⚙️ Indicadores de Hoy")
    
    # 🌟 AHORA TIENES LAS 500 EMPRESAS REALES 🌟
    empresa_seleccionada = st.selectbox("Selecciona la Empresa", options=list(diccionario_tickers.keys()))
    
    # Python busca automáticamente el número secreto de la empresa elegida
    ticker_encoded = diccionario_tickers[empresa_seleccionada]
    
    st.markdown("---")
    # Dejamos los parámetros principales
    rsi = st.slider("RSI (Índice de Fuerza)", min_value=0.0, max_value=100.0, value=50.0, help=">70 Sobrecomprado | <30 Sobrevendido")
    macd_hist = st.number_input("MACD Histogram", value=0.0)
    macd_line = st.number_input("MACD Line", value=0.0)
    macd_signal = st.number_input("MACD Signal", value=0.0)
    volume = st.number_input("Volumen Diario", value=1000000)
    z_score = st.slider("Z-Score (Desviación)", min_value=-4.0, max_value=4.0, value=0.0)
    
    # Los que son menos intuitivos los dejamos como variables ocultas para simplificar la vista
    # (El modelo los necesita, pero no agobiamos al usuario)
    vol_ratio = 1.0 
    pct_from_high = -0.05
    momentum = 0.0

    boton_analizar = st.form_submit_button(label='🔮 Analizar Mercado')

st.subheader(f"Resultado para {empresa_seleccionada}")

if boton_analizar:
    datos_entrada = pd.DataFrame([{
        'Volume': volume, 'Std_20': 2.0, 'MACD_Line': macd_line, 'MACD_Signal': macd_signal,
        'MACD_Hist': macd_hist, 'RSI_14': rsi, 'Momentum_10': momentum, 'Vol_SMA_20': volume,
        'Vol_Ratio': vol_ratio, 'Vol_Change': 0.0, 'High_Low_Spread': 1.5, 'Z_Score_20': z_score,
        'Above_SMA200': 1, 'Pct_From_High_50': pct_from_high, 'Ticker_Encoded': ticker_encoded
    }])
    
    prediccion = modelo.predict(datos_entrada)[0]
    probabilidad = modelo.predict_proba(datos_entrada)[0]
    
    if prediccion == 1:
        st.success(f"**¡DÍA POSITIVO ESPERADO! 🟢**")
        st.write(f"Confianza del modelo: **{probabilidad[1]*100:.2f}%**")
        st.balloons()
    else:
        st.error(f"**DÍA NEGATIVO ESPERADO 🔴**")
        st.write(f"Confianza del modelo: **{probabilidad[0]*100:.2f}%**")