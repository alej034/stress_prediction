# app_estres.py - Aplicación Streamlit para Predicción de Estrés

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import joblib
from datetime import datetime
from fpdf import FPDF
import os

# Importaciones de NLP y ML
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ====================================
# FUNCIONES DE PREPROCESAMIENTO
# ====================================

class TextPreprocessor:
    #Preprocesa texto en múltiples idiomas
    
    def __init__(self, language='auto'):
        self.language = language
        try:
            self.stop_words_en = set(stopwords.words('english'))
            self.stop_words_es = set(stopwords.words('spanish'))
        except LookupError:
            # Descargar recursos si no están disponibles
            nltk.download('stopwords', quiet=True)
            nltk.download('punkt', quiet=True)
            nltk.download('punkt_tab', quiet=True)
            nltk.download('wordnet', quiet=True)
            self.stop_words_en = set(stopwords.words('english'))
            self.stop_words_es = set(stopwords.words('spanish'))
        
        if language == 'both' or language == 'auto':
            self.stop_words = self.stop_words_en.union(self.stop_words_es)
        elif language == 'spanish':
            self.stop_words = self.stop_words_es
        else:
            self.stop_words = self.stop_words_en
        
        self.lemmatizer = WordNetLemmatizer()
    
    def detect_language(self, text):
        """Detecta si el texto está en español o inglés"""
        spanish_indicators = ['el', 'la', 'los', 'las', 'un', 'una', 'de', 'que', 'y', 
                             'en', 'es', 'por', 'para', 'con', 'no', 'me', 'mi', 'muy', 'más']
        english_indicators = ['the', 'is', 'are', 'was', 'were', 'have', 'has', 'had',
                             'i', 'you', 'he', 'she', 'it', 'we', 'they', 'my', 'your']
        
        words = text.lower().split()
        spanish_count = sum(1 for w in words if w in spanish_indicators)
        english_count = sum(1 for w in words if w in english_indicators)
        
        return 'spanish' if spanish_count > english_count else 'english'
    
    def clean_text(self, text):
        """Limpia y preprocesa un texto"""
        if not isinstance(text, str):
            return ""
        
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+|@\w+|\d+', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = [self.lemmatizer.lemmatize(w) for w in word_tokenize(text) 
                  if w not in self.stop_words and len(w) > 2]
        return ' '.join(tokens)


# Transformadores sklearn (necesarios para cargar el vectorizador)
from sklearn.base import BaseEstimator, TransformerMixin

class TextSelector(BaseEstimator, TransformerMixin):
    """Selecciona columna de texto para TF-IDF"""
    def __init__(self, key='text_clean'):
        self.key = key
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X[self.key] if isinstance(X, pd.DataFrame) else X

class FeatureExtractor(BaseEstimator, TransformerMixin):
    """Extrae features adicionales del texto original"""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        features_list = []
        for texto in (X['text'] if isinstance(X, pd.DataFrame) else X):
            features = extraer_features_adicionales(texto)
            features_list.append(list(features.values()))
        return np.array(features_list)

def extraer_features_adicionales(texto):
    """Extrae características del texto para feature engineering"""
    if not isinstance(texto, str):
        texto = ""
    
    palabras = texto.split()
    num_caracteres = len(texto)
    num_palabras = len(palabras)
    
    # Contadores
    num_exclamaciones = texto.count('!')
    num_interrogaciones = texto.count('?')
    num_puntos = texto.count('.')
    num_mayusculas = sum(1 for c in texto if c.isupper())
    palabras_mayusculas = sum(1 for p in palabras if p.isupper() and len(p) > 1)
    
    # Palabras especiales
    palabras_negativas = ['no', 'not', 'never', 'nunca', 'nada', 'nothing', 'ninguno', 
                         'none', 'ni', 'neither', 'cannot', 'cant', 'wont', 'dont']
    pronombres_primera = ['i', 'me', 'my', 'mine', 'myself', 'yo', 'me', 'mi', 'mí', 'mío', 'mía']
    palabras_estres = ['stress', 'stressed', 'pressure', 'anxiety', 'anxious', 'worried', 
                      'worry', 'overwhelmed', 'panic', 'nervous', 'tense', 'frustrated',
                      'estrés', 'estresado', 'presión', 'ansiedad', 'ansioso', 'preocupado',
                      'preocupación', 'abrumado', 'pánico', 'nervioso', 'tenso', 'frustrado']
    emociones_negativas = ['sad', 'angry', 'fear', 'afraid', 'hate', 'terrible', 'awful',
                          'horrible', 'bad', 'worst', 'triste', 'enojado', 'miedo', 'odio',
                          'terrible', 'horrible', 'malo', 'peor']
    
    num_palabras_negativas = sum(1 for p in palabras if p.lower() in palabras_negativas)
    num_pronombres_primera = sum(1 for p in palabras if p.lower() in pronombres_primera)
    num_palabras_estres = sum(1 for p in palabras if p.lower() in palabras_estres)
    num_emociones_negativas = sum(1 for p in palabras if p.lower() in emociones_negativas)
    
    # Ratios
    ratio_mayusculas = num_mayusculas / num_caracteres if num_caracteres > 0 else 0
    ratio_exclamaciones = num_exclamaciones / num_palabras if num_palabras > 0 else 0
    ratio_interrogaciones = num_interrogaciones / num_palabras if num_palabras > 0 else 0
    ratio_negativas = num_palabras_negativas / num_palabras if num_palabras > 0 else 0
    ratio_pronombres = num_pronombres_primera / num_palabras if num_palabras > 0 else 0
    
    # Longitudes
    longitud_promedio_palabra = sum(len(p) for p in palabras) / num_palabras if num_palabras > 0 else 0
    num_oraciones = max(1, num_puntos + num_exclamaciones + num_interrogaciones)
    longitud_promedio_oracion = num_palabras / num_oraciones
    
    return {
        'num_caracteres': num_caracteres,
        'num_palabras': num_palabras,
        'num_oraciones': num_oraciones,
        'longitud_promedio_palabra': longitud_promedio_palabra,
        'longitud_promedio_oracion': longitud_promedio_oracion,
        'num_exclamaciones': num_exclamaciones,
        'num_interrogaciones': num_interrogaciones,
        'num_puntos_suspensivos': texto.count('...'),
        'ratio_exclamaciones': ratio_exclamaciones,
        'ratio_interrogaciones': ratio_interrogaciones,
        'num_mayusculas': num_mayusculas,
        'palabras_mayusculas': palabras_mayusculas,
        'ratio_mayusculas': ratio_mayusculas,
        'num_palabras_negativas': num_palabras_negativas,
        'num_pronombres_primera': num_pronombres_primera,
        'num_palabras_estres': num_palabras_estres,
        'num_emociones_negativas': num_emociones_negativas,
        'ratio_negativas': ratio_negativas,
        'ratio_pronombres': ratio_pronombres,
    }


def calcular_estadisticas_texto(texto):
    """Calcula estadísticas básicas del texto"""
    palabras = texto.split()
    num_caracteres = len(texto)
    num_palabras = len(palabras)
    num_oraciones = max(1, texto.count('.') + texto.count('!') + texto.count('?'))
    longitud_promedio_palabra = sum(len(p) for p in palabras) / num_palabras if num_palabras > 0 else 0
    
    return {
        'num_caracteres': num_caracteres,
        'num_palabras': num_palabras,
        'num_oraciones': num_oraciones,
        'longitud_promedio_palabra': round(longitud_promedio_palabra, 1)
    }

def obtener_palabras_importantes(texto, top_n=10):
    """Obtiene las palabras más importantes del texto"""
    palabras = texto.lower().split()
    # Filtrar palabras comunes
    palabras_filtradas = [p for p in palabras if len(p) > 3]
    # Contar frecuencias
    from collections import Counter
    contador = Counter(palabras_filtradas)
    return contador.most_common(top_n)

def predecir_estres(texto, modelo, vectorizer, preprocessor):
    """Predice el nivel de estrés de un texto"""
    # Limpiar el texto
    texto_limpio = preprocessor.clean_text(texto)
    
    # Crear DataFrame con el formato esperado
    df_input = pd.DataFrame({
        'text': [texto],
        'text_clean': [texto_limpio]
    })
    
    # Transformar con el vectorizador
    X_transformed = vectorizer.transform(df_input)
    
    # Predecir
    prediccion = modelo.predict(X_transformed)[0]
    probabilidad = modelo.predict_proba(X_transformed)[0]
    
    return {
        'prediccion': int(prediccion),
        'probabilidad_sin_estres': float(probabilidad[0]),
        'probabilidad_con_estres': float(probabilidad[1]),
        'texto_limpio': texto_limpio
    }



# ====================================
# CONFIGURACIÓN DE PÁGINA
# ====================================
st.set_page_config(
    page_title="Stressly • Detector de Estrés",
    page_icon="images.jfif",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ====================================
# ESTILOS CSS PERSONALIZADOS
# ====================================
st.markdown("""
    <style>
    /* Fondo general suave */
    .stApp {
        background: linear-gradient(135deg, #f0f4ff 0%, #e6f0ff 100%);
    }
    
    /* Títulos más elegantes */
    h1, h2, h3 {
        color: #1e3a8a !important;
        font-family: 'Segoe UI', sans-serif;
    }
    
    /* Cards con sombra y borde redondeado */
    .card {
        background: white;
        border-radius: 16px;
        padding: 1.8rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.08);
        margin-bottom: 1.5rem;
        border: 1px solid #e5e7eb;
    }
    
    /* Botón principal destacado */
    .stButton > button {
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        color: white !important;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99,102,241,0.35);
    }
    
    /* Badge de resultado */
    .badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 999px;
        font-weight: bold;
        font-size: 1.1rem;
    }
    .low-stress    { background: #d1fae5; color: #065f46; }
    .medium-stress  { background: #fef3c7; color: #92400e; }
    .high-stress    { background: #fee2e2; color: #991b1b; }
    
    /* Progress bar más bonita */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
    }
    </style>
""", unsafe_allow_html=True)

# ====================================
# FUNCIONES AUXILIARES
# ====================================

@st.cache_resource
def cargar_recursos():
    """Carga modelos y preprocesador (con caché)"""
    try:
        # Obtener directorio actual del script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Rutas absolutas a los archivos
        modelo_path = os.path.join(script_dir, 'modelo_estres.joblib')
        vectorizer_path = os.path.join(script_dir, 'vectorizer.joblib')
        metricas_path = os.path.join(script_dir, 'metricas_estres.joblib')
        muestra_path = os.path.join(script_dir, 'muestra_estres.joblib')
        stats_path = os.path.join(script_dir, 'stats_estres.joblib')
        
        # Verificar archivos esenciales
        archivos_necesarios = {
            'modelo_estres.joblib': modelo_path,
            'vectorizer.joblib': vectorizer_path,
            'metricas_estres.joblib': metricas_path,
            'muestra_estres.joblib': muestra_path,
            'stats_estres.joblib': stats_path
        }
        
        archivos_faltantes = []
        for nombre, ruta in archivos_necesarios.items():
            if not os.path.exists(ruta):
                archivos_faltantes.append(nombre)
        
        if archivos_faltantes:
            st.error(f"Archivos faltantes: {', '.join(archivos_faltantes)}")
            st.info(f"Buscando en: {script_dir}")
            st.warning("Ejecuta primero el notebook `Proyecto_Estres.ipynb` para generar estos archivos")
            return None, None, None, None, None, None, False
        
        # Cargar modelo entrenado
        modelo = joblib.load(modelo_path)
        
        # Cargar vectorizador directamente
        # IMPORTANTE: El vectorizador debe ser cargado del notebook
        import sys
        sys.modules['__main__'].TextSelector = TextSelector
        sys.modules['__main__'].FeatureExtractor = FeatureExtractor
        sys.modules['__main__'].extraer_features_adicionales = extraer_features_adicionales
        
        vectorizer = joblib.load(vectorizer_path)
        
        # Cargar métricas
        metricas_dict = joblib.load(metricas_path)
        metricas = pd.DataFrame(metricas_dict)
        
        # Cargar muestra del dataset
        muestra_dict = joblib.load(muestra_path)
        muestra = pd.DataFrame(muestra_dict)
        
        # Cargar estadísticas
        stats = joblib.load(stats_path)
        
        # Crear preprocesador
        preprocessor = TextPreprocessor(language='auto')
        
        return modelo, vectorizer, metricas, muestra, stats, preprocessor, True
        
    except Exception as e:
        st.error(f"Error al cargar recursos: {e}")
        st.info(f"Directorio de trabajo: {os.getcwd()}")
        st.info(f"Directorio del script: {os.path.dirname(os.path.abspath(__file__))}")
        import traceback
        st.code(traceback.format_exc())
        return None, None, None, None, None, None, False




def generar_pdf_reporte(metricas):
    """Genera reporte PDF con métricas del modelo"""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Reporte - Modelo de Prediccion de Estres", ln=True, align='C')
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 10, f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(5)
    
    # Mejor modelo
    mejor = metricas.sort_values('F1-Score', ascending=False).iloc[0]
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, f"Mejor Modelo: {mejor['Modelo']}", ln=True)
    pdf.set_font("Arial", size=10)
    pdf.multi_cell(0, 8, f"Accuracy: {mejor['Accuracy']:.4f}\nF1-Score: {mejor['F1-Score']:.4f}\nPrecision: {mejor['Precision']:.4f}\nRecall: {mejor['Recall']:.4f}")
    
    # Tabla de métricas
    pdf.ln(5)
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(0, 10, "Comparacion de Modelos:", ln=True)
    pdf.set_font("Arial", size=9)
    for _, row in metricas.iterrows():
        pdf.cell(0, 8, f"{row['Modelo']}: F1={row['F1-Score']:.3f}, Acc={row['Accuracy']:.3f}", ln=True)
    
    pdf.output("reporte_estres.pdf")

# ====================================
# CARGAR RECURSOS
# ====================================
modelo, vectorizer, metricas, muestra, stats, preprocessor, modelos_cargados = cargar_recursos()

# ====================================
# SIDEBAR
# ====================================
with st.sidebar:
    # Logo/Imagen (si existe)
    if os.path.exists("images.jfif"):
        st.image("images.jfif", width=120)
    st.title("Stressly")
    st.markdown("---")
    
    # Menú de navegación
    page = st.radio(
        "Explora",
        [
            "Analizar mi texto",
            "Exploración de Datos",
            "Modelos",
            "Acerca de"
        ],
        index=0
    )
    
    st.markdown("---")
    
    # Estado del modelo
    if modelos_cargados:
        st.success("✓ Modelo cargado")
        mejor = metricas.sort_values('F1-Score', ascending=False).iloc[0]
        st.metric("Mejor Modelo", mejor['Modelo'])
        st.metric("F1-Score", f"{mejor['F1-Score']:.3f}")
    else:
        st.error("⚠ Modelo no encontrado")
        st.info("Ejecuta primero el notebook: `Proyecto_Estres.ipynb`")
    
    st.markdown("---")
    st.caption("Desarrollado por Alejandro-Fredy-Franco")

# ====================================
# TÍTULO PRINCIPAL
# ====================================
st.title("Stressly")
st.markdown("**Detecta el nivel de estrés en tus palabras** — Cuídate con inteligencia artificial")
st.markdown("---")

# ====================================
# PÁGINA: ANALIZAR MI TEXTO
# ====================================
if page == "Analizar mi texto":
    
    if not modelos_cargados:
        st.error("No se pudo cargar el modelo. Ejecuta primero el notebook `Proyecto_Estres.ipynb`")
        st.stop()
    
    col_main, col_side = st.columns([3, 1.3])
    
    with col_main:
        st.subheader("¿Cómo te sientes hoy?")
        
        mensaje = st.text_area(
            "",
            height=220,
            placeholder="Escribe aquí lo que pasa por tu mente...\nEj (Español): \"No sé cómo voy a terminar todo esto a tiempo, me siento abrumado\"\nEj (English): \"I feel so overwhelmed with all this work and deadlines\"",
            label_visibility="collapsed",
            key="texto_usuario"
        )

        
        st.markdown("### Ajustes rápidos")
        col1, col2, col3 = st.columns(3)
        with col1:
            umbral = st.slider("Umbral de alerta", 0.40, 0.90, 0.65, 0.01, format="%.2f")
        with col2:
            mostrar_palabras = st.checkbox("Mostrar palabras clave", value=True)
        with col3:
            mostrar_stats = st.checkbox("Mostrar estadísticas", value=False)
    
    with col_side:
        st.subheader("Resultado")
        
        if st.button("Analizar ahora", type="primary", use_container_width=True):
            if not mensaje.strip():
                st.warning("Escribe algo para poder ayudarte")
            else:
                with st.spinner("Analizando..."):
                    # Detectar idioma
                    idioma_detectado = preprocessor.detect_language(mensaje)
                    idioma_emoji = "🇪🇸" if idioma_detectado == 'spanish' else "🇬🇧"
                    idioma_nombre = "Español" if idioma_detectado == 'spanish' else "English"
                    
                    # Predecir
                    resultado = predecir_estres(mensaje, modelo, vectorizer, preprocessor)
                    
                    prob_estres = resultado['probabilidad_con_estres']
                    prediccion = resultado['prediccion']
                    
                    # Determinar nivel basado en la predicción del modelo
                    if prediccion == 0:
                        # Sin estrés
                        if prob_estres < 0.30:
                            nivel = "Sin estrés"
                            clase = "low-stress"
                            emoji = "😊"
                        else:
                            nivel = "Estrés leve"
                            clase = "medium-stress"
                            emoji = "😐"
                    else:
                        # Con estrés
                        if prob_estres < 0.70:
                            nivel = "Estrés moderado"
                            clase = "medium-stress"
                            emoji = "😟"
                        else:
                            nivel = "Estrés alto"
                            clase = "high-stress"
                            emoji = "😰"
                    
                    # Mostrar idioma detectado
                    st.caption(f"{idioma_emoji} Idioma: {idioma_nombre}")
                    
                    # Mostrar resultado
                    st.markdown(f"""
                    <div style="text-align:center; padding:1.5rem 0;">
                        <div style="font-size:4.5rem; margin-bottom:0.5rem;">{emoji}</div>
                        <div class="badge {clase}">{nivel} estrés</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown(f"**Probabilidad estimada:** {prob_estres:.0%}")
                    st.progress(prob_estres)
                    
                    st.caption(f"Umbral de alerta: {umbral:.0%}")
                    
                    # Recomendaciones
                    with st.expander("Recomendaciones"):
                        if prob_estres >= 0.65:
                            st.info("Prueba respirar profundo 4-7-8 durante 2 minutos o dar un paseo corto.")
                        elif prob_estres >= 0.35:
                            st.warning("Considera tomar un descanso breve para recargar energías.")
                        else:
                            st.success("Estás manejando bien la situación. ¡Sigue así!")
                    
                    # Palabras clave
                    if mostrar_palabras and hasattr(modelo, 'coef_'):
                        with st.expander("Palabras clave detectadas"):
                            palabras = obtener_palabras_importantes(vectorizer, modelo, top_n=10)
                            if 'con_estres' in palabras:
                                st.markdown("**Palabras asociadas con estrés:**")
                                st.write(", ".join([w[0] for w in palabras['con_estres'][:10]]))
                    
                    # Estadísticas del texto
                    if mostrar_stats:
                        with st.expander("Estadísticas del texto"):
                            stats_texto = calcular_estadisticas_texto(mensaje)
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.metric("Palabras", stats_texto['num_palabras'])
                                st.metric("Caracteres", stats_texto['num_caracteres'])
                            with col_b:
                                st.metric("Oraciones", stats_texto['num_oraciones'])
                                st.metric("Long. promedio", f"{stats_texto['longitud_promedio_palabra']:.1f}")

# ====================================
# PÁGINA: EXPLORACIÓN DE DATOS
# ====================================
elif page == "Exploración de Datos":
    
    st.header("¿Qué nos dice la data?")
    
    if not modelos_cargados:
        st.warning("Cargando datos de ejemplo...")
        # Datos de ejemplo si no hay modelo
        df_ejemplo = pd.DataFrame({
            "Estrés": np.random.choice(["Bajo", "Moderado", "Alto"], 1000, p=[0.38, 0.34, 0.28]),
            "Confianza": np.random.beta(4, 2, 1000),
            "Longitud": np.random.lognormal(4.2, 1.0, 1000).astype(int)
        })
        muestra = df_ejemplo
    
    tab1, tab2, tab3 = st.tabs(["Distribución", "Relaciones", "Palabras"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # Distribución de etiquetas
            if modelos_cargados:
                fig, ax = plt.subplots(figsize=(8,5))
                muestra['label'].value_counts().plot(kind='bar', ax=ax, color=['#10b981', '#ef4444'])
                ax.set_title("Distribución de Estrés", fontsize=14)
                ax.set_xlabel("Etiqueta")
                ax.set_ylabel("Cantidad")
                ax.set_xticklabels(['Sin estrés', 'Con estrés'], rotation=0)
                st.pyplot(fig)
            else:
                fig, ax = plt.subplots(figsize=(8,5))
                sns.countplot(x="Estrés", data=muestra, palette="coolwarm", ax=ax)
                ax.set_title("Nivel de estrés en mensajes", fontsize=14)
                st.pyplot(fig)
        
        with col2:
            # Distribución de longitud de texto
            if modelos_cargados:
                # Calcular longitud de texto si no existe
                if 'text_length' not in muestra.columns:
                    muestra['text_length'] = muestra['text'].apply(len)
                
                fig = px.histogram(muestra, x='text_length', nbins=50,
                                 title="Distribución de Longitud de Texto",
                                 labels={'text_length': 'Longitud (caracteres)'})
                st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        if modelos_cargados:
            # Asegurar que text_length existe
            if 'text_length' not in muestra.columns:
                muestra['text_length'] = muestra['text'].apply(len)
            
            # Longitud vs Estrés
            fig = px.box(muestra, x='label', y='text_length',
                        title="Longitud de Texto vs Estrés",
                        labels={'label': 'Etiqueta', 'text_length': 'Longitud'},
                        color='label',
                        color_discrete_map={0: '#10b981', 1: '#ef4444'})
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(10,6))
            sns.scatterplot(x="Longitud", y="Confianza", hue="Estrés",
                          palette="coolwarm", size="Confianza", sizes=(20,180),
                          alpha=0.75, data=muestra, ax=ax)
            ax.set_title("¿Mensajes más largos = más estrés?", fontsize=14)
            st.pyplot(fig)
    
    with tab3:
        if modelos_cargados and os.path.exists('wordcloud_estres.png'):
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Con Estrés")
                st.image('wordcloud_estres.png')
            with col2:
                st.subheader("Sin Estrés")
                if os.path.exists('wordcloud_no_estres.png'):
                    st.image('wordcloud_no_estres.png')
        else:
            st.info("Las nubes de palabras se generarán después del entrenamiento")

# ====================================
# PÁGINA: MODELOS
# ====================================
elif page == "Modelos":
    
    st.header("Comparación de Modelos")
    
    if modelos_cargados:
        # Gráfico de barras
        fig = px.bar(metricas, x='Modelo', y='F1-Score',
                    title="Comparación de Modelos - F1-Score",
                    color='Modelo',
                    text='F1-Score')
        fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
        
        # Tabla de métricas
        st.subheader("Métricas Detalladas")
        st.dataframe(metricas, use_container_width=True)
        
        # Mejor modelo
        mejor = metricas.sort_values('F1-Score', ascending=False).iloc[0]
        st.success(f"Mejor modelo: **{mejor['Modelo']}** (F1-Score: {mejor['F1-Score']:.4f})")
        
        # Matriz de confusión
        if os.path.exists('confusion_matrix.png'):
            st.subheader("Matriz de Confusión")
            st.image('confusion_matrix.png')
        
        # Generar PDF
        if st.button("Generar Reporte PDF"):
            generar_pdf_reporte(metricas)
            with open("reporte_estres.pdf", "rb") as f:
                st.download_button("⬇Descargar Reporte", f, "reporte_estres.pdf", mime="application/pdf")
    else:
        st.warning("No hay modelos entrenados. Ejecuta `python train_model.py`")

# ====================================
# PÁGINA: ACERCA DE
# ====================================
elif page == "Acerca de":
    
    st.header("Acerca de Stressly")
    
    st.markdown("""
    **Stressly** es una aplicación web interactiva para detectar señales de estrés a partir de texto.  
    Está desarrollada como proyecto de minería de datos aplicando la metodología **KDD** sobre el dataset *Stress.csv*.
    
    ### Características
    
    - **Análisis de texto en tiempo real** con modelos de Machine Learning
    - **Múltiples modelos** comparados (Logistic Regression, Naive Bayes, Random Forest, SVM)
    - **Preprocesamiento NLP** avanzado (tokenización, lematización, TF-IDF)
    - **Visualizaciones interactivas** con Plotly y Seaborn
    - **Interfaz moderna** y fácil de usar
    
    ### Tecnologías Utilizadas
    
    - **Python** 3.10+
    - **Streamlit** - Framework web
    - **Scikit-learn** - Machine Learning
    - **NLTK** - Procesamiento de lenguaje natural
    - **Plotly** - Visualizaciones interactivas
    
    ### Metodología KDD
    
    1. **Selección de Datos** - Dataset Stress.csv (2,838 registros)
    2. **Preprocesamiento** - Limpieza y transformación de texto
    3. **Transformación** - Vectorización TF-IDF
    4. **Minería de Datos** - Entrenamiento de modelos
    5. **Evaluación** - Métricas de rendimiento
    6. **Interpretación** - Análisis de resultados
    
    ### Desarrollador
    
    **Alejandro-Fredy-Franco**  
    Proyecto de Minería de Datos - 2026
    
    ---
    
    **Nota**: Este proyecto es con fines educativos y de demostración.  
    No debe usarse como sustituto de asesoramiento médico profesional.
    """)
    
    if modelos_cargados:
        st.success("Sistema funcional")
    else:
        st.warning("Ejecuta `python train_model.py` para entrenar el modelo")
