# 🧠 Proyecto de Detección de Estrés con Machine Learning

Proyecto de análisis y predicción de estrés en textos utilizando técnicas de Procesamiento de Lenguaje Natural (NLP) y Machine Learning, siguiendo la metodología KDD (Knowledge Discovery in Databases).

---

## 📋 Descripción

Este proyecto implementa un sistema completo de detección de estrés en textos escritos en español e inglés. Utiliza técnicas avanzadas de NLP para preprocesar y analizar texto, y entrena múltiples modelos de machine learning para clasificar textos según indiquen presencia o ausencia de estrés.

### Características Principales

- ✅ **Preprocesamiento avanzado de texto** (tokenización, lematización, limpieza)
- ✅ **Detección automática de idioma** (español/inglés)
- ✅ **Extracción de 20 features lingüísticas** adicionales
- ✅ **Vectorización TF-IDF** con n-gramas
- ✅ **Entrenamiento de 4 modelos** de ML
- ✅ **Aplicación web interactiva** con Streamlit
- ✅ **Metodología KDD completa** (5 fases)

---

## 🗂️ Estructura del Proyecto

```
Proyecto_estress/
│
├── Proyecto_Estres.ipynb          # ⭐ Notebook principal (todas las fases KDD)
├── app_estres.py                  # ⭐ Aplicación Streamlit
├── README.md                      # ⭐ Este archivo
│
├── codigo_completo_notebook.py    # Código completo para copiar al notebook
│
├── Stress.csv                     # Dataset original
│
├── modelo_estres.joblib           # Modelo entrenado (generado)
├── vectorizer.joblib              # Pipeline de vectorización (generado)
├── metricas_estres.joblib         # Métricas de modelos (generado)
├── muestra_estres.joblib          # Muestra del dataset (generado)
├── stats_estres.joblib            # Estadísticas (generado)
│
└── *.png                          # Visualizaciones (generadas)
```

---

## 🚀 Instalación y Configuración

### Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)

### Instalación de Dependencias

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk streamlit joblib plotly
```

### Descargar Recursos de NLTK

Los recursos de NLTK se descargan automáticamente al ejecutar el notebook, pero también puedes descargarlos manualmente:

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

---

## 📊 Uso del Proyecto

### Opción 1: Ejecutar el Notebook Completo

1. **Abre el notebook** en Jupyter o Google Colab:

   ```bash
   jupyter notebook Proyecto_Estres.ipynb
   ```

2. **Copia el código** de `codigo_completo_notebook.py` al notebook:
   - El archivo contiene todas las celdas organizadas por fases KDD
   - Copia cada sección en una celda nueva del notebook
   - Las celdas ya están comentadas y organizadas

3. **Ejecuta todas las celdas** en orden:
   - Fase 1: Selección de Datos
   - Fase 2: Preprocesamiento
   - Fase 3: Transformación
   - Fase 4: Minería de Datos (Entrenamiento)
   - Fase 5: Interpretación y Evaluación

4. **Archivos generados**:
   - `modelo_estres.joblib` - Mejor modelo entrenado
   - `vectorizer.joblib` - Pipeline de vectorización
   - `metricas_estres.joblib` - Métricas de todos los modelos
   - `muestra_estres.joblib` - Muestra del dataset
   - `stats_estres.joblib` - Estadísticas del proyecto
   - Varios archivos `.png` con visualizaciones

### Opción 2: Usar la Aplicación Streamlit

Una vez que hayas ejecutado el notebook y generado los archivos `.joblib`:

```bash
streamlit run app_estres.py
```

La aplicación se abrirá en tu navegador en `http://localhost:8501`

---

## 🔬 Metodología KDD

El proyecto sigue las 5 fases de la metodología KDD:

### Fase 1: Selección de Datos

- Carga del dataset `Stress.csv` (2,838 registros)
- Exploración inicial de variables
- Análisis de distribución de clases

### Fase 2: Preprocesamiento

- Limpieza de texto (URLs, menciones, números, puntuación)
- Tokenización y lematización
- Detección automática de idioma
- Eliminación de stopwords
- Eliminación de duplicados y valores nulos

### Fase 3: Transformación

- División train/test (80/20)
- Vectorización TF-IDF (hasta 5,000 features)
- Extracción de 20 features lingüísticas adicionales
- Normalización de features

### Fase 4: Minería de Datos

- Entrenamiento de 4 modelos:
  - Logistic Regression
  - Naive Bayes
  - Random Forest
  - Support Vector Machine (SVM)
- Evaluación con múltiples métricas
- Selección del mejor modelo basado en F1-Score

### Fase 5: Interpretación y Evaluación

- Matriz de confusión
- Reporte de clasificación
- Visualizaciones comparativas
- Pruebas con ejemplos reales

---

## 📈 Modelos y Métricas

### Modelos Entrenados

| Modelo                  | Descripción                                      |
| ----------------------- | ------------------------------------------------ |
| **Logistic Regression** | Modelo lineal rápido y eficiente                 |
| **Naive Bayes**         | Modelo probabilístico, excelente para texto      |
| **Random Forest**       | Ensemble de árboles de decisión                  |
| **SVM**                 | Máquina de vectores de soporte con kernel lineal |

### Métricas de Evaluación

- **Accuracy**: Precisión general del modelo
- **Precision**: Proporción de predicciones positivas correctas
- **Recall**: Proporción de casos positivos detectados
- **F1-Score**: Media armónica de precision y recall (métrica principal)

---

## 🎯 Features Extraídas

El sistema extrae **20 características lingüísticas** de cada texto:

### Características Básicas (5)

- Número de caracteres
- Número de palabras
- Número de oraciones
- Longitud promedio de palabra
- Longitud promedio de oración

### Características de Puntuación (5)

- Número de exclamaciones
- Número de interrogaciones
- Número de puntos suspensivos
- Ratio de exclamaciones
- Ratio de interrogaciones

### Características de Capitalización (3)

- Número de mayúsculas
- Palabras en mayúsculas
- Ratio de mayúsculas

### Características Lingüísticas (7)

- Número de palabras negativas
- Número de pronombres en primera persona
- Número de palabras relacionadas con estrés
- Número de emociones negativas
- Ratio de palabras negativas
- Ratio de pronombres

---

## 💻 Aplicación Streamlit

La aplicación web incluye:

### 🏠 Página Principal

- Predicción de estrés en tiempo real
- Análisis de confianza de la predicción
- Recomendaciones personalizadas

### 📊 Exploración de Datos

- Visualización del dataset
- Estadísticas descriptivas
- Distribución de clases
- Ejemplos de textos

### ℹ️ Acerca del Proyecto

- Información del modelo
- Métricas de rendimiento
- Documentación técnica

---

## 🛠️ Tecnologías Utilizadas

### Procesamiento de Datos

- **Pandas**: Manipulación de datos
- **NumPy**: Operaciones numéricas

### NLP y Machine Learning

- **NLTK**: Procesamiento de lenguaje natural
- **Scikit-learn**: Modelos de ML y pipelines
- **Joblib**: Serialización de modelos

### Visualización

- **Matplotlib**: Gráficos estáticos
- **Seaborn**: Visualizaciones estadísticas
- **Plotly**: Gráficos interactivos

### Aplicación Web

- **Streamlit**: Framework de aplicaciones web

---

## 📝 Ejemplo de Uso

### En el Notebook

```python
# Predecir estrés en un texto
texto = "Me siento muy estresado con todo este trabajo"
resultado = predecir_estres(texto)

print(f"Predicción: {resultado['prediccion']}")
print(f"Confianza: {resultado['probabilidad']:.2%}")
```

### En Streamlit

1. Abre la aplicación
2. Escribe un texto en el área de entrada
3. Haz clic en "Analizar"
4. Obtén la predicción y recomendaciones

---

## 📚 Dataset

**Nombre**: Stress.csv  
**Registros**: 2,838  
**Variables**:

- `subreddit`: Comunidad de origen
- `post_id`: ID único de la publicación
- `sentence_range`: Rango de frases
- `text`: Contenido textual
- `label`: Etiqueta (0 = Sin estrés, 1 = Con estrés)
- `confidence`: Nivel de confianza
- `social_timestamp`: Marca de tiempo

---

## 🎓 Autor

Proyecto desarrollado como parte de un curso de Minería de Datos, aplicando la metodología KDD para análisis de texto y detección de estrés.

---

## 📄 Licencia

Este proyecto es de código abierto y está disponible para fines educativos.

---

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:

1. Haz un fork del proyecto
2. Crea una rama para tu feature (`git checkout -b feature/nueva-funcionalidad`)
3. Commit tus cambios (`git commit -m 'Agregar nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Abre un Pull Request

---

## 📞 Soporte

Si tienes preguntas o encuentras algún problema:

1. Revisa la documentación en este README
2. Consulta los comentarios en el código del notebook
3. Revisa los archivos de guía en la carpeta del proyecto

---

## ✨ Características Futuras

- [ ] Soporte para más idiomas
- [ ] Análisis de sentimientos adicional
- [ ] API REST para predicciones
- [ ] Dashboard de monitoreo
- [ ] Integración con redes sociales

---

**¡Gracias por usar este proyecto!** 🚀
