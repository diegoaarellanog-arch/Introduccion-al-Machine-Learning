# ***************************************************************************************
# * Materia:         Analisis Electiva interdisciplinar: Introducción al Machine Learning
# * Descripcion:     Desarrollo del taller #3 planteado en clase
# * Autores:         Diego Arellano, Juan Carrillo, JeanPierre Fajardo, Marlly Rodriguez
# * Fecha:           3/27/2026
# * Institucion:     Universidad ECCI
# ***************************************************************************************

# ***********************************************
# LIBRERIAS Y CLASES
# ***********************************************
import pandas as pd # Uso de DataFrames
import numpy as np # Operaciones con Dataframes
import matplotlib.pyplot as plt # # Libreria para el uso de plots
from sklearn.preprocessing import MinMaxScaler #el uso de MinMaxScaler() para normalizar datos
from sklearn.tree import DecisionTreeClassifier # Modelo de arbol de decision
from sklearn.model_selection import train_test_split # Division del dataset de entrenamiento y testeo 
from sklearn.metrics import accuracy_score # Uso de metricas (accuracy)
from sklearn.decomposition import PCA # Uso de PCA (Analisis de Componentes Principales) para reducir a 2 componentes
from sklearn.linear_model import LinearRegression # Modelo de regresion lineal

# ***********************************************
# PROCESAMIENTO DE DATOS
# ***********************************************
# Se crean listas con datos de un motor
tiempo = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
temperatura_motor = [40, 42, 45, 47, 50, 55, 57, 60, 63, 65]
vibracion = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.47, 0.5, 0.55, 0.6]

# Se crea un dataframe agrupando las listas previamente definidas
df_motor = pd.DataFrame({ 
    'Tiempo': tiempo,
    'Temperatura Motor': temperatura_motor,
    'Vibracion': vibracion
})

# Se agrega una columna extra al df con el estado del motor
df_motor['Estado'] = np.where(df_motor['Temperatura Motor'] < 55, 'Normal', 'Alerta')

# Se agrega una columna extra al df con la corriente del motor
df_motor['Corriente'] = [5.1, 5.3, 5.2, 6.0, 6.5, 7.0, 7.2, 8.0, 8.5, 9.0]

# Se inicializa un escalar para normalizar datos
escalar = MinMaxScaler()

# Se normaliza de 0 a 1 las columnas de temperatura y corriente, se guardan los resultados en nuevas columnas del df
df_motor[['Norm_I', 'Norm_T']] = escalar.fit_transform(df_motor[['Corriente', 'Temperatura Motor']])

# Se preparan los datos de  entrenamiento (asegurando repetibilidad)
X, y = df_motor[['Norm_I', 'Norm_T']], df_motor['Estado'] # X = [I, T], y = Estado
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) # Division del dataset

# Se agrega una columna extra al df con valores de ruido en el motor
df_motor['Ruido'] = [10, 12, 11, 14, 15, 18, 19, 20, 22, 23]

# El tiempo debe ser una matriz (X) y la temperatura un vector (y)
X_reg = np.array(tiempo).reshape(-1, 1)
y_reg = np.array(temperatura_motor)

# ***********************************************
# REDUCCION DE DIMENSIONES
# ***********************************************
# Seleccionamos las 4 variables originales
X_pca = df_motor[['Corriente', 'Temperatura Motor', 'Vibracion', 'Ruido']]

# Se normalizan los datos antes de PCA para que todas las unidades pesen igual
escalar_pca = MinMaxScaler()
X_scaled = escalar_pca.fit_transform(X_pca)

# Se inicializa PCA para 2 componentes
pca = PCA(n_components=2)
componentes_principales = pca.fit_transform(X_scaled)

# Creamos un nuevo DataFrame con los resultados del PCA
df_pca = pd.DataFrame(data = componentes_principales, columns = ['PC1', 'PC2'])
df_pca['Estado'] = df_motor['Estado'] # Para colorear la gráfica

# ***********************************************
# ENTRENAMIENTO DE MODELOS 
# ***********************************************
# Se crea una instancia del modelo arbol de decisiones
modelo = DecisionTreeClassifier()

# Entrenar (fit) el modelo con datos de entrenamiento
modelo.fit(X_train, y_train)

# Predecir (predict) resultados con datos nuevos
y_pred = modelo.predict(X_test)

# Evaluar el rendimiento usando metricas
print("Exactitud", accuracy_score(y_test, y_pred))

# Se crea una instancia del modelo regresion lineal
modelo_reg = LinearRegression()

# Entrenar (fit) el modelo con datos de entrenamiento
modelo_reg.fit(X_reg, y_reg)

# Ecuacion de la recta: y = mx + b
m = modelo_reg.coef_[0]
b = modelo_reg.intercept_

# ***********************************************
# IMPRESION DE RESULTADOS
# ***********************************************
# Construccion de grafica Tiempo vs. Temperatura
plt.plot(tiempo, temperatura_motor)
plt.title('Tiempo vs. Temperatura')
plt.xlabel('Tiempo')
plt.ylabel('Temperatura')
plt.show()

# Construccion de grafica Tiempo vs. Vibracion
plt.plot(tiempo, vibracion)
plt.title('Tiempo vs. Vibracion')
plt.xlabel('Tiempo')
plt.ylabel('Vibracion')
plt.show()

# Graficar los resultados
plt.figure(figsize=(8,6))
colores = {'Normal': 'green', 'Alerta': 'red'}

for estado, color in colores.items():
    indices = df_pca['Estado'] == estado
    plt.scatter(df_pca.loc[indices, 'PC1'], 
                df_pca.loc[indices, 'PC2'], 
                c = color, label = estado, s = 50)

plt.title('PCA del Motor: Reducción de 4D a 2D')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.legend()
plt.grid(True)
plt.show()

print(f"Ecuación: y = {m:.2f}x + {b:.2f}")

# Gráfica
plt.scatter(X_reg, y_reg, color='blue', label='Datos reales')
plt.plot(X_reg, modelo_reg.predict(X_reg), color='red', label='Línea de tendencia')
plt.title('Regresión Lineal: Tiempo vs Temperatura')
plt.xlabel('Tiempo')
plt.ylabel('Temperatura')
plt.legend()
plt.show()