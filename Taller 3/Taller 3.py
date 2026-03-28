# ***************************************************************************************
# * Materia:         Analisis Electiva interdisciplinar: Introducción al Machine Learning
# * Descripcion:     Desarrollo del taller #3 planteado en clase
# * Autores:         Diego Arellano, Juan Carrillo, JeanPierre Fajardo, Marlly Rodriguez
# * Fecha:           3/27/2026
# * Institucion:     Universidad ECCI
# ***************************************************************************************

# Se crean listas con datos de un motor
tiempo = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
temperatura_motor = [40, 42, 45, 47, 50, 55, 57, 60, 63, 65]
vibracion = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.47, 0.5, 0.55, 0.6]


# Librerias para el uso y manejo de DataFrames
import pandas as pd
import numpy as np

# Se crea un dataframe agrupando las listas previamente definidas
df_motor = pd.DataFrame({ 
    'Tiempo': tiempo,
    'Temperatura Motor': temperatura_motor,
    'Vibracion': vibracion
})

# Se agrega una columna extra con el estado del motor
df_motor['Estado'] = np.where(df_motor['Temperatura Motor'] < 55, 'Normal', 'Alerta')

# Libreria para el uso de plots
import matplotlib.pyplot as plt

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



df_motor['Corriente'] = [5.1, 5.3, 5.2, 6.0, 6.5, 7.0, 7.2, 8.0, 8.5, 9.0]


# Libreria para el uso de MinMaxScaler()
from sklearn.preprocessing import MinMaxScaler

# Se inicializa el escalar para normalizar datos
escalar = MinMaxScaler()

df_motor[['Norm_I', 'Norm_T']] = escalar.fit_transform(df_motor[['Corriente', 'Temperatura Motor']])

print(df_motor)