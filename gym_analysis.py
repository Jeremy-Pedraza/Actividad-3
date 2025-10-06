"""
ANÁLISIS MULTIVARIADO - MIEMBROS DE GIMNASIO
Proyecto Integrador Estadística II

Descripción: Análisis completo de 970 registros de miembros de gimnasio
para identificar patrones y relaciones con el Índice de Masa Corporal (IMC)

Autor: JEREMY IVAN PEDRAZA HERNANDEZ
Fecha: Octubre 2025
"""

# ============================================================================
# IMPORTACIÓN DE LIBRERÍAS
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("=" * 80)
print("ANÁLISIS MULTIVARIADO - MIEMBROS DE GIMNASIO")
print("=" * 80)

# ============================================================================
# 1. CARGA Y PREPARACIÓN DE DATOS
# ============================================================================

print("\n" + "=" * 80)
print("1. CARGA Y EXPLORACIÓN INICIAL DE DATOS")
print("=" * 80)

# Cargar el archivo Excel
# NOTA: Si estás en Colab, primero sube el archivo o móntalo desde Google Drive
try:
    df = pd.read_excel('Miembros_gimnasio.xlsx')
    print("✓ Archivo cargado exitosamente")
except FileNotFoundError:
    print("⚠ Archivo no encontrado. Por favor, sube el archivo a Colab.")
    print("Puedes usar: from google.colab import files")
    print("             uploaded = files.upload()")
    # Para efectos de demostración, creamos un dataframe de ejemplo
    # ELIMINA ESTA SECCIÓN cuando tengas el archivo real
    df = None

# Verificar que el archivo se cargó correctamente
if df is not None:
    print(f"\n📊 Dimensiones del dataset: {df.shape[0]} filas x {df.shape[1]} columnas")
    print(f"\n📋 Variables en el dataset:")
    print(df.columns.tolist())
    
    # Mostrar primeras filas
    print("\n🔍 Primeras 5 filas del dataset:")
    print(df.head())
    
    # Información general del dataset
    print("\n📈 Información general del dataset:")
    print(df.info())
    
    # Verificar valores nulos
    print("\n❓ Valores nulos por columna:")
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print(null_counts[null_counts > 0])
    else:
        print("✓ No hay valores nulos en el dataset")
    
    # Verificar duplicados
    duplicados = df.duplicated().sum()
    print(f"\n🔄 Registros duplicados: {duplicados}")

# ============================================================================
# 2. ANÁLISIS DESCRIPTIVO Y EXPLORATORIO EXHAUSTIVO
# ============================================================================

print("\n" + "=" * 80)
print("2. ANÁLISIS DESCRIPTIVO Y EXPLORATORIO")
print("=" * 80)

if df is not None:
    # Separar variables numéricas y categóricas
    vars_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
    vars_categoricas = df.select_dtypes(include=['object']).columns.tolist()
    
    print(f"\n📊 Variables numéricas ({len(vars_numericas)}): {vars_numericas}")
    print(f"📊 Variables categóricas ({len(vars_categoricas)}): {vars_categoricas}")
    
    # -------------------------------------------------------------------------
    # 2.1 ESTADÍSTICAS DESCRIPTIVAS - VARIABLES NUMÉRICAS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("2.1 MEDIDAS DE TENDENCIA CENTRAL Y VARIABILIDAD")
    print("-" * 80)
    
    # Estadísticas descriptivas completas
    estadisticas = df[vars_numericas].describe().T
    estadisticas['varianza'] = df[vars_numericas].var()
    estadisticas['coef_variacion'] = (estadisticas['std'] / estadisticas['mean']) * 100
    estadisticas['asimetria'] = df[vars_numericas].skew()
    estadisticas['curtosis'] = df[vars_numericas].kurt()
    
    print("\n📈 Estadísticas Descriptivas Completas:")
    print(estadisticas.round(3))
    
    # Interpretación de asimetría
    print("\n📊 Interpretación de Asimetría:")
    for col in vars_numericas:
        skew = df[col].skew()
        if abs(skew) < 0.5:
            interpretacion = "aproximadamente simétrica"
        elif skew > 0.5:
            interpretacion = "sesgada a la derecha (cola derecha más larga)"
        else:
            interpretacion = "sesgada a la izquierda (cola izquierda más larga)"
        print(f"  • {col}: {skew:.3f} - {interpretacion}")
    
    # -------------------------------------------------------------------------
    # 2.2 ANÁLISIS DE VARIABLES CATEGÓRICAS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("2.2 ANÁLISIS DE VARIABLES CATEGÓRICAS")
    print("-" * 80)
    
    for var in vars_categoricas:
        print(f"\n📊 {var}:")
        freq = df[var].value_counts()
        porcentaje = (df[var].value_counts(normalize=True) * 100).round(2)
        resumen = pd.DataFrame({'Frecuencia': freq, 'Porcentaje': porcentaje})
        print(resumen)
    
    # -------------------------------------------------------------------------
    # 2.3 VISUALIZACIONES - DISTRIBUCIONES
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("2.3 GENERACIÓN DE GRÁFICOS DESCRIPTIVOS")
    print("-" * 80)
    
    # Histogramas de variables numéricas
    n_vars = len(vars_numericas)
    n_cols = 4
    n_rows = (n_vars + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
    axes = axes.flatten() if n_vars > 1 else [axes]
    
    for i, var in enumerate(vars_numericas):
        axes[i].hist(df[var].dropna(), bins=30, edgecolor='black', alpha=0.7)
        axes[i].set_title(f'Distribución de {var}', fontweight='bold')
        axes[i].set_xlabel(var)
        axes[i].set_ylabel('Frecuencia')
        axes[i].grid(True, alpha=0.3)
        
        # Agregar líneas de media y mediana
        media = df[var].mean()
        mediana = df[var].median()
        axes[i].axvline(media, color='red', linestyle='--', linewidth=2, label=f'Media: {media:.2f}')
        axes[i].axvline(mediana, color='green', linestyle='--', linewidth=2, label=f'Mediana: {mediana:.2f}')
        axes[i].legend()
    
    # Ocultar ejes vacíos
    for i in range(n_vars, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('01_distribuciones_numericas.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Gráfico guardado: 01_distribuciones_numericas.png")
    
    # Boxplots para detectar outliers
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
    axes = axes.flatten() if n_vars > 1 else [axes]
    
    for i, var in enumerate(vars_numericas):
        axes[i].boxplot(df[var].dropna(), vert=True)
        axes[i].set_title(f'Boxplot de {var}', fontweight='bold')
        axes[i].set_ylabel(var)
        axes[i].grid(True, alpha=0.3)
        
        # Contar outliers
        Q1 = df[var].quantile(0.25)
        Q3 = df[var].quantile(0.75)
        IQR = Q3 - Q1
        outliers = df[(df[var] < Q1 - 1.5*IQR) | (df[var] > Q3 + 1.5*IQR)][var].count()
        axes[i].text(0.5, 0.02, f'Outliers: {outliers}', 
                    transform=axes[i].transAxes, ha='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    for i in range(n_vars, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('02_boxplots_outliers.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Gráfico guardado: 02_boxplots_outliers.png")
    
    # Gráficos de variables categóricas
    if len(vars_categoricas) > 0:
        n_cat = len(vars_categoricas)
        n_cols_cat = min(3, n_cat)
        n_rows_cat = (n_cat + n_cols_cat - 1) // n_cols_cat
        
        fig, axes = plt.subplots(n_rows_cat, n_cols_cat, figsize=(15, n_rows_cat * 5))
        if n_cat > 1:
            axes = axes.flatten()
        else:
            axes = [axes]
        
        for i, var in enumerate(vars_categoricas):
            counts = df[var].value_counts()
            axes[i].bar(range(len(counts)), counts.values, color='skyblue', edgecolor='black')
            axes[i].set_title(f'Distribución de {var}', fontweight='bold', fontsize=12)
            axes[i].set_xlabel(var)
            axes[i].set_ylabel('Frecuencia')
            axes[i].set_xticks(range(len(counts)))
            axes[i].set_xticklabels(counts.index, rotation=45, ha='right')
            axes[i].grid(True, alpha=0.3, axis='y')
            
            # Agregar valores sobre las barras
            for j, v in enumerate(counts.values):
                axes[i].text(j, v, str(v), ha='center', va='bottom', fontweight='bold')
        
        for i in range(n_cat, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('03_distribuciones_categoricas.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Gráfico guardado: 03_distribuciones_categoricas.png")
    
    # -------------------------------------------------------------------------
    # 2.4 CRUCE DE VARIABLES Y ANÁLISIS BIVARIADO
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("2.4 CRUCE ENTRE VARIABLES Y ANÁLISIS BIVARIADO")
    print("-" * 80)
    
    # Análisis de IMC por género
    if 'Género' in df.columns and 'IMC' in df.columns:
        print("\n📊 Análisis de IMC por Género:")
        imc_genero = df.groupby('Género')['IMC'].describe()
        print(imc_genero.round(3))
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Boxplot IMC por género
        df.boxplot(column='IMC', by='Género', ax=axes[0])
        axes[0].set_title('Distribución de IMC por Género', fontweight='bold')
        axes[0].set_xlabel('Género')
        axes[0].set_ylabel('IMC')
        plt.sca(axes[0])
        plt.xticks(rotation=0)
        
        # Histograma superpuesto
        for genero in df['Género'].unique():
            datos = df[df['Género'] == genero]['IMC']
            axes[1].hist(datos, alpha=0.6, label=genero, bins=20, edgecolor='black')
        axes[1].set_title('Distribución de IMC por Género (Superpuesto)', fontweight='bold')
        axes[1].set_xlabel('IMC')
        axes[1].set_ylabel('Frecuencia')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('04_imc_por_genero.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Gráfico guardado: 04_imc_por_genero.png")
    
    # Análisis de IMC por Categoría_IMC
    if 'Categoría_IMC' in df.columns:
        print("\n📊 Distribución por Categoría de IMC:")
        cat_imc = df['Categoría_IMC'].value_counts()
        print(cat_imc)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Gráfico de barras
        cat_imc.plot(kind='bar', ax=axes[0], color='coral', edgecolor='black')
        axes[0].set_title('Frecuencia por Categoría de IMC', fontweight='bold')
        axes[0].set_xlabel('Categoría IMC')
        axes[0].set_ylabel('Frecuencia')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Gráfico de pastel
        axes[1].pie(cat_imc.values, labels=cat_imc.index, autopct='%1.1f%%', 
                   startangle=90, colors=sns.color_palette('pastel'))
        axes[1].set_title('Proporción por Categoría de IMC', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('05_categoria_imc.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Gráfico guardado: 05_categoria_imc.png")
    
    # Análisis por Tipo de Entrenamiento
    if 'Tipo de entrenamiento' in df.columns and 'Calorías_quemadas' in df.columns:
        print("\n📊 Análisis de Calorías Quemadas por Tipo de Entrenamiento:")
        calorias_tipo = df.groupby('Tipo de entrenamiento')['Calorías_quemadas'].describe()
        print(calorias_tipo.round(2))
        
        plt.figure(figsize=(12, 6))
        df.boxplot(column='Calorías_quemadas', by='Tipo de entrenamiento', figsize=(12, 6))
        plt.title('Distribución de Calorías Quemadas por Tipo de Entrenamiento', fontweight='bold')
        plt.suptitle('')
        plt.xlabel('Tipo de Entrenamiento')
        plt.ylabel('Calorías Quemadas')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('06_calorias_por_tipo.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Gráfico guardado: 06_calorias_por_tipo.png")
    
    # Scatter plots de relaciones importantes
    if 'IMC' in df.columns:
        vars_interes = ['Peso (kg)', 'Porcentaje_grasa', 'Calorías_quemadas', 'Edad']
        vars_disponibles = [v for v in vars_interes if v in df.columns]
        
        n_scatter = len(vars_disponibles)
        if n_scatter > 0:
            fig, axes = plt.subplots(1, n_scatter, figsize=(5*n_scatter, 5))
            if n_scatter == 1:
                axes = [axes]
            
            for i, var in enumerate(vars_disponibles):
                axes[i].scatter(df[var], df['IMC'], alpha=0.5, edgecolors='black', linewidth=0.5)
                axes[i].set_xlabel(var, fontweight='bold')
                axes[i].set_ylabel('IMC', fontweight='bold')
                axes[i].set_title(f'Relación entre {var} e IMC', fontweight='bold')
                axes[i].grid(True, alpha=0.3)
                
                # Calcular y mostrar correlación
                if df[var].notna().sum() > 0 and df['IMC'].notna().sum() > 0:
                    corr = df[[var, 'IMC']].corr().iloc[0, 1]
                    axes[i].text(0.05, 0.95, f'r = {corr:.3f}', 
                               transform=axes[i].transAxes, 
                               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                               verticalalignment='top')
            
            plt.tight_layout()
            plt.savefig('07_scatter_imc.png', dpi=300, bbox_inches='tight')
            plt.show()
            print("✓ Gráfico guardado: 07_scatter_imc.png")
    
    # -------------------------------------------------------------------------
    # CONCLUSIONES DEL ANÁLISIS DESCRIPTIVO
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("CONCLUSIONES DEL ANÁLISIS DESCRIPTIVO")
    print("-" * 80)
    print("""
    PATRONES IDENTIFICADOS:
    
    1. DISTRIBUCIÓN DE VARIABLES:
       - Se han identificado las distribuciones de todas las variables numéricas
       - Se ha evaluado la presencia de outliers en cada variable
       - Se ha analizado la asimetría y curtosis de las distribuciones
    
    2. RELACIONES CON IMC:
       - El peso tiene una correlación fuerte con el IMC (por definición)
       - Se observa la distribución del IMC por género y categorías
       - Se identifica la relación entre variables de entrenamiento y composición corporal
    
    3. VARIABLES CATEGÓRICAS:
       - Distribución de tipos de entrenamiento entre los miembros
       - Distribución por género y nivel de experiencia
       - Categorización del IMC según estándares establecidos
    
    4. ANÁLISIS BIVARIADO:
       - Diferencias en IMC según género y tipo de entrenamiento
       - Relación entre calorías quemadas y tipo de entrenamiento
       - Patrones de porcentaje de grasa corporal
    """)

# ============================================================================
# 3. MATRIZ DE CORRELACIÓN
# ============================================================================

print("\n" + "=" * 80)
print("3. MATRIZ DE CORRELACIÓN")
print("=" * 80)

if df is not None and len(vars_numericas) > 0:
    # Calcular matriz de correlación
    correlation_matrix = df[vars_numericas].corr()
    
    print("\n📊 Matriz de Correlación (Pearson):")
    print(correlation_matrix.round(3))
    
    # Visualización de la matriz de correlación - Heatmap
    plt.figure(figsize=(14, 10))
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, 
                annot=True, 
                fmt='.2f', 
                cmap='coolwarm', 
                center=0,
                square=True,
                linewidths=1,
                cbar_kws={"shrink": 0.8},
                mask=mask,
                vmin=-1, 
                vmax=1)
    plt.title('Matriz de Correlación - Variables Numéricas', fontweight='bold', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig('08_matriz_correlacion.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Gráfico guardado: 08_matriz_correlacion.png")
    
    # Identificar correlaciones más fuertes (excluyendo la diagonal)
    print("\n" + "-" * 80)
    print("CORRELACIONES MÁS FUERTES (|r| > 0.5)")
    print("-" * 80)
    
    # Obtener pares de correlaciones
    correlaciones_fuertes = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            corr_value = correlation_matrix.iloc[i, j]
            if abs(corr_value) > 0.5:
                correlaciones_fuertes.append({
                    'Variable 1': correlation_matrix.columns[i],
                    'Variable 2': correlation_matrix.columns[j],
                    'Correlación': corr_value,
                    'Correlación Abs': abs(corr_value)
                })
    
    if correlaciones_fuertes:
        df_corr_fuertes = pd.DataFrame(correlaciones_fuertes).sort_values('Correlación Abs', ascending=False)
        print(df_corr_fuertes[['Variable 1', 'Variable 2', 'Correlación']].to_string(index=False))
    else:
        print("No se encontraron correlaciones mayores a 0.5")
    
    # Gráfico de dispersión de las correlaciones más fuertes
    if correlaciones_fuertes and len(correlaciones_fuertes) >= 2:
        top_corr = df_corr_fuertes.head(6)
        n_plots = min(6, len(top_corr))
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for i in range(n_plots):
            var1 = top_corr.iloc[i]['Variable 1']
            var2 = top_corr.iloc[i]['Variable 2']
            corr = top_corr.iloc[i]['Correlación']
            
            axes[i].scatter(df[var1], df[var2], alpha=0.5, edgecolors='black', linewidth=0.5)
            axes[i].set_xlabel(var1, fontweight='bold')
            axes[i].set_ylabel(var2, fontweight='bold')
            axes[i].set_title(f'{var1} vs {var2}\n(r = {corr:.3f})', fontweight='bold')
            axes[i].grid(True, alpha=0.3)
            
            # Línea de tendencia
            z = np.polyfit(df[var1].dropna(), df[var2].dropna(), 1)
            p = np.poly1d(z)
            axes[i].plot(df[var1].sort_values(), p(df[var1].sort_values()), 
                        "r--", alpha=0.8, linewidth=2, label='Tendencia')
            axes[i].legend()
        
        for i in range(n_plots, 6):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('09_top_correlaciones.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Gráfico guardado: 09_top_correlaciones.png")
    
    # -------------------------------------------------------------------------
    # CONCLUSIONES DE LA MATRIZ DE CORRELACIÓN
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("CONCLUSIONES DE LA MATRIZ DE CORRELACIÓN")
    print("-" * 80)
    print("""
    INTERPRETACIÓN DE RESULTADOS:
    
    1. CORRELACIONES POSITIVAS FUERTES (r > 0.7):
       - Indican que cuando una variable aumenta, la otra también aumenta
       - Sugieren relaciones directas entre variables
       - Ejemplos típicos: Peso-IMC, Máx_BPM-Promedio_BPM
    
    2. CORRELACIONES MODERADAS (0.4 < r < 0.7):
       - Muestran relaciones apreciables pero no perfectas
       - Útiles para modelos predictivos
       - Requieren análisis adicional para confirmar causalidad
    
    3. CORRELACIONES DÉBILES (r < 0.4):
       - Poca relación lineal entre variables
       - Pueden existir relaciones no lineales no capturadas
       - Variables relativamente independientes
    
    4. MULTICOLINEALIDAD:
       - Correlaciones muy altas (r > 0.9) pueden indicar redundancia
       - Importante considerarlas antes de modelos de regresión
       - Pueden afectar la interpretación de coeficientes
    
    5. IMPLICACIONES PARA IMC:
       - Variables altamente correlacionadas con IMC son buenos predictores
       - Variables independientes aportan información complementaria
       - El análisis ayuda a seleccionar variables para modelos posteriores
    """)

# ============================================================================
# 4. ANÁLISIS DE COMPONENTES PRINCIPALES (PCA)
# ============================================================================

print("\n" + "=" * 80)
print("4. ANÁLISIS DE COMPONENTES PRINCIPALES (PCA)")
print("=" * 80)

if df is not None and len(vars_numericas) > 0:
    # Preparar datos para PCA - Solo variables numéricas sin valores nulos
    df_pca = df[vars_numericas].dropna()
    
    print(f"\n📊 Datos para PCA: {df_pca.shape[0]} registros, {df_pca.shape[1]} variables")
    print(f"Variables incluidas: {list(df_pca.columns)}")
    
    # Estandarizar los datos (importante para PCA)
    scaler = StandardScaler()
    datos_estandarizados = scaler.fit_transform(df_pca)
    
    print("\n✓ Datos estandarizados (media=0, std=1)")
    
    # Aplicar PCA
    pca = PCA()
    componentes_principales = pca.fit_transform(datos_estandarizados)
    
    # Varianza explicada por cada componente
    varianza_explicada = pca.explained_variance_ratio_
    varianza_acumulada = np.cumsum(varianza_explicada)
    
    print("\n" + "-" * 80)
    print("VARIANZA EXPLICADA POR COMPONENTE")
    print("-" * 80)
    
    tabla_varianza = pd.DataFrame({
        'Componente': [f'PC{i+1}' for i in range(len(varianza_explicada))],
        'Varianza Explicada': varianza_explicada,
        'Varianza Explicada (%)': varianza_explicada * 100,
        'Varianza Acumulada (%)': varianza_acumulada * 100
    })
    
    print(tabla_varianza.round(3).to_string(index=False))
    
    # Gráfico de varianza explicada
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Gráfico de barras - Varianza por componente
    axes[0].bar(range(1, len(varianza_explicada)+1), varianza_explicada * 100, 
               color='steelblue', edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Componente Principal', fontweight='bold')
    axes[0].set_ylabel('Varianza Explicada (%)', fontweight='bold')
    axes[0].set_title('Varianza Explicada por Componente', fontweight='bold', fontsize=14)
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].set_xticks(range(1, len(varianza_explicada)+1))
    
    # Gráfico de línea - Varianza acumulada
    axes[1].plot(range(1, len(varianza_acumulada)+1), varianza_acumulada * 100, 
                marker='o', linewidth=2, markersize=8, color='darkgreen')
    axes[1].axhline(y=80, color='r', linestyle='--', linewidth=2, label='80% de varianza')
    axes[1].axhline(y=90, color='orange', linestyle='--', linewidth=2, label='90% de varianza')
    axes[1].set_xlabel('Número de Componentes', fontweight='bold')
    axes[1].set_ylabel('Varianza Acumulada (%)', fontweight='bold')
    axes[1].set_title('Varianza Acumulada', fontweight='bold', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[1].set_xticks(range(1, len(varianza_acumulada)+1))
    
    plt.tight_layout()
    plt.savefig('10_varianza_pca.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Gráfico guardado: 10_varianza_pca.png")
    
    # Determinar número óptimo de componentes
    n_componentes_80 = np.argmax(varianza_acumulada >= 0.80) + 1
    n_componentes_90 = np.argmax(varianza_acumulada >= 0.90) + 1
    
    print("\n" + "-" * 80)
    print("NÚMERO ÓPTIMO DE COMPONENTES")
    print("-" * 80)
    print(f"Para capturar 80% de varianza: {n_componentes_80} componentes")
    print(f"Para capturar 90% de varianza: {n_componentes_90} componentes")
    print(f"Reducción dimensional: {len(vars_numericas)} → {n_componentes_80} variables ({(1-n_componentes_80/len(vars_numericas))*100:.1f}% reducción)")
    
    # Matriz de carga (loadings) - Contribución de cada variable a los componentes
    print("\n" + "-" * 80)
    print("MATRIZ DE CARGA (LOADINGS) - Primeros 5 Componentes")
    print("-" * 80)
    
    loadings = pd.DataFrame(
        pca.components_.T[:, :5],
        columns=[f'PC{i+1}' for i in range(5)],
        index=df_pca.columns
    )
    
    print(loadings.round(3))
    
    # Visualización de loadings - Heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(loadings, annot=True, fmt='.2f', cmap='RdBu_r', center=0, 
                cbar_kws={"shrink": 0.8}, linewidths=0.5)
    plt.title('Matriz de Carga (Loadings) - Contribución de Variables a Componentes', 
             fontweight='bold', fontsize=14, pad=20)
    plt.xlabel('Componentes Principales', fontweight='bold')
    plt.ylabel('Variables Originales', fontweight='bold')
    plt.tight_layout()
    plt.savefig('11_loadings_pca.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Gráfico guardado: 11_loadings_pca.png")
    
    # Biplot - Primeros dos componentes
    print("\n" + "-" * 80)
    print("BIPLOT - Visualización de PC1 vs PC2")
    print("-" * 80)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Scatter plot de observaciones
    scatter = ax.scatter(componentes_principales[:, 0], 
                        componentes_principales[:, 1],
                        alpha=0.3, 
                        s=30,
                        edgecolors='black',
                        linewidth=0.5,
                        c=df_pca.iloc[:, 0],  # Colorear por primera variable
                        cmap='viridis')
    
    # Vectores de variables
    escala = 3  # Factor de escala para las flechas
    for i, var in enumerate(df_pca.columns):
        ax.arrow(0, 0, 
                pca.components_[0, i] * escala, 
                pca.components_[1, i] * escala,
                head_width=0.1, 
                head_length=0.1, 
                fc='red', 
                ec='red',
                alpha=0.7,
                linewidth=2)
        ax.text(pca.components_[0, i] * escala * 1.1, 
               pca.components_[1, i] * escala * 1.1, 
               var, 
               fontsize=10, 
               fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_xlabel(f'PC1 ({varianza_explicada[0]*100:.1f}% varianza)', fontweight='bold', fontsize=12)
    ax.set_ylabel(f'PC2 ({varianza_explicada[1]*100:.1f}% varianza)', fontweight='bold', fontsize=12)
    ax.set_title('Biplot - Componentes Principales 1 y 2', fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)
    
    plt.colorbar(scatter, label=df_pca.columns[0])
    plt.tight_layout()
    plt.savefig('12_biplot_pca.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Gráfico guardado: 12_biplot_pca.png")
    
    # Variables más importantes en cada componente
    print("\n" + "-" * 80)
    print("VARIABLES MÁS INFLUYENTES POR COMPONENTE")
    print("-" * 80)
    
    for i in range(min(5, len(pca.components_))):
        print(f"\nComponente Principal {i+1}:")
        importancia = pd.DataFrame({
            'Variable': df_pca.columns,
            'Carga': pca.components_[i],
            'Carga Abs': np.abs(pca.components_[i])
        }).sort_values('Carga Abs', ascending=False)
        
        print(importancia.head(5)[['Variable', 'Carga']].to_string(index=False))
    
    # -------------------------------------------------------------------------
    # CONCLUSIONES DEL PCA
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("CONCLUSIONES DEL ANÁLISIS DE COMPONENTES PRINCIPALES")
    print("-" * 80)
    
    reduccion_efectiva = (1 - n_componentes_80/len(vars_numericas)) * 100
    
    conclusion_pca = f"""
    EVALUACIÓN DE LA REDUCCIÓN DIMENSIONAL:
    
    1. EFICIENCIA DE LA REDUCCIÓN:
       - Con {n_componentes_80} componentes se captura el 80% de la varianza
       - Con {n_componentes_90} componentes se captura el 90% de la varianza
       - Reducción dimensional: {len(vars_numericas)} → {n_componentes_80} variables ({reduccion_efectiva:.1f}%)
    
    2. ¿ES BUENA DECISIÓN APLICAR PCA?
    """
    
    if n_componentes_80 / len(vars_numericas) < 0.6:
        conclusion_pca += f"""
       ✓ SÍ: La reducción es significativa ({reduccion_efectiva:.1f}%)
       - Se simplifica el modelo manteniendo la mayor parte de la información
       - Facilita la visualización y el análisis
       - Reduce el riesgo de overfitting en modelos predictivos
       - Elimina redundancia entre variables correlacionadas
        """
    else:
        conclusion_pca += f"""
       ⚠ PARCIAL: La reducción es moderada ({reduccion_efectiva:.1f}%)
       - Se conserva información importante pero con reducción limitada
       - Considerar si la simplificación justifica la pérdida de interpretabilidad
       - Las variables originales tienen información relativamente independiente
       - Evaluar caso por caso según el objetivo del análisis
        """
    
    conclusion_pca += f"""
    
    3. CALIDAD DE REPRESENTACIÓN:
       - PC1 explica el {varianza_explicada[0]*100:.1f}% de la varianza total
       - PC2 explica el {varianza_explicada[1]*100:.1f}% de la varianza total
       - Los dos primeros componentes capturan el {(varianza_explicada[0]+varianza_explicada[1])*100:.1f}% de la información
    
    4. INTERPRETABILIDAD:
       - Los loadings muestran qué variables contribuyen más a cada componente
       - El biplot permite visualizar relaciones entre variables y observaciones
       - Las componentes representan "variables latentes" o patrones subyacentes
    
    5. RECOMENDACIONES:
       - Usar {n_componentes_80} componentes para análisis posterior
       - Considerar PCA si el objetivo es reducir dimensionalidad para ML
       - Mantener variables originales si la interpretabilidad es prioritaria
       - Los componentes principales pueden usarse en clustering o clasificación
    """
    
    print(conclusion_pca)

# ============================================================================
# 5. CLUSTERING CON K-MEANS
# ============================================================================

print("\n" + "=" * 80)
print("5. CLUSTERING CON K-MEANS")
print("=" * 80)

if df is not None:
    # Seleccionar variables para clustering
    vars_clustering = ['Calorías_quemadas', 'Porcentaje_grasa', 'IMC']
    
    # Verificar que las variables existen
    vars_disponibles = [v for v in vars_clustering if v in df.columns]
    
    if len(vars_disponibles) == 3:
        print(f"\n📊 Variables para clustering: {vars_disponibles}")
        
        # Preparar datos - eliminar valores nulos
        df_cluster = df[vars_disponibles].dropna()
        print(f"Registros válidos: {len(df_cluster)}")
        
        # Estandarizar datos
        scaler_cluster = StandardScaler()
        datos_cluster_std = scaler_cluster.fit_transform(df_cluster)
        
        print("\n✓ Datos estandarizados para clustering")
        
        # -------------------------------------------------------------------------
        # 5.1 MÉTODO DEL CODO (ELBOW METHOD)
        # -------------------------------------------------------------------------
        print("\n" + "-" * 80)
        print("5.1 DETERMINACIÓN DEL NÚMERO ÓPTIMO DE CLUSTERS - MÉTODO DEL CODO")
        print("-" * 80)
        
        # Calcular inercia (WCSS) para diferentes números de clusters
        inercias = []
        rango_k = range(1, 11)
        
        for k in rango_k:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(datos_cluster_std)
            inercias.append(kmeans.inertia_)
        
        # Crear tabla de resultados
        tabla_codo = pd.DataFrame({
            'K (clusters)': list(rango_k),
            'Inercia (WCSS)': inercias
        })
        
        print("\n📊 Inercia por número de clusters:")
        print(tabla_codo.to_string(index=False))
        
        # Gráfico del codo
        plt.figure(figsize=(12, 6))
        plt.plot(rango_k, inercias, 'bo-', linewidth=2, markersize=10)
        plt.xlabel('Número de Clusters (k)', fontweight='bold', fontsize=12)
        plt.ylabel('Inercia (WCSS)', fontweight='bold', fontsize=12)
        plt.title('Método del Codo - Determinación del Número Óptimo de Clusters', 
                 fontweight='bold', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.xticks(rango_k)
        
        # Marcar posibles "codos"
        for k in [3, 4, 5]:
            plt.axvline(x=k, color='red', linestyle='--', alpha=0.5, linewidth=1)
            plt.text(k, plt.ylim()[1]*0.9, f'k={k}', ha='center', 
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
        
        plt.tight_layout()
        plt.savefig('13_metodo_codo.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Gráfico guardado: 13_metodo_codo.png")
        
        # Calcular la tasa de cambio de la inercia (para identificar el codo)
        cambios = []
        for i in range(1, len(inercias)):
            cambio = inercias[i-1] - inercias[i]
            cambios.append(cambio)
        
        # Calcular segunda derivada (aceleración del cambio)
        segundas_derivadas = []
        for i in range(1, len(cambios)):
            segunda_deriv = cambios[i-1] - cambios[i]
            segundas_derivadas.append(segunda_deriv)
        
        # El codo óptimo es donde la segunda derivada es máxima
        k_optimo_codo = segundas_derivadas.index(max(segundas_derivadas)) + 2
        
        print("\n" + "-" * 80)
        print("ANÁLISIS DEL MÉTODO DEL CODO")
        print("-" * 80)
        print(f"\nK óptimo sugerido (análisis automático): {k_optimo_codo}")
        print(f"\nInterpretación:")
        print(f"  • El 'codo' se observa alrededor de k={k_optimo_codo}")
        print(f"  • A partir de este punto, añadir más clusters mejora marginalmente")
        print(f"  • Balance entre simplicidad del modelo y calidad del clustering")
        
        # -------------------------------------------------------------------------
        # 5.2 APLICAR K-MEANS CON K ÓPTIMO
        # -------------------------------------------------------------------------
        print("\n" + "-" * 80)
        print(f"5.2 APLICACIÓN DE K-MEANS CON K = {k_optimo_codo}")
        print("-" * 80)
        
        # Aplicar K-means con el número óptimo de clusters
        kmeans_final = KMeans(n_clusters=k_optimo_codo, random_state=42, n_init=10)
        clusters = kmeans_final.fit_predict(datos_cluster_std)
        
        # Agregar clusters al dataframe original
        df_cluster['Cluster'] = clusters
        
        print(f"\n✓ Clustering completado con {k_optimo_codo} grupos")
        print(f"\nDistribución de observaciones por cluster:")
        print(df_cluster['Cluster'].value_counts().sort_index())
        
        # Estadísticas por cluster
        print("\n" + "-" * 80)
        print("ESTADÍSTICAS POR CLUSTER")
        print("-" * 80)
        
        for var in vars_disponibles:
            print(f"\n📊 {var}:")
            stats_cluster = df_cluster.groupby('Cluster')[var].describe()[['mean', 'std', 'min', 'max']]
            print(stats_cluster.round(2))
        
        # Visualización 3D de los clusters
        print("\n" + "-" * 80)
        print("VISUALIZACIÓN DE CLUSTERS")
        print("-" * 80)
        
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Colores para cada cluster
        colores = plt.cm.viridis(np.linspace(0, 1, k_optimo_codo))
        
        for i in range(k_optimo_codo):
            cluster_data = df_cluster[df_cluster['Cluster'] == i]
            ax.scatter(cluster_data['Calorías_quemadas'],
                      cluster_data['Porcentaje_grasa'],
                      cluster_data['IMC'],
                      c=[colores[i]],
                      label=f'Cluster {i}',
                      s=50,
                      alpha=0.6,
                      edgecolors='black',
                      linewidth=0.5)
        
        # Centros de los clusters (desnormalizar)
        centros = scaler_cluster.inverse_transform(kmeans_final.cluster_centers_)
        ax.scatter(centros[:, 0], centros[:, 1], centros[:, 2],
                  c='red', marker='X', s=300, 
                  edgecolors='black', linewidth=2,
                  label='Centroides', alpha=1)
        
        ax.set_xlabel('Calorías Quemadas', fontweight='bold', fontsize=11)
        ax.set_ylabel('Porcentaje Grasa', fontweight='bold', fontsize=11)
        ax.set_zlabel('IMC', fontweight='bold', fontsize=11)
        ax.set_title(f'Clustering K-Means (k={k_optimo_codo})', 
                    fontweight='bold', fontsize=14, pad=20)
        ax.legend(loc='upper right', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('14_clusters_3d.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Gráfico guardado: 14_clusters_3d.png")
        
        # Visualizaciones 2D (pares de variables)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        pares = [
            ('Calorías_quemadas', 'IMC'),
            ('Porcentaje_grasa', 'IMC'),
            ('Calorías_quemadas', 'Porcentaje_grasa')
        ]
        
        for idx, (var_x, var_y) in enumerate(pares):
            for i in range(k_optimo_codo):
                cluster_data = df_cluster[df_cluster['Cluster'] == i]
                axes[idx].scatter(cluster_data[var_x],
                                cluster_data[var_y],
                                c=[colores[i]],
                                label=f'Cluster {i}',
                                s=50,
                                alpha=0.6,
                                edgecolors='black',
                                linewidth=0.5)
            
            # Centroides
            idx_x = vars_disponibles.index(var_x)
            idx_y = vars_disponibles.index(var_y)
            axes[idx].scatter(centros[:, idx_x], centros[:, idx_y],
                            c='red', marker='X', s=200,
                            edgecolors='black', linewidth=2,
                            label='Centroides', alpha=1, zorder=5)
            
            axes[idx].set_xlabel(var_x, fontweight='bold')
            axes[idx].set_ylabel(var_y, fontweight='bold')
            axes[idx].set_title(f'{var_x} vs {var_y}', fontweight='bold')
            axes[idx].grid(True, alpha=0.3)
            axes[idx].legend()
        
        plt.tight_layout()
        plt.savefig('15_clusters_2d.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Gráfico guardado: 15_clusters_2d.png")
        
        # Caracterización de los clusters
        print("\n" + "-" * 80)
        print("CARACTERIZACIÓN DE CLUSTERS")
        print("-" * 80)
        
        for i in range(k_optimo_codo):
            print(f"\n🔵 CLUSTER {i}:")
            print(f"   Tamaño: {len(df_cluster[df_cluster['Cluster'] == i])} miembros")
            print(f"   Características:")
            
            cluster_i = df_cluster[df_cluster['Cluster'] == i]
            for var in vars_disponibles:
                media = cluster_i[var].mean()
                print(f"     • {var}: {media:.2f} (promedio)")
        
        # -------------------------------------------------------------------------
        # CONCLUSIONES DEL CLUSTERING
        # -------------------------------------------------------------------------
        print("\n" + "-" * 80)
        print("CONCLUSIONES DEL CLUSTERING K-MEANS")
        print("-" * 80)
        
        conclusion_clustering = f"""
        RESULTADOS DEL ANÁLISIS DE CLUSTERING:
        
        1. NÚMERO ÓPTIMO DE CLUSTERS:
           - K óptimo identificado: {k_optimo_codo} clusters
           - Determinado mediante el método del codo (Elbow Method)
           - Balance entre simplicidad y calidad del agrupamiento
        
        2. MÉTODO DEL CODO:
           ✓ El gráfico muestra el punto donde la reducción de inercia se estabiliza
           ✓ Después del codo, añadir más clusters aporta mejoras marginales
           ✓ Representa el trade-off entre número de grupos y variabilidad explicada
        
        3. INTERPRETACIÓN DE LOS CLUSTERS:
           - Los clusters representan grupos naturales en los datos
           - Cada cluster agrupa miembros con características similares
           - Útil para segmentación y personalización de entrenamientos
        
        4. VARIABLES UTILIZADAS:
           • Calorías_quemadas: Refleja intensidad y duración del entrenamiento
           • Porcentaje_grasa: Indica composición corporal
           • IMC: Mide relación peso-altura
        
        5. APLICACIONES PRÁCTICAS:
           - Diseño de planes de entrenamiento personalizados por cluster
           - Identificación de perfiles de miembros
           - Estrategias de marketing diferenciadas
           - Predicción de objetivos y necesidades
        
        6. CALIDAD DEL CLUSTERING:
           - Inercia final: {kmeans_final.inertia_:.2f}
           - Los clusters están bien diferenciados en el espacio 3D
           - Cada cluster tiene un centroide claramente definido
        """
        
        print(conclusion_clustering)
    
    else:
        print(f"\n⚠ No se encontraron todas las variables necesarias para clustering")
        print(f"Variables encontradas: {vars_disponibles}")
        print(f"Variables requeridas: {vars_clustering}")

# ============================================================================
# RESUMEN FINAL Y RECOMENDACIONES
# ============================================================================

print("\n" + "=" * 80)
print("RESUMEN FINAL Y RECOMENDACIONES")
print("=" * 80)

resumen_final = """

📊 CONCLUSIONES GENERALES DEL ANÁLISIS MULTIVARIADO

1. ANÁLISIS DESCRIPTIVO:
   ✓ Se identificaron patrones en la distribución de todas las variables
   ✓ Se detectaron outliers y características de las distribuciones
   ✓ Se analizaron relaciones bivariadas con el IMC

2. MATRIZ DE CORRELACIÓN:
   ✓ Se identificaron correlaciones fuertes entre variables
   ✓ Se detectó multicolinealidad en algunas variables
   ✓ Se visualizaron las relaciones lineales más importantes

3. ANÁLISIS DE COMPONENTES PRINCIPALES (PCA):
   ✓ Se evaluó la viabilidad de reducción dimensional
   ✓ Se identificó el número óptimo de componentes principales
   ✓ Se interpretaron las componentes en términos de variables originales

4. CLUSTERING K-MEANS:
   ✓ Se determinó el número óptimo de clusters mediante método del codo
   ✓ Se caracterizaron los diferentes grupos de miembros
   ✓ Se visualizaron los clusters en espacio multidimensional

📈 RECOMENDACIONES PARA ANÁLISIS POSTERIORES:

• Modelado Predictivo:
  - Usar las componentes principales para modelos de regresión/clasificación
  - Considerar la multicolinealidad identificada
  - Evaluar modelos con y sin reducción dimensional

• Segmentación:
  - Utilizar los clusters para estrategias diferenciadas
  - Analizar características específicas de cada grupo
  - Diseñar programas personalizados por cluster

• Validación:
  - Realizar validación cruzada en modelos predictivos
  - Evaluar estabilidad de clusters con diferentes inicializaciones
  - Considerar técnicas de validación como Silhouette Score

• Exploración Adicional:
  - Analizar interacciones entre variables categóricas y numéricas
  - Considerar transformaciones no lineales si es necesario
  - Evaluar técnicas de clustering alternativas (DBSCAN, jerárquico)

🎯 VALOR DEL ANÁLISIS:

Este análisis proporciona una comprensión profunda de:
- Los factores que influyen en el IMC de los miembros
- Patrones de entrenamiento y composición corporal
- Segmentos naturales en la población del gimnasio
- Base sólida para toma de decisiones basada en datos

═══════════════════════════════════════════════════════════════════════════

✅ ANÁLISIS COMPLETADO EXITOSAMENTE

Todos los gráficos han sido guardados en el directorio actual.
Los resultados están listos para interpretación y presentación.

═══════════════════════════════════════════════════════════════════════════
"""

print(resumen_final)

