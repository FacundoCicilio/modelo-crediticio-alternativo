import pandas as pd
import numpy as np

np.random.seed(42)

def generar_perfil(nombre, regularidad_pagos, freq_transacciones,
                   consistencia_ahorro, ratio_ahorro,
                   variabilidad_ingresos, antiguedad_meses, n=50):
    df = pd.DataFrame({
        "perfil": nombre,
        "regularidad_pagos":     np.clip(np.random.normal(regularidad_pagos, 0.05, n), 0, 1),
        "freq_transacciones":    np.clip(np.random.normal(freq_transacciones, 5, n), 0, 50),
        "consistencia_ahorro":   np.clip(np.random.normal(consistencia_ahorro, 0.07, n), 0, 1),
        "ratio_ahorro":          np.clip(np.random.normal(ratio_ahorro, 0.04, n), 0, 1),
        "variabilidad_ingresos": np.clip(np.random.normal(variabilidad_ingresos, 0.05, n), 0, 1),
        "antiguedad_meses":      np.clip(np.random.normal(antiguedad_meses, 6, n), 1, None),
    })
    return df

perfiles = [
    ("Informal con ahorro regular",   0.92, 18, 0.88, 0.18, 0.35, 36),
    ("Cuentapropista variable",        0.70, 25, 0.55, 0.10, 0.65, 24),
    ("Empleado formal",                0.80, 30, 0.65, 0.11, 0.15, 60),
    ("Sin historial, pagos estables",  0.95, 10, 0.50, 0.22, 0.20, 18),
]

df = pd.concat([generar_perfil(*p) for p in perfiles], ignore_index=True)

print(df.groupby("perfil").mean().round(3))

from sklearn.preprocessing import MinMaxScaler

# Normalización de variables (todas a escala 0-1)
features = ["regularidad_pagos", "freq_transacciones", "consistencia_ahorro",
            "ratio_ahorro", "variabilidad_ingresos", "antiguedad_meses"]

scaler = MinMaxScaler()
df_norm = df.copy()

# Variabilidad de ingresos: más alta es peor, invertimos ANTES de normalizar
df_norm["variabilidad_ingresos"] = 1 - df_norm["variabilidad_ingresos"]
df_norm[features] = scaler.fit_transform(df_norm[features])

# Pesos del modelo (suman 1.0)
pesos = {
    "regularidad_pagos":     0.30,
    "freq_transacciones":    0.10,
    "consistencia_ahorro":   0.25,
    "ratio_ahorro":          0.15,
    "variabilidad_ingresos": 0.10,
    "antiguedad_meses":      0.10,
}

# Cálculo del score (0 a 1000)
df_norm["score"] = sum(df_norm[var] * peso for var, peso in pesos.items())
df_norm["score"] = (df_norm["score"] * 1000).round(1)
df["score"] = df_norm["score"]

# Resultado por perfil
resultado = df.groupby("perfil")["score"].mean().round(1).sort_values(ascending=False)
print("\n--- SCORES POR PERFIL ---")
print(resultado)

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Datos
perfiles_nombres = resultado.index.tolist()
scores = resultado.values.tolist()
colores = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c"]

fig, ax = plt.subplots(figsize=(10, 6))

barras = ax.barh(perfiles_nombres, scores, color=colores, height=0.5)

# Etiquetas de score al lado de cada barra
for barra, score in zip(barras, scores):
    ax.text(barra.get_width() + 5, barra.get_y() + barra.get_height()/2,
            f"{score:.0f}", va="center", fontsize=12, fontweight="bold")

# Línea de corte crediticio
ax.axvline(x=500, color="gray", linestyle="--", linewidth=1.5, label="Umbral mínimo (500)")

ax.set_xlim(0, 750)
ax.set_xlabel("Score alternativo (0-1000)", fontsize=12)
ax.set_title("Scoring crediticio alternativo\n¿Quién califica sin historial bancario?",
             fontsize=14, fontweight="bold", pad=15)

ax.legend(fontsize=10)
ax.invert_yaxis()
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("scoring_linkedin.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nGráfico guardado como scoring_linkedin.png")

# --- VISUALIZACIÓN 2: Contribución de cada variable al score por perfil ---

variables_labels = {
    "regularidad_pagos":     "Regularidad\npagos",
    "freq_transacciones":    "Frecuencia\ntransacciones",
    "consistencia_ahorro":   "Consistencia\nahorro",
    "ratio_ahorro":          "Ratio\nahorro",
    "variabilidad_ingresos": "Estabilidad\ningresos",
    "antiguedad_meses":      "Antigüedad",
}

# Contribución ponderada por perfil (ya normalizada e invertida)
contribuciones = {}
for perfil in df["perfil"].unique():
    mask = df["perfil"] == perfil
    subset = df_norm[mask][list(pesos.keys())].mean()
    contribuciones[perfil] = {var: subset[var] * peso * 1000 
                               for var, peso in pesos.items()}

df_contrib = pd.DataFrame(contribuciones).T
df_contrib = df_contrib.loc[resultado.index]  # mismo orden que el gráfico anterior
df_contrib.columns = [variables_labels[c] for c in df_contrib.columns]

fig, ax = plt.subplots(figsize=(12, 6))

colores_vars = ["#2ecc71", "#3498db", "#9b59b6", "#f39c12", "#1abc9c", "#e67e22"]
df_contrib.plot(kind="barh", stacked=True, ax=ax, color=colores_vars, width=0.5)

ax.set_xlabel("Contribución al score (0-1000)", fontsize=12)
ax.set_title("Composición del score por perfil\n¿Qué variable pesa más para cada uno?",
             fontsize=14, fontweight="bold", pad=15)
ax.axvline(x=500, color="gray", linestyle="--", linewidth=1.5, label="Umbral mínimo (500)")
ax.set_xlim(0, 750)
ax.invert_yaxis()
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1), fontsize=9, frameon=True)

plt.tight_layout()
plt.savefig("scoring_composicion.png", dpi=150, bbox_inches="tight")
plt.show()
print("Gráfico de composición guardado como scoring_composicion.png")

# --- VISUALIZACIÓN 3: Tradicional vs Alternativo ---

scores_tradicional = {
    "Informal con ahorro regular":   280,
    "Sin historial, pagos estables": 220,
    "Empleado formal":               650,
    "Cuentapropista variable":       400,
}

perfiles_comp = resultado.index.tolist()
scores_alt = resultado.values.tolist()
scores_trad = [scores_tradicional[p] for p in perfiles_comp]

x = np.arange(len(perfiles_comp))
ancho = 0.35

fig, ax = plt.subplots(figsize=(12, 6))

barras_trad = ax.bar(x - ancho/2, scores_trad, ancho, label="Score tradicional", 
                      color="#95a5a6", alpha=0.85)
barras_alt  = ax.bar(x + ancho/2, scores_alt,  ancho, label="Score alternativo", 
                      color="#2ecc71", alpha=0.85)

# Etiquetas
for b in barras_trad:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 8,
            f"{int(b.get_height())}", ha="center", fontsize=10, color="#555")
for b in barras_alt:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 8,
            f"{int(b.get_height())}", ha="center", fontsize=10, fontweight="bold")

ax.axhline(y=500, color="gray", linestyle="--", linewidth=1.5, label="Umbral mínimo (500)")

ax.set_xticks(x)
ax.set_xticklabels(perfiles_comp, fontsize=10)
ax.set_ylabel("Score (0-1000)", fontsize=12)
ax.set_ylim(0, 800)
ax.set_title("Score tradicional vs alternativo\n¿A quién excluye el sistema bancario?",
             fontsize=14, fontweight="bold", pad=15)
ax.legend(fontsize=10)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("scoring_comparativo.png", dpi=150, bbox_inches="tight")
plt.show()
print("Gráfico comparativo guardado como scoring_comparativo.png")