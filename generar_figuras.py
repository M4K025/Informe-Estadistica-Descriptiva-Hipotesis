"""
Generador de figuras – Informe Probabilidad y Estadística
Temas: Muestreo con Reemplazo + Hipótesis Estadística
Andres Felipe Casilimas Bazurto – 20251020068
Daniel Alejandro Castro Becerra – 20242020271
Grupo 19 · Universidad Distrital FJDC
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
import os

OUT = "/home/claude/figuras"
os.makedirs(OUT, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# DATOS
# ──────────────────────────────────────────────────────────────────────────────
poblacion = np.array([
    81, 14,  3, 94, 35, 31, 28, 17, 94, 13,
    86, 94, 69, 11, 75, 54,  4,  3, 11, 27,
    29, 64, 77,  3, 71, 25, 91, 83, 89, 69,
    53, 28, 57, 75, 35,  0, 97, 20, 89, 54,
    43, 35, 19, 27, 97, 43, 13, 11, 48, 12,
    45, 44, 77, 33,  5, 93, 58, 68, 15, 48,
])

muestra = np.array([3, 3, 11, 13, 15, 20, 25, 28, 29, 31,
                    35, 35, 35, 35, 57, 77, 83, 91, 94, 94])

mu_pob   = poblacion.mean()
sigma_pob = poblacion.std(ddof=0)
media_m  = muestra.mean()
mediana_m = np.median(muestra)
n = len(muestra)

TEAL  = "#2a9d8f"
ORANG = "#e76f51"
NAVY  = "#264653"
GOLD  = "#e9c46a"
LIGHT = "#f4f4f4"

plt.rcParams.update({
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Histograma de la muestra
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = [0, 20, 40, 60, 80, 100]
ax.hist(muestra, bins=bins, color=TEAL, edgecolor="white", linewidth=1.2, zorder=2)
ax.axvline(media_m,   color=ORANG, linewidth=2, linestyle="--",
           label=f"Media = {media_m:.1f}")
ax.axvline(mediana_m, color=NAVY,  linewidth=2, linestyle="-.",
           label=f"Mediana = {mediana_m:.1f}")
ax.set_xlabel("Puntaje", fontsize=12)
ax.set_ylabel("Frecuencia", fontsize=12)
ax.set_title("Distribución de la Muestra ($n = 20$)", fontsize=13, fontweight="bold")
ax.legend(frameon=False, fontsize=11)
ax.set_facecolor(LIGHT)
ax.grid(axis="y", alpha=0.4, zorder=1)
plt.tight_layout()
fig.savefig(f"{OUT}/histogram.png", bbox_inches="tight")
plt.close()
print("✔ histogram.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Frecuencias absolutas y acumuladas
# ══════════════════════════════════════════════════════════════════════════════
valores  = np.array([3,11,13,15,20,25,28,29,31,35,57,77,83,91,94])
frec_abs = np.array([2, 1, 1, 1, 1, 1, 1, 1, 1, 4, 1, 1, 1, 1, 2])
frec_acum = np.cumsum(frec_abs)

fig, ax1 = plt.subplots(figsize=(10, 4.5))
bars = ax1.bar(range(len(valores)), frec_abs, color=TEAL, edgecolor="white",
               linewidth=1.1, zorder=2)
ax1.set_xticks(range(len(valores)))
ax1.set_xticklabels(valores, fontsize=10)
ax1.set_ylabel("Frecuencia absoluta", fontsize=11, color=NAVY)
ax1.set_xlabel("Valor ($x_i$)", fontsize=11)
ax1.set_facecolor(LIGHT)
ax1.grid(axis="y", alpha=0.35, zorder=1)

ax2 = ax1.twinx()
ax2.plot(range(len(valores)), frec_acum, color=ORANG, linewidth=2,
         marker="o", markersize=5, label="Frec. acumulada")
ax2.set_ylabel("Frecuencia acumulada", fontsize=11, color=ORANG)
ax2.spines["right"].set_visible(True)

ax1.set_title("Tabla de Frecuencias — Muestra ($n = 20$)", fontsize=13, fontweight="bold")
fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88), frameon=False, fontsize=10)
plt.tight_layout()
fig.savefig(f"{OUT}/frecuabs.png", bbox_inches="tight")
plt.close()
print("✔ frecuabs.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA 3 – Población con muestra destacada
# ══════════════════════════════════════════════════════════════════════════════
np.random.seed(42)
indices_muestra = []
for val in muestra:
    idxs = np.where(poblacion == val)[0]
    for ix in idxs:
        if ix not in indices_muestra:
            indices_muestra.append(ix)
            break

fig, ax = plt.subplots(figsize=(9, 4.5))
mask_sel = np.zeros(len(poblacion), dtype=bool)
mask_sel[indices_muestra] = True

ax.scatter(np.where(~mask_sel)[0], poblacion[~mask_sel],
           color=TEAL, s=55, zorder=3, label="Población")
ax.scatter(np.where(mask_sel)[0], poblacion[mask_sel],
           color=ORANG, s=90, marker="D", zorder=4, label="Muestra seleccionada")
ax.axhline(mu_pob, color=NAVY, linewidth=1.5, linestyle="--",
           label=f"Media pob. = {mu_pob:.1f}")
ax.set_xlabel("Índice del estudiante", fontsize=11)
ax.set_ylabel("Puntaje", fontsize=11)
ax.set_title("Población de 60 datos con Muestra destacada", fontsize=13, fontweight="bold")
ax.legend(frameon=False, fontsize=10)
ax.set_facecolor(LIGHT)
ax.grid(alpha=0.3, zorder=1)
plt.tight_layout()
fig.savefig(f"{OUT}/poblacion.png", bbox_inches="tight")
plt.close()
print("✔ poblacion.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA 4 – Validación estadística con NumPy/SciPy
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Panel izquierdo: comparación muestra vs población
estadisticos = ["Media", "Desv. Std."]
vals_pob  = [mu_pob, sigma_pob]
vals_mues = [muestra.mean(), muestra.std(ddof=1)]

x = np.arange(len(estadisticos))
w = 0.35
axes[0].bar(x - w/2, vals_pob,  w, label="Población", color=NAVY,  alpha=0.85)
axes[0].bar(x + w/2, vals_mues, w, label="Muestra",   color=ORANG, alpha=0.85)
axes[0].set_xticks(x)
axes[0].set_xticklabels(estadisticos, fontsize=11)
axes[0].set_ylabel("Valor", fontsize=11)
axes[0].set_title("Comparación: Población vs. Muestra", fontsize=12, fontweight="bold")
axes[0].legend(frameon=False, fontsize=10)
axes[0].set_facecolor(LIGHT)
axes[0].grid(axis="y", alpha=0.35)

# Panel derecho: boxplot de la muestra
bp = axes[1].boxplot(muestra, patch_artist=True, vert=True, widths=0.4)
bp["boxes"][0].set_facecolor(TEAL)
bp["boxes"][0].set_alpha(0.75)
bp["medians"][0].set_color(ORANG)
bp["medians"][0].set_linewidth(2)
axes[1].set_ylabel("Puntaje", fontsize=11)
axes[1].set_title("Boxplot de la Muestra ($n = 20$)", fontsize=12, fontweight="bold")
axes[1].set_xticklabels(["Muestra"])
axes[1].set_facecolor(LIGHT)
axes[1].grid(axis="y", alpha=0.35)
plt.tight_layout()
fig.savefig(f"{OUT}/validacion_muestreo.png", bbox_inches="tight")
plt.close()
print("✔ validacion_muestreo.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA 5 – Hipótesis Estadística: distribución Z bilateral (bombillo)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 4.5))
x_vals = np.linspace(-4, 4, 1000)
y_vals = stats.norm.pdf(x_vals)

ax.plot(x_vals, y_vals, color=NAVY, linewidth=2)
alpha = 0.05
z_crit = stats.norm.ppf(1 - alpha/2)   # 1.96

# Regiones de rechazo
ax.fill_between(x_vals, y_vals, where=(x_vals <= -z_crit),
                color=ORANG, alpha=0.55, label=f"Región de rechazo (α/2 = {alpha/2})")
ax.fill_between(x_vals, y_vals, where=(x_vals >= z_crit),
                color=ORANG, alpha=0.55)

# Zona de no rechazo
ax.fill_between(x_vals, y_vals, where=((x_vals > -z_crit) & (x_vals < z_crit)),
                color=TEAL, alpha=0.25, label="No se rechaza H₀")

# Valor Z calculado
z_calc = -2.00
ax.axvline(z_calc, color="crimson", linewidth=2, linestyle="--",
           label=f"$Z_{{calc}} = {z_calc}$")
ax.axvline(-z_crit, color=ORANG, linewidth=1.5, linestyle=":",
           label=f"$Z_{{crit}} = \\pm{z_crit:.2f}$")
ax.axvline( z_crit, color=ORANG, linewidth=1.5, linestyle=":")

ax.text(-z_crit, 0.02, f"−{z_crit:.2f}", ha="center", fontsize=9, color=ORANG)
ax.text( z_crit, 0.02, f"+{z_crit:.2f}", ha="center", fontsize=9, color=ORANG)
ax.text(z_calc - 0.1, 0.06, f"Z={z_calc}", ha="right", fontsize=9, color="crimson")

ax.set_xlabel("Valor Z", fontsize=12)
ax.set_ylabel("Densidad de probabilidad", fontsize=12)
ax.set_title("Prueba de Hipótesis Bilateral — Ejemplo Bombillo\n"
             "$H_0: \\mu = 1000$ h  |  $H_1: \\mu \\neq 1000$ h  |  $\\alpha = 0.05$",
             fontsize=12, fontweight="bold")
ax.legend(frameon=False, fontsize=10, loc="upper right")
ax.set_facecolor(LIGHT)
ax.set_ylim(0)
plt.tight_layout()
fig.savefig(f"{OUT}/hipotesis_bilateral.png", bbox_inches="tight")
plt.close()
print("✔ hipotesis_bilateral.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA 6 – Errores Tipo I y Tipo II
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 4.5))
x_vals = np.linspace(-1, 8, 1000)

mu0, mu1, sigma_e = 0, 3, 1.2
z_crit_val = mu0 + z_crit * sigma_e      # umbral de decisión

y0 = stats.norm.pdf(x_vals, mu0, sigma_e)
y1 = stats.norm.pdf(x_vals, mu1, sigma_e)

ax.plot(x_vals, y0, color=NAVY,  linewidth=2, label="Distribución bajo $H_0$")
ax.plot(x_vals, y1, color=TEAL,  linewidth=2, label="Distribución bajo $H_1$")

# Error Tipo I (alfa) – cola derecha de H0
ax.fill_between(x_vals, y0, where=(x_vals >= z_crit_val),
                color=ORANG, alpha=0.6, label=f"Error Tipo I (α)")

# Error Tipo II (beta) – cola izquierda de H1
ax.fill_between(x_vals, y1, where=(x_vals <= z_crit_val),
                color=GOLD,  alpha=0.7, label=f"Error Tipo II (β)")

ax.axvline(z_crit_val, color="gray", linewidth=1.5, linestyle="--",
           label="Valor crítico")
ax.text(z_crit_val + 0.08, max(y0)*0.6, "Valor\ncrítico", fontsize=9, color="gray")

ax.set_xlabel("Estadístico de prueba", fontsize=12)
ax.set_ylabel("Densidad", fontsize=12)
ax.set_title("Errores Tipo I ($\\alpha$) y Tipo II ($\\beta$) en la Prueba de Hipótesis",
             fontsize=12, fontweight="bold")
ax.legend(frameon=False, fontsize=10)
ax.set_facecolor(LIGHT)
ax.set_ylim(0)
plt.tight_layout()
fig.savefig(f"{OUT}/errores_tipo.png", bbox_inches="tight")
plt.close()
print("✔ errores_tipo.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA 7 – Valor-p y región de rechazo
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 4))
x_vals = np.linspace(-4, 4, 1000)
y_vals = stats.norm.pdf(x_vals)

z_obs = -2.00
p_valor = 2 * stats.norm.cdf(z_obs)   # bilateral

ax.plot(x_vals, y_vals, color=NAVY, linewidth=2)

# Área valor-p (ambas colas)
ax.fill_between(x_vals, y_vals, where=(x_vals <= z_obs),
                color="crimson", alpha=0.5, label=f"valor-p/2 = {p_valor/2:.4f}")
ax.fill_between(x_vals, y_vals, where=(x_vals >= -z_obs),
                color="crimson", alpha=0.5)

ax.axvline(z_obs,  color="crimson", linewidth=2, linestyle="--")
ax.axvline(-z_obs, color="crimson", linewidth=2, linestyle="--")
ax.axvline(-z_crit, color=ORANG, linewidth=1.5, linestyle=":",
           label=f"Z crítico = ±{z_crit:.2f}")
ax.axvline( z_crit, color=ORANG, linewidth=1.5, linestyle=":")

ax.text(z_obs - 0.1, 0.07, f"Z={z_obs}", ha="right", fontsize=9, color="crimson")
ax.text(0, 0.22, f"valor-p = {p_valor:.4f} < α = 0.05\n→ Se RECHAZA H₀",
        ha="center", fontsize=10, color="crimson",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="crimson"))

ax.set_xlabel("Valor Z", fontsize=12)
ax.set_ylabel("Densidad", fontsize=12)
ax.set_title("Valor-p — Prueba Bilateral ($Z = -2.00$, $\\alpha = 0.05$)",
             fontsize=12, fontweight="bold")
ax.legend(frameon=False, fontsize=10)
ax.set_facecolor(LIGHT)
ax.set_ylim(0)
plt.tight_layout()
fig.savefig(f"{OUT}/valor_p.png", bbox_inches="tight")
plt.close()
print("✔ valor_p.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA 8 – Resumen estadístico Python (tabla visual)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.axis("off")
encabezados = ["Estadístico", "Símbolo", "Valor (Python)", "Valor (Manual)"]
filas = [
    ["Media",             r"$\bar{x}$", f"{muestra.mean():.2f}",          "40.70"],
    ["Mediana",           r"$M_e$",     f"{np.median(muestra):.2f}",       "33.00"],
    ["Moda",              r"$M_o$",     "35",                               "35"],
    ["Varianza muestral", r"$S^2$",     f"{muestra.var(ddof=1):.2f}",      "943.91"],
    ["Desv. estándar",    r"$S$",       f"{muestra.std(ddof=1):.2f}",      "30.72"],
    ["Rango",             r"$R$",       f"{muestra.max()-muestra.min()}",  "91"],
]

tabla = ax.table(
    cellText=filas, colLabels=encabezados,
    loc="center", cellLoc="center"
)
tabla.auto_set_font_size(False)
tabla.set_fontsize(10)
tabla.scale(1, 1.5)

# Color encabezado
for j in range(len(encabezados)):
    tabla[0, j].set_facecolor(NAVY)
    tabla[0, j].set_text_props(color="white", fontweight="bold")

# Alternar filas
for i in range(1, len(filas)+1):
    color = "#e8f4f8" if i % 2 == 0 else "white"
    for j in range(len(encabezados)):
        tabla[i, j].set_facecolor(color)

ax.set_title("Validación Computacional – Estadísticos Descriptivos (NumPy)",
             fontsize=12, fontweight="bold", pad=12)
plt.tight_layout()
fig.savefig(f"{OUT}/tabla_validacion.png", bbox_inches="tight")
plt.close()
print("✔ tabla_validacion.png")

print("\n✅ Todas las figuras generadas en:", OUT)
