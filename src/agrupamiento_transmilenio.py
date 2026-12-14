
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.cluster.hierarchy import linkage, dendrogram

RAIZ = Path(__file__).resolve().parents[1]
for c in ("data", "docs", "models"):
    (RAIZ / c).mkdir(exist_ok=True)

# 1. Dataset sintetico: una fila por estacion (perfil de uso)
rng = np.random.default_rng(7)
perfiles = {  # demanda_dia, pico_am, pico_pm, fin_semana, transbordo, frecuencia, dist_centro, ocupacion
    "residencial_portal": (38000, 0.38, 0.14, 0.55, 0.9, 45, 14, 0.85),
    "laboral_centro":     (22000, 0.14, 0.34, 0.45, 0.7, 38, 3,  0.70),
    "mixta_intermedia":   (12000, 0.22, 0.22, 0.60, 0.2, 28, 8,  0.50),
    "periferica_baja":    (4500,  0.25, 0.20, 0.70, 0.0, 15, 16, 0.30),
}
filas = []
for perfil, (dem, am, pm, fs, tr, fr, dc, oc) in perfiles.items():
    for _ in range(30):
        filas.append({
            "demanda_media_dia": max(500, rng.normal(dem, dem * 0.15)),
            "prop_pico_am": np.clip(rng.normal(am, 0.03), 0.05, 0.6),
            "prop_pico_pm": np.clip(rng.normal(pm, 0.03), 0.05, 0.6),
            "ratio_fin_semana": np.clip(rng.normal(fs, 0.08), 0.2, 1.0),
            "transbordo": int(rng.random() < tr),
            "frecuencia_buses_hora": max(5, rng.normal(fr, 5)),
            "distancia_centro_km": max(0.5, rng.normal(dc, 2)),
            "ocupacion_media": np.clip(rng.normal(oc, 0.07), 0.05, 1.2),
            "perfil_real": perfil,
        })
df = pd.DataFrame(filas).sample(frac=1, random_state=7).reset_index(drop=True)
df.insert(0, "id_estacion", [f"EST_{i:03d}" for i in range(1, len(df) + 1)])
df.round(3).to_csv(RAIZ / "data" / "estaciones_perfil_sintetico.csv", index=False)

# 2. Preparacion (la columna perfil_real NO se usa para entrenar)
df = pd.read_csv(RAIZ / "data" / "estaciones_perfil_sintetico.csv")
vars_x = [c for c in df.columns if c not in ("id_estacion", "perfil_real")]
X = StandardScaler().fit_transform(df[vars_x])

# 3. Eleccion de k (codo y silueta)
ks = range(2, 9)
inercia = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_ for k in ks]
sil = [silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)) for k in ks]
k_opt = list(ks)[int(np.argmax(sil))]
print("k optimo por silueta:", k_opt)

# 4. Modelos
km = KMeans(n_clusters=k_opt, n_init=10, random_state=42).fit(X)
df["cluster_kmeans"] = km.labels_
df["cluster_jerarquico"] = AgglomerativeClustering(n_clusters=k_opt, linkage="ward").fit_predict(X)
db = DBSCAN(eps=1.6, min_samples=5).fit(X)
df["cluster_dbscan"] = db.labels_

# 5. Evaluacion
for nombre, lab in [("KMeans", df.cluster_kmeans), ("Jerarquico", df.cluster_jerarquico)]:
    print(nombre, "silueta=%.3f DB=%.3f CH=%.1f" % (silhouette_score(X, lab),
          davies_bouldin_score(X, lab), calinski_harabasz_score(X, lab)))
print("DBSCAN clusters:", len(set(db.labels_)) - (1 in db.labels_ or -1 in db.labels_), "ruido:", int((db.labels_ == -1).sum()))
print(pd.crosstab(df.perfil_real, df.cluster_kmeans))

# 6. Interpretacion de los grupos
resumen = df.groupby("cluster_kmeans")[vars_x].mean().round(2)
resumen["n_estaciones"] = df.cluster_kmeans.value_counts().sort_index()
print(resumen.T)
resumen.to_csv(RAIZ / "docs" / "resumen_clusters.csv")
df.round(3).to_csv(RAIZ / "data" / "estaciones_con_clusters.csv", index=False)

# 7. Graficos
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(list(ks), inercia, "o-"); ax[0].set(title="Metodo del codo", xlabel="k", ylabel="Inercia")
ax[1].plot(list(ks), sil, "o-"); ax[1].set(title="Coeficiente de silueta", xlabel="k")
fig.tight_layout(); fig.savefig(RAIZ / "docs" / "seleccion_k.png", dpi=120); plt.close(fig)

P2 = PCA(n_components=2).fit_transform(X)
plt.figure(figsize=(7, 5))
plt.scatter(P2[:, 0], P2[:, 1], c=df.cluster_kmeans, cmap="tab10", s=30)
plt.title("Clusters K-means (PCA 2D)"); plt.xlabel("CP1"); plt.ylabel("CP2")
plt.savefig(RAIZ / "docs" / "clusters_pca.png", dpi=120, bbox_inches="tight"); plt.close()

plt.figure(figsize=(10, 4))
dendrogram(linkage(X, "ward"), no_labels=True, truncate_mode="lastp", p=20)
plt.title("Dendrograma (Ward)")
plt.savefig(RAIZ / "docs" / "dendrograma.png", dpi=120, bbox_inches="tight"); plt.close()

joblib.dump(km, RAIZ / "models" / "kmeans_estaciones.joblib")
