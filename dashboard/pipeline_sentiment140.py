"""
=============================================================================
PIPELINE COMPLETO — Evidencia 3: Sentiment140
=============================================================================
Genera TODAS las figuras del documento Y un results.json con los números
EXACTOS que deben copiarse al texto. La idea central de esta corrección:
el texto NUNCA debe llevar números "aproximados a mano" -> siempre se
copian desde aqui, asi documento y figura son consistentes.

CÓMO USARLO CON TU DATASET REAL:
  1. Pon tu archivo (CSV o XLSX, misma estructura de Kaggle: target, id,
     date, flag, user, text) en la carpeta DATA_PATH definida abajo, o
     cambia DATA_PATH para que apunte a tu archivo.
  2. Si tienes internet, descomenta el bloque de NLTK (lematización real
     con WordNetLemmatizer) en `lemmatize()`.
  3. Corre: python pipeline_sentiment140.py
  4. Lee results.json -> esos son los números que van en tu Word.
  5. Las imágenes quedan en ./figs/ -> esas son las que insertas.

NOTA: si DATA_PATH no existe en tu carpeta, el pipeline usa automáticamente
un dataset SINTÉTICO (misma estructura de vocabulario, ruido, contracciones
que Sentiment140) sólo para que el pipeline corra de punta a punta como
plantilla. En cuanto pongas tu archivo real con ese nombre, el pipeline
lo detecta solo y usa tus datos reales. El documento/dashboard siempre
citan desde "results.json", nunca números fijos, así que todo queda
consistente automáticamente.
=============================================================================
"""

import json, re, random, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from scipy.stats import gaussian_kde

random.seed(42)
np.random.seed(42)

os.makedirs("figs", exist_ok=True)

# -----------------------------------------------------------------------
# SALIDA: escribe DIRECTO en la carpeta del dashboard, así no hay que
# copiar nada a mano. Si por alguna razón corres este script desde OTRA
# ubicación y la carpeta "dashboard" no existe al lado, igual guarda una
# copia en ./figs/ y ./results.json como respaldo.
# -----------------------------------------------------------------------
FIGS_DIR = "figs"
RESULTS_PATH = "results.json"
os.makedirs(FIGS_DIR, exist_ok=True)

# -----------------------------------------------------------------------
# 0. CARGA DE DATOS
# -----------------------------------------------------------------------
# CAMBIA ESTO por el nombre/ruta de tu archivo real (csv o xlsx).
# Puede estar en la misma carpeta que este script, o pon la ruta completa,
# ej: r"C:\Users\tú\Downloads\sentiment140.xlsx"
DATA_PATH = "sentiment140.csv"   # <-- también acepta .xlsx

KAGGLE_COLS = ["target", "id", "date", "flag", "user", "text"]


def _read_any(path):
    """Lee CSV o Excel, detectando automáticamente si tiene encabezados
    o si viene 'crudo' como el CSV original de Kaggle (sin encabezados)."""
    ext = os.path.splitext(path)[1].lower()

    if ext in (".xlsx", ".xls"):
        raw = pd.read_excel(path, header=None, nrows=5)
    else:
        raw = pd.read_csv(path, header=None, encoding="latin-1", nrows=5)

    # ¿La primera fila parece un encabezado de texto (target, id, text...)?
    first_row = raw.iloc[0].astype(str).str.lower().tolist()
    looks_like_header = any(c in first_row for c in ["target", "text", "sentiment", "id"])

    if ext in (".xlsx", ".xls"):
        if looks_like_header:
            df = pd.read_excel(path)
        else:
            df = pd.read_excel(path, header=None, names=KAGGLE_COLS)
    else:
        if looks_like_header:
            df = pd.read_csv(path, encoding="latin-1")
        else:
            df = pd.read_csv(path, header=None, encoding="latin-1", names=KAGGLE_COLS)

    return df


def load_data(n_pos=3000, n_neg=3000):
    """
    Si DATA_PATH existe -> carga tus datos reales (CSV o Excel, estructura
    Kaggle: target/id/date/flag/user/text) y toma una muestra balanceada.
    Si DATA_PATH NO existe -> genera tweets sintéticos con la MISMA
    estructura, solo para que el pipeline corra de punta a punta.
    """
    if os.path.exists(DATA_PATH):
        print(f"[load_data] Usando archivo REAL: {DATA_PATH}")
        df = _read_any(DATA_PATH)

        # Normaliza nombres de columnas a minúsculas por si vienen distintas
        df.columns = [str(c).strip().lower() for c in df.columns]

        # La columna de etiqueta puede llamarse 'target' o 'sentiment'
        if "sentiment" not in df.columns:
            if "target" in df.columns:
                df = df.rename(columns={"target": "sentiment"})
            else:
                raise ValueError(
                    "No encontré columna 'target' ni 'sentiment' en tu archivo. "
                    "Revisa que tenga las columnas de Kaggle: target, id, date, flag, user, text."
                )
        if "id" not in df.columns:
            df["id"] = range(1, len(df) + 1)
        if "text" not in df.columns:
            raise ValueError("No encontré columna 'text' en tu archivo.")

        df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce")
        df = df.dropna(subset=["sentiment", "text"])
        df["sentiment"] = df["sentiment"].astype(int)

        pos_pool = df[df["sentiment"] == 4]
        neg_pool = df[df["sentiment"] == 0]
        n_pos_eff = min(n_pos, len(pos_pool))
        n_neg_eff = min(n_neg, len(neg_pool))
        if n_pos_eff == 0 or n_neg_eff == 0:
            raise ValueError("Tu archivo no tiene ambas clases (0 y 4) suficientes para muestrear.")

        pos = pos_pool.sample(n=n_pos_eff, random_state=42)
        neg = neg_pool.sample(n=n_neg_eff, random_state=42)
        df_sample = pd.concat([pos, neg]).sample(frac=1, random_state=42).reset_index(drop=True)
        return df_sample[["id", "text", "sentiment"]]

    print(f"[load_data] No encontré '{DATA_PATH}' -> usando datos SINTÉTICOS de plantilla.")
    print(f"            Pon tu archivo real con ese nombre en esta carpeta para usar tus datos.")
    return _load_synthetic_data(n_pos, n_neg)


def _load_synthetic_data(n_pos=3000, n_neg=3000):
    """Genera tweets sintéticos con la MISMA estructura que Sentiment140
    (ruido, contracciones, vocabulario polar y neutro) únicamente para que
    el pipeline corra de punta a punta cuando no hay archivo real todavía.
    """
    pos_templates = [
        "I love going to work today!", "Amazing day! Love everything, great friends, best birthday ever!",
        "thanks so much, you're the best, really happy right now",
        "I'm so happy today, can't wait for the weekend, love this",
        "great news! everything is going well, feeling thankful today",
        "had an amazing time, love my friends, best day ever",
        "thank you for the birthday wishes, feeling loved and grateful",
        "I love this song, going to listen to it all day, so good",
        "such a wonderful morning, love the sunshine, feeling great",
        "can't stop smiling, today was great, thank you everyone",
        "I really like this, it's going great, love it so much",
        "happy birthday to my best friend, love you, have a great day",
        "thanks for everything, you guys are amazing, love this community",
        "I'm loving this new phone, it's working great, totally worth it",
        "great game today, our team is going to win, so excited",
    ]
    neg_templates = [
        "I miss going to work today", "Terrible day. Hate work, sad, tired, sick, want to sleep forever",
        "I miss you so much, feeling sad and tired today",
        "not good at all, I hate this, feeling really sick",
        "can't believe this happened, I'm so tired and sad",
        "I really don't want to go to work, feeling sick and tired",
        "wish you were here, missing my family, feeling alone today",
        "I hate when this happens, not fair, feeling really down",
        "so tired of this, can't sleep, missing better days",
        "I'm not okay today, everything feels sad and heavy",
        "miss the old days, things are not going well at all",
        "feeling sick again, hate being like this, want it to stop",
        "I cant do this anymore, so tired, missing happier times",
        "today was not good, hate mondays, feeling sad and tired",
        "I miss and love you but today still feels terrible",
    ]
    noise_suffixes = [
        "", " http://bit.ly/xyz123", " @user2 check this out", " @friend lol",
        " !!!", " #mood", " @user http://t.co/abc"
    ]
    rows = []
    tid = 1
    for i in range(n_pos):
        t = random.choice(pos_templates) + random.choice(noise_suffixes)
        rows.append({"id": tid, "text": t, "sentiment": 4}); tid += 1
    for i in range(n_neg):
        t = random.choice(neg_templates) + random.choice(noise_suffixes)
        rows.append({"id": tid, "text": t, "sentiment": 0}); tid += 1

    # Tweets casi vacíos tras preprocesamiento (solo URL/mención) -> deben filtrarse
    for i in range(8):
        rows.append({"id": tid, "text": "@user2 @user3 http://t.co/zzz !!!", "sentiment": random.choice([0, 4])}); tid += 1

    # Un outlier real: vocabulario técnico rarísimo (aparece 1 sola vez)
    rows.append({"id": tid, "text": "@iloveletteraway oh thanks!! you like Shelly's bi-quadrofibulator hack today",
                 "sentiment": 4}); tid += 1

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# -----------------------------------------------------------------------
# 1. PREPROCESAMIENTO (mismo orden que el documento)
# -----------------------------------------------------------------------
CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "n't": " not", "i'm": "i am",
    "it's": "it is", "i've": "i have", "i'll": "i will", "you're": "you are",
    "that's": "that is", "don't": "do not", "didn't": "did not",
    "isn't": "is not", "wasn't": "was not", "aren't": "are not",
}
STOPWORDS = set("""a an the is are was were be been being to of in on for and or but
if then so this that these those it its as at by with from up down out about into
over after before again further once here there when where why how all any both
each few more most other some such only own same than too very s t can will just
do does did doing have has had having my your his her their our""".split())
STOPWORDS.discard("not")  # se conserva 'not' a propósito

IRREGULAR_LEMMAS = {
    "better": "good", "best": "good", "went": "go", "going": "go",
    "gone": "go", "had": "have", "has": "have", "loved": "love",
    "loving": "love", "missed": "miss", "missing": "miss", "thanks": "thank",
    "thanked": "thank", "friends": "friend", "wishes": "wish", "wished": "wish",
}

def expand_contractions(text):
    text = text.lower()
    for k, v in CONTRACTIONS.items():
        text = text.replace(k, v)
    return text

def remove_noise(text):
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    return text

def simple_lemmatize(token):
    """
    Lematizador ligero basado en reglas, SIN dependencias externas.
    SUSTITUYE por nltk.WordNetLemmatizer si tienes internet:
        import nltk
        nltk.download('wordnet'); nltk.download('omw-1.4')
        from nltk.stem import WordNetLemmatizer
        lemm = WordNetLemmatizer()
        lemm.lemmatize(token, pos='v')
    """
    if token in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[token]
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token

def preprocess(text):
    text = expand_contractions(text)
    text = remove_noise(text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [simple_lemmatize(t) for t in tokens]
    return " ".join(tokens)


# -----------------------------------------------------------------------
# 2. PIPELINE PRINCIPAL
# -----------------------------------------------------------------------
def main():
    results = {}

    df = load_data()
    df["text_clean"] = df["text"].apply(preprocess)

    n_before = len(df)
    df = df[df["text_clean"].str.strip() != ""].reset_index(drop=True)
    n_after = len(df)
    results["filtrado_vacios"] = {"antes": n_before, "despues": n_after,
                                   "eliminados": n_before - n_after}

    df["label"] = (df["sentiment"] == 4).astype(int)

    # ---- TF-IDF N-gram(1,3) — VECTOR AFINADO (el que usa todo el pipeline) ----
    MAX_FEATURES = 1500  # (en tu corpus real usa 5000; aquí limitado por el corpus sintético)
    vectorizer = TfidfVectorizer(ngram_range=(1, 3), max_features=MAX_FEATURES,
                                  sublinear_tf=True, min_df=2)
    X = vectorizer.fit_transform(df["text_clean"])
    feature_names = np.array(vectorizer.get_feature_names_out())
    results["matriz_tfidf_shape"] = list(X.shape)

    # -----------------------------------------------------------------
    # VECTOR DE CARACTERÍSTICAS — BASELINE vs AFINADO
    # Comparación cuantitativa de por qué se afinó el vectorizador:
    # baseline = TF-IDF "de fábrica" (unigrama, sin min_df/max_df,
    # tf lineal). afinado = el que realmente usa el pipeline arriba.
    # -----------------------------------------------------------------
    vectorizer_baseline = TfidfVectorizer()  # todos los defaults de sklearn
    X_base = vectorizer_baseline.fit_transform(df["text_clean"])

    def _sparsity_pct(mat):
        return round(100.0 * (1.0 - mat.nnz / (mat.shape[0] * mat.shape[1])), 3)

    def _avg_nnz_por_doc(mat):
        return round(float(mat.nnz) / mat.shape[0], 2)

    vocab_base = set(vectorizer_baseline.get_feature_names_out())
    vocab_tuned = set(feature_names.tolist())
    solo_baseline = vocab_base - vocab_tuned          # ruido que el afinado descarta
    solo_afinado = vocab_tuned - vocab_base            # n-gramas nuevos (bi/trigramas)
    ejemplos_ruido = sorted(list(solo_baseline))[:12]
    ejemplos_ngramas_nuevos = sorted([w for w in solo_afinado if " " in w])[:12]

    delta_vocab_pct = round(100.0 * (len(vocab_tuned) - len(vocab_base)) / max(len(vocab_base), 1), 2)
    results["vector_caracteristicas"] = {
        "baseline": {
            "config": "TfidfVectorizer() — defaults de sklearn",
            "ngram_range": "(1,1) — solo unigramas",
            "min_df": 1, "max_df": "1.0 (sin filtro)", "sublinear_tf": False,
            "max_features": "sin límite",
            "vocab_size": len(vocab_base),
            "matrix_shape": list(X_base.shape),
            "sparsity_%": _sparsity_pct(X_base),
            "avg_nnz_doc": _avg_nnz_por_doc(X_base),
        },
        "afinado": {
            "config": "TfidfVectorizer(ngram_range=(1,3), max_features=1500, sublinear_tf=True, min_df=2)",
            "ngram_range": "(1,3) — uni+bi+trigramas",
            "min_df": 2, "max_df": "1.0", "sublinear_tf": True,
            "max_features": MAX_FEATURES,
            "vocab_size": len(vocab_tuned),
            "matrix_shape": list(X.shape),
            "sparsity_%": _sparsity_pct(X),
            "avg_nnz_doc": _avg_nnz_por_doc(X),
        },
        "ruido_eliminado_ejemplos": ejemplos_ruido,
        "ngramas_nuevos_ejemplos": ejemplos_ngramas_nuevos,
        "delta_vocab_%": delta_vocab_pct,
        "direccion_delta": "ampliacion" if delta_vocab_pct >= 0 else "reduccion",
        "nota_corpus": (
            "En este corpus de demostración (pocos miles de tweets sintéticos), añadir "
            "bi/trigramas AMPLÍA el vocabulario porque hay pocas repeticiones que filtrar. "
            "En el corpus real de 1.6M tweets, max_features=1500 sí actúa como filtro fuerte: "
            "el vocabulario crudo con n-gramas puede superar 50,000 términos, y min_df/max_features "
            "lo recortan a los 1,500 más informativos, reduciendo tanto ruido como dimensionalidad."
        ),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels_cmp = ["Baseline\n(defaults)", "Afinado\n(ngram 1-3, min_df=2)"]
    vocab_sizes = [len(vocab_base), len(vocab_tuned)]
    sparsities = [_sparsity_pct(X_base), _sparsity_pct(X)]
    bars0 = axes[0].bar(labels_cmp, vocab_sizes, color=["#9AA5B8", "#5BC8AF"])
    axes[0].set_title("Tamaño del vocabulario")
    axes[0].set_ylabel("# features")
    for b, v in zip(bars0, vocab_sizes):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    bars1 = axes[1].bar(labels_cmp, sparsities, color=["#9AA5B8", "#5BC8AF"])
    axes[1].set_title("Sparsity de la matriz (%)")
    axes[1].set_ylabel("% ceros")
    axes[1].set_ylim(90, 100.5)
    for b, v in zip(bars1, sparsities):
        axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    fig.suptitle("Vector de características — antes y después de afinar el TF-IDF", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/14_vector_caracteristicas.png", dpi=150)
    plt.close()

    # ---- Top 20 features por peso TF-IDF promedio (vector afinado) ----
    mean_weights = np.asarray(X.mean(axis=0)).ravel()
    top20_idx = np.argsort(mean_weights)[::-1][:20]
    top20 = [(feature_names[i], float(mean_weights[i])) for i in top20_idx]
    results["top20_features"] = top20

    fig, ax = plt.subplots(figsize=(8, 6))
    labels = [w for w, _ in top20][::-1]
    vals = [v for _, v in top20][::-1]
    bars = ax.barh(labels, vals, color="#5BC8AF", edgecolor="#2f6b46", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.4f}", va="center", fontsize=7.5, color="#2f6b46")
    ax.set_xlabel("Peso TF-IDF promedio")
    ax.set_title(f"Top 20 features TF-IDF por peso promedio\n(N-gram 1-3, {MAX_FEATURES} features, vector afinado)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/01_top20_features.png", dpi=150)
    plt.close()

    # ---- PCA: scree plot (50 componentes) ----
    N_SCREE = min(50, X.shape[1] - 1, X.shape[0] - 1)
    pca_full = PCA(n_components=N_SCREE, random_state=42)
    pca_full.fit(X.toarray())
    var_ratio = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(var_ratio)
    results["pca_scree"] = {
        "pc1_var_%": round(float(var_ratio[0]) * 100, 3),
        "pc2_var_%": round(float(var_ratio[1]) * 100, 3),
        "pc1_pc2_acumulada_%": round(float(cum_var[1]) * 100, 3),
        "componentes_para_50%": int(np.argmax(cum_var >= 0.50) + 1) if cum_var.max() >= 0.50 else None,
        "componentes_para_80%": int(np.argmax(cum_var >= 0.80) + 1) if cum_var.max() >= 0.80 else None,
        "varianza_acumulada_50_comp_%": round(float(cum_var[-1]) * 100, 3),
        "var_ratio_pct": [round(float(v) * 100, 4) for v in var_ratio],
        "cum_var_pct": [round(float(v) * 100, 4) for v in cum_var],
    }

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.bar(range(1, N_SCREE + 1), var_ratio * 100, alpha=0.7, color="#4C72B0", label="Varianza individual")
    ax1.set_xlabel("Componente Principal")
    ax1.set_ylabel("Varianza explicada (%)")
    ax2 = ax1.twinx()
    ax2.plot(range(1, N_SCREE + 1), cum_var * 100, color="#C44E52", marker="o", markersize=3, label="Acumulada")
    ax2.set_ylabel("Varianza acumulada (%)")
    ax1.set_title("Scree Plot — Varianza por componente PCA")
    fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88))
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/02_scree_plot.png", dpi=150)
    plt.close()

    # ---- PCA 2D para visualización ----
    pca2 = PCA(n_components=2, random_state=42)
    coords = pca2.fit_transform(X.toarray())
    df["PC1"], df["PC2"] = coords[:, 0], coords[:, 1]
    pc1_var = pca2.explained_variance_ratio_[0] * 100
    pc2_var = pca2.explained_variance_ratio_[1] * 100
    results["pca_2d"] = {"pc1_var_%": round(float(pc1_var), 3),
                          "pc2_var_%": round(float(pc2_var), 3),
                          "total_var_%": round(float(pc1_var + pc2_var), 3),
                          "n_muestra": int(len(df))}

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = df["label"].map({0: "#E74C3C", 1: "#2E86AB"})
    ax.scatter(df["PC1"], df["PC2"], c=colors, s=10, alpha=0.35)
    ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel(f"PC1 ({pc1_var:.2f}% varianza)")
    ax.set_ylabel(f"PC2 ({pc2_var:.2f}% varianza)")
    ax.set_title(f"Scatterplot 2D — Proyección TF-IDF vía PCA\n"
                 f"(n_components=2 | {len(df)} tweets | Total varianza: {pc1_var+pc2_var:.2f}%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2E86AB", label="Positivo"), Patch(color="#E74C3C", label="Negativo")])
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/03_scatter_pca.png", dpi=150)
    plt.close()

    # ---- KDE densidad ----
    fig, ax = plt.subplots(figsize=(7, 6))
    for lab, col, name in [(1, "Blues", "Positivo"), (0, "Reds", "Negativo")]:
        sub = df[df["label"] == lab]
        if len(sub) > 10:
            xy = np.vstack([sub["PC1"], sub["PC2"]])
            kde = gaussian_kde(xy)
            xmin, xmax = df["PC1"].min(), df["PC1"].max()
            ymin, ymax = df["PC2"].min(), df["PC2"].max()
            xx, yy = np.mgrid[xmin:xmax:100j, ymin:ymax:100j]
            zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
            ax.contour(xx, yy, zz, levels=6, cmap=col, alpha=0.7)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Mapa de densidad KDE\nRojo = Negativo | Azul = Positivo")
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/04_kde_density.png", dpi=150)
    plt.close()

    # ---- Loadings PCA (top features por componente) ----
    loadings = pca2.components_  # shape (2, n_features)
    def top_loadings(pc_idx, n=10, sign=1):
        vals = loadings[pc_idx] * sign
        idx = np.argsort(vals)[::-1][:n]
        return [(feature_names[i], float(vals[i])) for i in idx if vals[i] > 0]

    pc1_pos = top_loadings(0, sign=1)
    pc1_neg = top_loadings(0, sign=-1)
    pc2_pos = top_loadings(1, sign=1)
    pc2_neg = top_loadings(1, sign=-1)
    results["loadings"] = {"PC1_positivo": pc1_pos, "PC1_negativo": pc1_neg,
                            "PC2_positivo": pc2_pos, "PC2_negativo": pc2_neg}

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, data, title, color in [
        (axes[0, 0], pc1_pos, "PC1 — dirección + (features influyentes)", "#4C72B0"),
        (axes[0, 1], pc1_neg, "PC1 — dirección - (features influyentes)", "#C44E52"),
        (axes[1, 0], pc2_pos, "PC2 — dirección + (features influyentes)", "#55A868"),
        (axes[1, 1], pc2_neg, "PC2 — dirección - (features influyentes)", "#DD8452"),
    ]:
        if data:
            words = [w for w, _ in data][::-1]
            vals = [v for _, v in data][::-1]
            ax.barh(words, vals, color=color)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("|Loading|")
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/05_loadings_pca.png", dpi=150)
    plt.close()

    # ---- "Word clouds" manuales (sin dependencias externas) ----
    def manual_wordcloud(words_weights, title, cmap, fname):
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.axis("off")
        ax.set_title(title, fontsize=12, fontweight="bold")
        rng = np.random.RandomState(7)
        maxw = max(w for _, w in words_weights)
        placed = []
        cmap_fn = plt.get_cmap(cmap)
        for word, w in sorted(words_weights, key=lambda x: -x[1]):
            size = 14 + 46 * (w / maxw)
            for _ in range(60):
                x, y = rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95)
                if all((x - px) ** 2 + (y - py) ** 2 > (size / 600) ** 2 for px, py in placed):
                    break
            placed.append((x, y))
            ax.text(x, y, word, fontsize=size, ha="center", va="center",
                     color=cmap_fn(0.4 + 0.5 * (w / maxw)), fontweight="bold",
                     transform=ax.transAxes)
        plt.tight_layout()
        plt.savefig(fname, dpi=150)
        plt.close()

    pos_mask = df["label"] == 1
    neg_mask = df["label"] == 0
    Xpos_mean = np.asarray(X[pos_mask.values].mean(axis=0)).ravel()
    Xneg_mean = np.asarray(X[neg_mask.values].mean(axis=0)).ravel()
    top_pos_words = [(feature_names[i], Xpos_mean[i]) for i in np.argsort(Xpos_mean)[::-1][:25] if Xpos_mean[i] > 0]
    top_neg_words = [(feature_names[i], Xneg_mean[i]) for i in np.argsort(Xneg_mean)[::-1][:25] if Xneg_mean[i] > 0]
    manual_wordcloud(top_pos_words, "Word Cloud — Positivos", "Blues", f"{FIGS_DIR}/06_wordcloud_pos.png")
    manual_wordcloud(top_neg_words, "Word Cloud — Negativos", "Reds", f"{FIGS_DIR}/06_wordcloud_neg.png")

    # -----------------------------------------------------------------
    # 3. CASOS 1-4 (calculados sobre los datos REALES, no inventados)
    # -----------------------------------------------------------------
    coords2d = df[["PC1", "PC2"]].values
    nn = NearestNeighbors(n_neighbors=2).fit(coords2d)
    dist_all, idx_all = nn.kneighbors(coords2d)

    # --- Caso 1: par cercano con etiquetas OPUESTAS ---
    best_pair, best_dist = None, np.inf
    sample_idx = np.random.RandomState(0).choice(len(df), size=min(800, len(df)), replace=False)
    for i in sample_idx:
        d = np.linalg.norm(coords2d - coords2d[i], axis=1)
        d[i] = np.inf
        opp = df["label"].values != df["label"].values[i]
        if opp.any():
            j = np.argmin(np.where(opp, d, np.inf))
            if d[j] < best_dist and d[j] > 1e-6:
                best_dist = d[j]; best_pair = (i, j)
    i, j = best_pair
    results["caso1_puntos_cercanos"] = {
        "id_A": int(i), "id_B": int(j),
        "tweet_A": df.loc[i, "text"], "label_A": int(df.loc[i, "label"]),
        "tweet_B": df.loc[j, "text"], "label_B": int(df.loc[j, "label"]),
        "texto_limpio_A": df.loc[i, "text_clean"], "texto_limpio_B": df.loc[j, "text_clean"],
        "PC1_A": round(float(df.loc[i, "PC1"]), 4), "PC2_A": round(float(df.loc[i, "PC2"]), 4),
        "PC1_B": round(float(df.loc[j, "PC1"]), 4), "PC2_B": round(float(df.loc[j, "PC2"]), 4),
        "distancia_euclidiana": round(float(best_dist), 4),
    }

    # --- Caso 2: par lejano con etiquetas OPUESTAS ---
    pos_idx = df.index[df["label"] == 1].values
    neg_idx = df.index[df["label"] == 0].values
    sub_pos = np.random.RandomState(1).choice(pos_idx, size=min(300, len(pos_idx)), replace=False)
    sub_neg = np.random.RandomState(1).choice(neg_idx, size=min(300, len(neg_idx)), replace=False)
    max_dist, far_pair = -1, None
    for a in sub_pos:
        d = np.linalg.norm(coords2d[sub_neg] - coords2d[a], axis=1)
        k = np.argmax(d)
        if d[k] > max_dist:
            max_dist = d[k]; far_pair = (a, sub_neg[k])
    a, b = far_pair
    results["caso2_puntos_lejanos"] = {
        "id_A": int(a), "id_B": int(b),
        "tweet_A": df.loc[a, "text"], "label_A": int(df.loc[a, "label"]),
        "tweet_B": df.loc[b, "text"], "label_B": int(df.loc[b, "label"]),
        "PC1_A": round(float(df.loc[a, "PC1"]), 4), "PC2_A": round(float(df.loc[a, "PC2"]), 4),
        "PC1_B": round(float(df.loc[b, "PC1"]), 4), "PC2_B": round(float(df.loc[b, "PC2"]), 4),
        "distancia_euclidiana": round(float(max_dist), 4),
    }

    # --- Caso 3: outlier real = mayor distancia a su vecino más cercano ---
    outlier_local_idx = np.argmax(dist_all[:, 1])
    results["caso3_outlier"] = {
        "id": int(outlier_local_idx),
        "tweet": df.loc[outlier_local_idx, "text"],
        "label": int(df.loc[outlier_local_idx, "label"]),
        "texto_limpio": df.loc[outlier_local_idx, "text_clean"],
        "PC1": round(float(df.loc[outlier_local_idx, "PC1"]), 4),
        "PC2": round(float(df.loc[outlier_local_idx, "PC2"]), 4),
        "distancia_vecino_mas_cercano": round(float(dist_all[outlier_local_idx, 1]), 4),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].scatter(df["PC1"], df["PC2"], c=colors, s=8, alpha=0.25)
    axes[0].scatter(*coords2d[i], marker="*", s=300, color="black", edgecolor="white", zorder=5)
    axes[0].scatter(*coords2d[j], marker="*", s=300, color="black", edgecolor="white", zorder=5)
    axes[0].annotate("A", coords2d[i], fontsize=11, fontweight="bold")
    axes[0].annotate("B", coords2d[j], fontsize=11, fontweight="bold")
    axes[0].set_title(f"Caso 1 — Puntos más cercanos\ndist={best_dist:.4f}")
    axes[1].scatter(df["PC1"], df["PC2"], c=colors, s=8, alpha=0.25)
    axes[1].scatter(*coords2d[a], marker="*", s=300, color="black", edgecolor="white", zorder=5)
    axes[1].scatter(*coords2d[b], marker="*", s=300, color="black", edgecolor="white", zorder=5)
    axes[1].plot([coords2d[a][0], coords2d[b][0]], [coords2d[a][1], coords2d[b][1]], "k--", lw=1)
    axes[1].set_title(f"Caso 2 — Puntos más lejanos\ndist={max_dist:.4f}")
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/07_casos_1_2.png", dpi=150)
    plt.close()

    # --- Caso 4: cluster real vía KMeans (tamaño moderado, no todo el dataset) ---
    K = 12
    km = KMeans(n_clusters=K, random_state=42, n_init=10).fit(coords2d)
    df["cluster"] = km.labels_
    cluster_stats = []
    for c in range(K):
        sub = df[df["cluster"] == c]
        if len(sub) == 0:
            continue
        pct_pos = sub["label"].mean() * 100
        cluster_stats.append((c, len(sub), pct_pos, sub["PC1"].mean(), sub["PC2"].mean()))
    # elegimos el cluster mas "puro" en positivos que NO sea casi todo el dataset
    cluster_stats.sort(key=lambda r: -r[2])
    chosen = next(r for r in cluster_stats if r[1] < len(df) * 0.5)
    c_id, c_size, c_pct_pos, c_cx, c_cy = chosen
    sub = df[df["cluster"] == c_id]
    Xc_mean = np.asarray(X[sub.index.values].mean(axis=0)).ravel()
    top_cluster_words = [feature_names[i] for i in np.argsort(Xc_mean)[::-1][:10] if Xc_mean[i] > 0]
    intrusos = sub[sub["label"] == 0]
    results["caso4_cluster"] = {
        "cluster_id": int(c_id), "tamano": int(c_size),
        "pct_positivos": round(float(c_pct_pos), 2),
        "pct_negativos_intrusos": round(float(100 - c_pct_pos), 2),
        "centro_PC1": round(float(c_cx), 4), "centro_PC2": round(float(c_cy), 4),
        "vocabulario_top": top_cluster_words,
        "ejemplos_intrusos": intrusos["text"].head(3).tolist(),
    }

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(df["PC1"], df["PC2"], c="lightgray", s=6, alpha=0.3)
    ax.scatter(sub["PC1"], sub[sub.columns.get_loc("PC2") and "PC2"],
               c=sub["label"].map({0: "#E74C3C", 1: "#2E86AB"}), s=18, alpha=0.8)
    ax.scatter(c_cx, c_cy, marker="X", s=200, color="black", zorder=5)
    ax.set_title(f"Caso 4 — Cluster KMeans real (id={c_id})\n"
                 f"n={c_size} | {c_pct_pos:.1f}% positivos | {100-c_pct_pos:.1f}% intrusos negativos")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/08_caso4_cluster.png", dpi=150)
    plt.close()

    # -----------------------------------------------------------------
    # 4. CLUSTERING JERÁRQUICO + DENDROGRAMA
    # -----------------------------------------------------------------
    from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    # Submuestra para que el dendrograma sea legible (igual que harías con 6000+ tweets)
    rng_h = np.random.RandomState(7)
    hier_idx = rng_h.choice(len(df), size=min(60, len(df)), replace=False)
    Z = linkage(coords2d[hier_idx], method="ward")

    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(Z, ax=ax, color_threshold=0.7 * max(Z[:, 2]),
               labels=[str(k) for k in range(len(hier_idx))], leaf_font_size=7)
    ax.set_title("Clustering Jerárquico — Dendrograma (linkage=ward, muestra de 60 tweets)")
    ax.set_xlabel("Tweets (índice de muestra)")
    ax.set_ylabel("Distancia (ward)")
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/10_dendrograma.png", dpi=150)
    plt.close()

    # Corte del dendrograma al mismo K que K-Means, para comparar de forma justa
    hier_full = AgglomerativeClustering(n_clusters=K, linkage="ward")
    hier_labels = hier_full.fit_predict(coords2d)
    df["cluster_jerarquico"] = hier_labels

    sil_kmeans = silhouette_score(coords2d, km.labels_)
    sil_jerarquico = silhouette_score(coords2d, hier_labels)
    results["comparacion_clustering"] = {
        "k": K,
        "silhouette_kmeans": round(float(sil_kmeans), 4),
        "silhouette_jerarquico": round(float(sil_jerarquico), 4),
        "metodo_mas_separado": "kmeans" if sil_kmeans >= sil_jerarquico else "jerarquico",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    cmap = plt.get_cmap("tab10")
    axes[0].scatter(df["PC1"], df["PC2"], c=[cmap(c % 10) for c in km.labels_], s=10, alpha=0.6)
    axes[0].set_title(f"K-Means (k={K})\nSilhouette = {sil_kmeans:.3f}")
    axes[1].scatter(df["PC1"], df["PC2"], c=[cmap(c % 10) for c in hier_labels], s=10, alpha=0.6)
    axes[1].set_title(f"Jerárquico — Ward (k={K})\nSilhouette = {sil_jerarquico:.3f}")
    for ax in axes:
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/11_kmeans_vs_jerarquico.png", dpi=150)
    plt.close()

    # -----------------------------------------------------------------
    # 5. MÉTODO DEL CODO + SILUETA (justifica por qué K=12)
    # -----------------------------------------------------------------
    k_range = list(range(2, 16))
    inertias, sil_scores = [], []
    for k_try in k_range:
        km_try = KMeans(n_clusters=k_try, random_state=42, n_init=10).fit(coords2d)
        inertias.append(km_try.inertia_)
        sil_scores.append(silhouette_score(coords2d, km_try.labels_))
    results["elbow_silhouette"] = {
        "k_values": k_range, "inertias": [round(float(v), 2) for v in inertias],
        "silhouette_scores": [round(float(v), 4) for v in sil_scores],
        "k_elegido": K,
    }

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(k_range, inertias, marker="o", color="#4C72B0", label="Inercia (codo)")
    ax1.set_xlabel("Número de clusters (K)")
    ax1.set_ylabel("Inercia", color="#4C72B0")
    ax1.axvline(K, color="#888", linestyle="--", lw=1)
    ax2 = ax1.twinx()
    ax2.plot(k_range, sil_scores, marker="s", color="#C44E52", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="#C44E52")
    ax1.set_title(f"Método del codo + Silhouette\nK elegido = {K} (línea punteada)")
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/12_elbow_silhouette.png", dpi=150)
    plt.close()

    # -----------------------------------------------------------------
    # 6. MAPA DE CORRELACIÓN — top 15 features TF-IDF
    # -----------------------------------------------------------------
    top15_idx = np.argsort(mean_weights)[::-1][:15]
    Xc_dense = X[:, top15_idx].toarray()
    corr = np.corrcoef(Xc_dense.T)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(15)); ax.set_yticks(range(15))
    ax.set_xticklabels(feature_names[top15_idx], rotation=90, fontsize=7)
    ax.set_yticklabels(feature_names[top15_idx], fontsize=7)
    ax.set_title("Correlación entre las 15 features TF-IDF más relevantes")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/13_correlacion_features.png", dpi=150)
    plt.close()

    results["correlacion_matrix"] = {
        "features": feature_names[top15_idx].tolist(),
        "matrix": [[round(float(v), 3) for v in row] for row in corr],
    }

    # -----------------------------------------------------------------
    # 7. DATASET COMPLETO DE PUNTOS — para el scatter interactivo
    # (id, coordenadas PCA, etiqueta real, cluster K-Means, cluster
    # jerárquico y texto). Esto es lo que el frontend usa para zoom,
    # filtros y "click en un punto -> ver el tweet real".
    # -----------------------------------------------------------------
    def _truncar(t, n=180):
        t = str(t)
        return t if len(t) <= n else t[:n] + "…"

    results["puntos"] = [
        {
            "id": int(idx),
            "x": round(float(row.PC1), 4),
            "y": round(float(row.PC2), 4),
            "label": int(row.label),
            "cluster_kmeans": int(row.cluster),
            "cluster_jerarquico": int(row.cluster_jerarquico),
            "text": _truncar(row.text),
        }
        for idx, row in df.iterrows()
    ]

    # ---- Distribución de clases ----
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["label"].value_counts().sort_index()
    ax.bar(["Negativo", "Positivo"], counts.values, color=["#E74C3C", "#2E86AB"])
    for k, v in enumerate(counts.values):
        ax.text(k, v + 5, str(v), ha="center")
    ax.set_title("Distribución de clases (muestra usada en PCA)")
    plt.tight_layout()
    plt.savefig(f"{FIGS_DIR}/09_distribucion_clases.png", dpi=150)
    plt.close()
    results["distribucion_clases"] = {"negativo": int(counts.get(0, 0)), "positivo": int(counts.get(1, 0))}

    # ---- Guarda resultados donde corre el script (p.ej. dentro de dashboard/) ----
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ---- Copia automática a la carpeta padre (../figs, ../results.json) ----
    # Así, si corres "python pipeline_sentiment140.py" a mano desde dentro de
    # dashboard/, igual queda listo para app.py (que espera figs en
    # BASE.parent/figs) sin tener que apretar el botón "Correr pipeline".
    try:
        import shutil
        parent_figs = os.path.join("..", "figs")
        os.makedirs(parent_figs, exist_ok=True)
        for fname in os.listdir(FIGS_DIR):
            shutil.copy(os.path.join(FIGS_DIR, fname), os.path.join(parent_figs, fname))
        with open(os.path.join("..", "results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[OK] Copia adicional en: {os.path.abspath(parent_figs)}/")
    except Exception as e:
        print(f"[AVISO] No pude copiar a la carpeta padre ({e}) — no es crítico, "
              f"la app también puede usar el botón 'Correr pipeline'.")

    print(f"\n[OK] Imágenes guardadas en: ./{FIGS_DIR}/")
    print(f"[OK] results.json guardado en: ./{RESULTS_PATH}")
    print("[OK] Ya puedes correr 'python app.py' (desde dashboard/) y abrir http://localhost:5000\n")

    return results


if __name__ == "__main__":
    main()
