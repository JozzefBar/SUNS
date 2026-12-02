import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from preprocessing import PLOTS_DIR, add_title, load_images, prepare_data
from features import load_features

PCA_COMPONENTS = 50
# silhouette je pri vsetkych k nizke (0,08 az 0,14), k = 6 ma lokalne maximum a zhluky sa daju popisat
K = 6
IMAGES_PER_CLUSTER = 8


def choose_k(X):
    rows = []
    for k in range(2, 13):
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        rows.append({"k": k, "inertia": kmeans.inertia_, "silhouette": silhouette_score(X, kmeans.labels_)})
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(table["k"], table["inertia"], "o-")
    axes[0].set_ylabel("inertia (súčet štvorcov vzdialeností)")
    axes[1].plot(table["k"], table["silhouette"], "o-")
    axes[1].set_ylabel("silhouette skóre")
    for ax in axes:
        ax.axvline(K, color="gray", linestyle="--", label=f"zvolené k = {K}")
        ax.set_xlabel("počet zhlukov k")
        ax.legend()
    add_title(fig, "Výber počtu zhlukov K-means", f"príznaky EfficientNet-B0 zmenšené PCA na {PCA_COMPONENTS} komponentov")
    plt.savefig(PLOTS_DIR / "clusters_k.png", dpi=150)
    plt.close()


def plot_cluster_images(images, labels, calories):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(K, IMAGES_PER_CLUSTER, figsize=(16, 2.1 * K))
    for cluster in range(K):
        members = np.flatnonzero(labels == cluster)
        for ax, i in zip(axes[cluster], rng.choice(members, IMAGES_PER_CLUSTER, replace=False)):
            ax.imshow(images[i])
            ax.set_title(f"{calories[i]:.0f} kcal", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[cluster, 0].set_ylabel(f"zhluk {cluster}", fontsize=11)
    add_title(fig, "Náhodné obrázky z každého zhluku")
    plt.savefig(PLOTS_DIR / "clusters_images.png", dpi=110)
    plt.close()


def plot_mean_images(images, labels, profile):
    fig, axes = plt.subplots(2, (K + 1) // 2, figsize=(4 * ((K + 1) // 2), 8.4))
    for cluster, ax in zip(range(K), axes.flat):
        # priemer cez vsetky obrazky zhluku, pixel po pixeli a kanal po kanali
        ax.imshow(images[labels == cluster].mean(axis=0).astype(np.uint8))
        ax.set_title(f"zhluk {cluster}: {profile.loc[cluster, 'obrazkov']} obr., "
                     f"{profile.loc[cluster, 'priemer kcal']:.0f} kcal")
        ax.axis("off")
    add_title(fig, "Priemerný obrázok každého zhluku", "nad obrázkom počet obrázkov a priemerná kalorická hodnota zhluku")
    plt.savefig(PLOTS_DIR / "clusters_mean.png", dpi=150)
    plt.close()


def cluster_features():
    df = prepare_data()
    features = load_features().loc[df.index]
    # zhlukujem iba priznaky, kalorie su az na porovnanie zhlukov
    X = StandardScaler().fit_transform(features.filter(regex=r"^f\d+$"))
    pca = PCA(n_components=PCA_COMPONENTS, random_state=0).fit(X)
    X = pca.transform(X)
    print(f"PCA {PCA_COMPONENTS} komponentov vysvetli {pca.explained_variance_ratio_.sum():.1%} variancie")

    choose_k(X)
    labels = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(X)
    calories = df["total_calories"].values
    profile = (pd.DataFrame({"zhluk": labels, "kcal": calories}).groupby("zhluk")["kcal"]
               .agg(obrazkov="size", **{"priemer kcal": "mean", "median kcal": "median", "odchylka kcal": "std"}))
    print(profile.round(1).to_string())
    print(f"cely dataset: priemer {calories.mean():.1f}, median {np.median(calories):.1f}")

    images = load_images()[df.index]
    plot_cluster_images(images, labels, calories)
    plot_mean_images(images, labels, profile)
    return labels


if __name__ == "__main__":
    cluster_features()
