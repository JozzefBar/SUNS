import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor, plot_tree


# 1. Priprava dat


TASK_DIR = Path(__file__).parent
PLOTS_DIR = TASK_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# hodnoty senzorov a pocasia, ked chybaju, chybaju vsetky naraz
MEASUREMENTS = ["sensor_co", "sensor_nmhc", "sensor_nox", "sensor_no2", "sensor_o3", "temperature", "humidity"]
# popis stlpca v zadani: teplota -5 az 40 °C, pod -5 nic nie je (minimum -1.9), preto len horna hranica
MAX_TEMPERATURE = 40


def add_title(fig, title, subtitle=None):
    # tucny nadpis grafu, pod nim normalnym pismom podnadpis
    fig.suptitle(title, fontweight="bold", y=0.985)
    if subtitle is not None:
        fig.text(0.5, 0.9, subtitle, ha="center", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9 if subtitle is not None else 0.96))


def load_data():
    return pd.read_csv(TASK_DIR / "air_quality.csv")


def remove_outliers(df):
    df = df.drop_duplicates()   # 150 riadkov, rovnaky instant aj vsetky hodnoty
    # ~(x > 40) necha aj NaN, tie riesim zvlast
    df = df[~(df["temperature"] > MAX_TEMPERATURE)]   # 59 riadkov
    return df


def handle_missing(df):
    # instant je len identifikator, datum ma 391 roznych hodnot a mesiac aj den v tyzdni su z neho uz vytiahnute
    df = df.drop(columns=["instant", "date"])
    # riadky bez merani senzorov a riadky bez co (cielovu hodnotu nema zmysel vymyslat)
    return df.dropna()


def encode(df):
    # one-hot: 4 rocne obdobia = 4 stlpce 0/1
    return pd.get_dummies(df, columns=["season"], dtype=int)


def prepare_data():
    return encode(handle_missing(remove_outliers(load_data())))


def split_data(df, test_size=0.2, seed=42):
    # najprv rozdelim riadky na trenovacie a testovacie, potom kazdu cast na vstupy X a vystup y
    train, test = train_test_split(df, test_size=test_size, random_state=seed)
    X_train, y_train = train.drop(columns="co"), train["co"]
    X_test, y_test = test.drop(columns="co"), test["co"]
    return X_train, X_test, y_train, y_test


def scale(X_train, X_test):
    # priemer a odchylka sa pocitaju len z trenovacich dat, vystup co sa neskaluje
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test)


def explore_data():
    # kontrolne vypisy a graf, podla ktorych som nastavil cistenie dat
    df = load_data()
    print(df.shape)
    df.info()
    print(df.describe().T.to_string())

    print("\n--- duplikaty ---")
    print("rovnake riadky:", df.duplicated().sum())
    print("opakovany instant:", df["instant"].duplicated().sum())
    df = df.drop_duplicates()

    print("\n--- kontrola stlpcov ---")
    dates = pd.to_datetime(df["date"])
    print("roznych datumov:", df["date"].nunique(), "od", dates.min().date(), "do", dates.max().date())
    print("mesiac nesedi s datumom:", (dates.dt.month != df["month"]).sum())
    print("den v tyzdni nesedi s datumom:", ((dates.dt.dayofweek + 1) % 7 != df["weekday"]).sum())   # 0 = nedela
    print(pd.crosstab(df["month"], df["season"]))

    print("\n--- outliery ---")
    for col in MEASUREMENTS + ["co"]:
        print(f"{col}: {df[col].min()} az {df[col].max()}")
    print("teplota nad 40 °C:", (df["temperature"] > MAX_TEMPERATURE).sum())
    hot = df[df["temperature"] > MAX_TEMPERATURE]
    print("mesiace s teplotou nad 40 °C:", hot["month"].value_counts().to_dict())
    print("hodiny:", hot["hour"].min(), "az", hot["hour"].max(), "| najvyssia vlhkost:", hot["humidity"].max())

    # zoradene hodnoty, hladam skok
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col in zip(axes, ["co", "temperature"]):
        values = df[col].dropna().sort_values().values[-200:]
        ax.plot(values, ".")
        if col == "temperature":
            # cervena ciara = hranica z popisu, cervene body = odstranene hodnoty
            removed = values > MAX_TEMPERATURE
            ax.plot(removed.nonzero()[0], values[removed], ".", color="red")
            ax.axhline(MAX_TEMPERATURE, color="red", linestyle="--",
                       label=f"hranica {MAX_TEMPERATURE} °C, odstránených {removed.sum()}")
            ax.legend(loc="upper left")
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("poradie (200 najväčších hodnôt)")
        print(col, df[col].nlargest(15).tolist())
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "outliers_sorted.png", dpi=150)
    plt.close()

    df = remove_outliers(load_data())
    print("po odstraneni duplikatov a outlierov:", len(df))
    # pravidlo IQR pre co len ako kontrola, co nemazem
    q1, q3 = df["co"].quantile([0.25, 0.75])
    limit = q3 + 1.5 * (q3 - q1)
    print(f"IQR hranica pre co: {limit:.1f}, nad nou {(df['co'] > limit).sum()} hodin")

    print("\n--- chybajuce hodnoty ---")
    missing = df.isna().sum()
    print(pd.DataFrame({"pocet": missing, "percent": (missing / len(df) * 100).round(2)})[missing > 0])
    no_measurements = df[MEASUREMENTS].isna().all(axis=1)
    print("riadky bez vsetkych merani:", no_measurements.sum(),
          "| chyba len cast merani:", (df[MEASUREMENTS].isna().any(axis=1) & ~no_measurements).sum())
    print("riadky bez co:", df["co"].isna().sum(), "| z toho aj bez merani:", (df["co"].isna() & no_measurements).sum())

    df = handle_missing(df)
    print("po odstraneni chybajucich hodnot:", df.shape, f"{len(df) / len(load_data()) * 100:.1f} % povodnych dat")
    print("stlpce po kodovani:", encode(df).columns.tolist())


def check_split():
    # rozdelenie a skalovanie, kontrolne vypisy
    X_train, X_test, y_train, y_test = split_data(prepare_data())
    print("train:", X_train.shape, "test:", X_test.shape)
    X_train_scaled, X_test_scaled = scale(X_train, X_test)
    print("priemer train po skalovani:", X_train_scaled.mean(axis=0).round(2))
    print("odchylka train po skalovani:", X_train_scaled.std(axis=0).round(2))
    print("priemer test po skalovani:", X_test_scaled.mean(axis=0).round(2))
    print(f"co train: priemer {y_train.mean():.2f}, odchylka {y_train.std():.2f} | test: priemer {y_test.mean():.2f}")


# 2. Modely


# popis nastavenia -> model, nevypisane parametre su predvolene
TREE_EXPERIMENTS = {
    "bez obmedzenia": DecisionTreeRegressor(random_state=0),
    "max_depth = 3": DecisionTreeRegressor(max_depth=3, random_state=0),
    "max_depth = 5": DecisionTreeRegressor(max_depth=5, random_state=0),
    "max_depth = 8": DecisionTreeRegressor(max_depth=8, random_state=0),
    "max_depth = 10": DecisionTreeRegressor(max_depth=10, random_state=0),
    "max_depth = 15": DecisionTreeRegressor(max_depth=15, random_state=0),
    "min_samples_leaf = 10": DecisionTreeRegressor(min_samples_leaf=10, random_state=0),
    "min_samples_leaf = 20": DecisionTreeRegressor(min_samples_leaf=20, random_state=0),
    "min_samples_leaf = 50": DecisionTreeRegressor(min_samples_leaf=50, random_state=0),
    # delenie sa spravi len ked znizi chybu aspon o tuto hodnotu
    "min_impurity_decrease = 0.001": DecisionTreeRegressor(min_impurity_decrease=0.001, random_state=0),
    # post-pruning: najprv cely strom, potom odreze vetvy, ktore chybu znizuju menej nez ccp_alpha
    "ccp_alpha = 0.001": DecisionTreeRegressor(ccp_alpha=0.001, random_state=0),
    "ccp_alpha = 0.01": DecisionTreeRegressor(ccp_alpha=0.01, random_state=0),
}

FOREST_EXPERIMENTS = {
    "50 stromov": RandomForestRegressor(n_estimators=50, random_state=0, n_jobs=-1),
    "100 stromov": RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1),
    "300 stromov": RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1),
    "100 stromov, max_features = sqrt": RandomForestRegressor(max_features="sqrt", random_state=0, n_jobs=-1),
    "100 stromov, max_features = 0.5": RandomForestRegressor(max_features=0.5, random_state=0, n_jobs=-1),
    "100 stromov, min_samples_leaf = 5": RandomForestRegressor(min_samples_leaf=5, random_state=0, n_jobs=-1),
    "100 stromov, max_depth = 10": RandomForestRegressor(max_depth=10, random_state=0, n_jobs=-1),
    # kriterialna funkcia: absolutna chyba namiesto stvorca
    "100 stromov, criterion = absolute_error": RandomForestRegressor(criterion="absolute_error", random_state=0, n_jobs=-1),
}

SVR_EXPERIMENTS = {
    "lineárne jadro, C = 1": SVR(kernel="linear"),
    "RBF, C = 0.1": SVR(C=0.1),
    "RBF, C = 1": SVR(C=1),
    "RBF, C = 10": SVR(C=10),
    "RBF, C = 100": SVR(C=100),
    "RBF, C = 300": SVR(C=300),
    "RBF, C = 10, epsilon = 0.3": SVR(C=10, epsilon=0.3),
    "RBF, C = 10, gamma = 0.01": SVR(C=10, gamma=0.01),
    "RBF, C = 10, gamma = 0.5": SVR(C=10, gamma=0.5),
    "polynomiálne jadro, stupeň 2, C = 10": SVR(kernel="poly", degree=2, C=10),
    "polynomiálne jadro, stupeň 3, C = 10": SVR(kernel="poly", degree=3, C=10),
    # coef0 = 1 prida do jadra aj cleny nizsieho stupna
    "polynomiálne jadro, stupeň 2, C = 10, coef0 = 1": SVR(kernel="poly", degree=2, C=10, coef0=1),
}


def evaluate(model, X_train, X_test, y_train, y_test):
    result = {}
    for name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        prediction = model.predict(X)
        result[f"MSE {name}"] = mean_squared_error(y, prediction)
        result[f"RMSE {name}"] = result[f"MSE {name}"] ** 0.5
        result[f"R2 {name}"] = r2_score(y, prediction)
    return result


def run_experiments(experiments, X_train, X_test, y_train, y_test):
    # natrenuje vsetky nastavenia, najlepsie je to s najvyssim R2 na testovacej mnozine
    rows = []
    for label, model in experiments.items():
        start = time.time()
        model.fit(X_train, y_train)
        seconds = time.time() - start
        rows.append({"nastavenie": label, **evaluate(model, X_train, X_test, y_train, y_test), "cas (s)": seconds})
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    best = table.loc[table["R2 test"].idxmax(), "nastavenie"]
    print("najlepsie:", best)
    return experiments[best], best


def residual_summary(model, X_test, y_test):
    # cisla k rozboru rezidualov na testovacej mnozine
    prediction = model.predict(X_test)
    residuals = y_test - prediction
    high = y_test > 5
    print(f"priemer {residuals.mean():.3f}, chyb nad 1 mg/m3: {(residuals.abs() > 1).sum()},"
          f" co nad 5: {high.sum()} hodin s priemernym rezidualom {residuals[high].mean():.2f}")
    low, top = prediction < 2, prediction > 4
    print(f"RMSE pri predikcii pod 2: {(residuals[low] ** 2).mean() ** 0.5:.3f},"
          f" nad 4: {(residuals[top] ** 2).mean() ** 0.5:.3f}")
    print(f"zapornych predikcii: {(prediction < 0).sum()}, najmensia {prediction.min():.2f}")


def plot_residuals(model, X_train, X_test, y_train, y_test, filename, title, subtitle):
    # vlavo rezidualy voci predikcii, vpravo ich rozdelenie, hore trenovacia a dole testovacia mnozina
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col")
    axes[1, 0].sharey(axes[0, 0])
    for ax in axes[0]:
        ax.tick_params(labelbottom=True)  # sharex inak skryje cisla na osi x pri hornych grafoch
    for row, name, X, y in [(0, "trénovacia", X_train, y_train), (1, "testovacia", X_test, y_test)]:
        prediction = model.predict(X)
        residuals = y - prediction
        axes[row, 0].scatter(prediction, residuals, s=5, alpha=0.3)
        axes[row, 0].axhline(0, color="red", linestyle="--")
        axes[row, 0].set_ylabel("reziduál (mg/m³)")
        axes[row, 0].set_title(f"{name} množina: reziduál podľa predikcie")
        axes[row, 1].hist(residuals, bins=60)
        axes[row, 1].axvline(0, color="red", linestyle="--")
        axes[row, 1].set_ylabel("počet hodín")
        axes[row, 1].set_title(f"{name} množina: rozdelenie reziduálov, RMSE {residuals.pow(2).mean() ** 0.5:.3f}")
    axes[1, 0].set_xlabel("predikovaná koncentrácia CO (mg/m³)")
    axes[1, 1].set_xlabel("reziduál = skutočná − predikovaná hodnota (mg/m³)")
    add_title(fig, title, subtitle)
    plt.savefig(PLOTS_DIR / filename, dpi=150)
    plt.close()


def plot_small_tree(X_train_raw, X_test_raw, y_train, y_test):
    # strom na neskalovanych datach, aby boli prahy v povodnych jednotkach,
    # skalovanie poradie hodnot nemeni, takze strom robi rovnake delenia
    tree = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_train_raw, y_train)
    result = evaluate(tree, X_train_raw, X_test_raw, y_train, y_test)
    print("maly strom:", {key: round(value, 3) for key, value in result.items()})
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(tree, feature_names=X_train_raw.columns.tolist(), filled=True, rounded=True,
              impurity=False, precision=2, fontsize=11, ax=ax)
    add_title(fig, "Rozhodovací strom s hĺbkou 3",
              f"R² train {result['R2 train']:.3f}, R² test {result['R2 test']:.3f} | "
              "value = priemerná koncentrácia CO v uzle (mg/m³), samples = počet trénovacích hodín")
    plt.savefig(PLOTS_DIR / "tree_depth3.png", dpi=150)
    plt.close()


def plot_importance(model, features):
    importance = pd.Series(model.feature_importances_, index=features).sort_values()
    print(importance.iloc[::-1].round(3).to_string())
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(importance.index, importance.values, color="seagreen")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, importance.max() * 1.15)
    ax.set_xlabel("dôležitosť (súčet je 1)")
    add_title(fig, "Dôležitosť vstupných parametrov v náhodnom lese")
    plt.savefig(PLOTS_DIR / "forest_importance.png", dpi=150)
    plt.close()


def plot_comparison(table):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, label in [(axes[0], "R2", "R²"), (axes[1], "RMSE", "RMSE (mg/m³)")]:
        part = table.set_index("model")[[f"{metric} train", f"{metric} test"]]
        part.columns = ["trénovacia", "testovacia"]
        part.plot.bar(ax=ax, rot=0, color=["lightsteelblue", "darkred"])
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=9)
        ax.set_ylabel(label)
        ax.set_xlabel("")
        ax.set_ylim(0, part.values.max() * 1.15)
    add_title(fig, "Porovnanie modelov", "najlepšie nastavenie každého modelu")
    plt.savefig(PLOTS_DIR / "model_comparison.png", dpi=150)
    plt.close()


def train_models():
    X_train_raw, X_test_raw, y_train, y_test = split_data(prepare_data())
    X_train, X_test = scale(X_train_raw, X_test_raw)
    data = (X_train, X_test, y_train, y_test)

    # model, ktory vzdy predpovie priemer trenovacich dat, ma R2 priblizne 0
    mean_prediction = [y_train.mean()] * len(y_test)
    print(f"vzdy priemer: RMSE test {mean_squared_error(y_test, mean_prediction) ** 0.5:.3f},"
          f" R2 test {r2_score(y_test, mean_prediction):.3f}")

    print("\n--- rozhodovaci strom ---")
    best_tree, tree_label = run_experiments(TREE_EXPERIMENTS, *data)
    for label, tree in TREE_EXPERIMENTS.items():
        print(f"{label}: hlbka {tree.get_depth()}, listov {tree.get_n_leaves()}")
    plot_small_tree(X_train_raw, X_test_raw, y_train, y_test)

    print("\n--- nahodny les ---")
    best_forest, forest_label = run_experiments(FOREST_EXPERIMENTS, *data)
    plot_importance(best_forest, X_train_raw.columns)

    print("\n--- SVM ---")
    best_svr, svr_label = run_experiments(SVR_EXPERIMENTS, *data)
    # trenovacie rezidualy SVR vzhladom na pasmo epsilon = 0.1 (libsvm ma toleranciu 0.001)
    train_residuals = (y_train - best_svr.predict(X_train)).abs()
    print(f"SVR train: v pasme {(train_residuals <= 0.101).mean():.1%},"
          f" na okraji pasma {((train_residuals - 0.1).abs() <= 0.001).mean():.1%}")

    print("\n--- porovnanie ---")
    rows = []
    for name, model, label, filename in [("rozhodovací strom", best_tree, tree_label, "residuals_tree.png"),
                                         ("náhodný les", best_forest, forest_label, "residuals_forest.png"),
                                         ("SVM (SVR)", best_svr, svr_label, "residuals_svr.png")]:
        rows.append({"model": name, "nastavenie": label, **evaluate(model, *data)})
        plot_residuals(model, *data, filename, f"Reziduály: {name}", label)
        print(name, end=": ")
        residual_summary(model, X_test, y_test)
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    plot_comparison(table)


# 3. Redukcia dimenzie


# senzor s najvyssou kladnou koreláciou s co (0.92), senzor so zapornou (-0.70) a hodina dna (0.36)
RAW_FEATURES = ["sensor_nmhc", "sensor_nox", "hour"]


def plot_3d(points, co, labels, filename, title, subtitle=None, view=(30, -60)):
    # body s vysokym co kreslim az nakoniec, aby ich neprekryli tie s nizkym
    order = np.argsort(co)
    points, co = points[order], co[order]
    fig = plt.figure(figsize=(9, 7.5))
    ax = fig.add_subplot(projection="3d")
    dots = ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=co, cmap="viridis", s=3, alpha=0.6)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_zlabel(labels[2])
    ax.view_init(*view)   # vyska a otocenie pohladu v stupnoch
    fig.colorbar(dots, ax=ax, shrink=0.6, pad=0.12, label="koncentrácia CO (mg/m³)")
    add_title(fig, title, subtitle)
    plt.savefig(PLOTS_DIR / filename, dpi=150)
    plt.close()


def run_pca(X_train, features):
    # PCA sa uci len na trenovacich datach, rovnako ako scaler
    pca = PCA(n_components=3).fit(X_train)
    ratio = pca.explained_variance_ratio_
    print("vysvetlena variancia:", ratio.round(3), "spolu:", ratio.sum().round(3))
    # loadingy: kolko kazdy povodny priznak prispieva do komponentu
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=["PC1", "PC2", "PC3"])
    print(loadings.round(2).to_string())
    return pca


def reduce_dimensions():
    df = prepare_data()
    print("--- 3 povodne priznaky pred normalizaciou ---")
    plot_3d(df[RAW_FEATURES].values, df["co"].values, ["sensor_nmhc", "sensor_nox", "hodina"],
            "scatter3d_raw.png", "Pôvodné príznaky pred normalizáciou", "farba = koncentrácia CO",
            view=(10, -100))   # zboku, aby bola os hodin zvisla a sensor_nmhc vodorovne
    # cisla k rozboru grafu
    print(df.groupby(pd.cut(df["sensor_nmhc"], [0, 750, 1000, 1250, 1500, 1750, 2500]), observed=True)["co"]
          .agg(["mean", "count"]).round(2).to_string())
    print(f"co pri sensor_nox nad 1500: {df.loc[df['sensor_nox'] > 1500, 'co'].mean():.2f},"
          f" pod 800: {df.loc[df['sensor_nox'] < 800, 'co'].mean():.2f}")
    print(df.groupby("hour")["co"].mean().round(2).to_string())

    print("\n--- PCA na 3 komponenty ---")
    X_train_raw, X_test_raw, y_train, y_test = split_data(df)
    X_train, X_test = scale(X_train_raw, X_test_raw)
    pca = run_pca(X_train, X_train_raw.columns)
    train_components = pca.transform(X_train)
    season = X_train_raw.filter(like="season").idxmax(axis=1).values
    print(pd.DataFrame(train_components, columns=["PC1", "PC2", "PC3"]).groupby(season).mean().round(2).to_string())
    print("korelacia komponentov s co (train):",
          [round(np.corrcoef(train_components[:, i], y_train)[0, 1], 2) for i in range(3)])
    # do grafu idu vsetky hodiny, trenovacie aj testovacie
    components = pca.transform(np.vstack([X_train, X_test]))
    co = pd.concat([y_train, y_test]).values
    ratio = pca.explained_variance_ratio_
    plot_3d(components, co, [f"PC{i + 1} ({ratio[i]:.1%})" for i in range(3)],
            "scatter3d_pca.png", "PCA: normalizované vstupy bez CO zmenšené na 3 komponenty",
            f"komponenty spolu vysvetľujú {ratio.sum():.1%} variancie, farba = koncentrácia CO", view=(20, -60))


# 4. Vyber priznakov


# najlepsi model z casti 2
BEST_MODEL = "SVR, RBF, C = 100"
MIN_TARGET_CORR = 0.3    # priznak musi mat s co aspon takuto koreláciu (v absolutnej hodnote)
MAX_MUTUAL_CORR = 0.85   # dva priznaky s vyssou vzajomnou koreláciou nesu skoro to iste
IMPORTANCE_SHARE = 0.95  # podiel dolezitosti z lesa, ktory musia vybrane priznaky pokryt
PCA_VARIANCE = 0.95      # podiel variancie, ktory musia pokryt komponenty PCA


def select_by_correlation(X_train_raw, y_train):
    # korelacie len z trenovacich dat
    corr = X_train_raw.assign(co=y_train).corr()
    target = corr["co"].drop("co").abs().sort_values(ascending=False)
    print(target.round(2).to_string())
    selected = target[target >= MIN_TARGET_CORR].index.tolist()
    # zo silno korelovanej dvojice necham ten priznak, ktory ma vyssiu koreláciu s co
    without_pairs = []
    for feature in selected:
        if all(abs(corr.loc[feature, kept]) <= MAX_MUTUAL_CORR for kept in without_pairs):
            without_pairs.append(feature)
    plot_correlation(corr)
    return selected, without_pairs


def plot_correlation(corr):
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True,
                annot_kws={"size": 8}, ax=ax)
    add_title(fig, "Korelačná matica (trénovacia množina)")
    plt.savefig(PLOTS_DIR / "correlation_matrix.png", dpi=150)
    plt.close()


def select_by_importance(X_train, y_train, features):
    # rovnaky les ako najlepsi v casti 2
    forest = RandomForestRegressor(max_features="sqrt", random_state=0, n_jobs=-1).fit(X_train, y_train)
    importance = pd.Series(forest.feature_importances_, index=features).sort_values(ascending=False)
    cumulative = importance.cumsum()
    print(pd.DataFrame({"dolezitost": importance, "kumulativne": cumulative}).round(3).to_string())
    # najdolezitejsie priznaky, kym spolu nedaju aspon 95 % dolezitosti
    count = (cumulative < IMPORTANCE_SHARE).sum() + 1
    return importance.index[:count].tolist()


def plot_pca_variance(X_train):
    cumulative = PCA().fit(X_train).explained_variance_ratio_.cumsum()
    count = (cumulative < PCA_VARIANCE).sum() + 1
    print("kumulativna variancia:", cumulative.round(3))
    fig, ax = plt.subplots(figsize=(9, 5))
    components = range(1, len(cumulative) + 1)
    ax.plot(components, cumulative, "o-")
    ax.axhline(PCA_VARIANCE, color="red", linestyle="--", label=f"{PCA_VARIANCE:.0%} variancie")
    ax.axvline(count, color="gray", linestyle=":", label=f"{count} komponentov")
    ax.set_xticks(list(components))
    ax.set_xlabel("počet komponentov")
    ax.set_ylabel("kumulatívna vysvetlená variancia")
    ax.legend(loc="lower right")
    add_title(fig, "PCA: vysvetlená variancia podľa počtu komponentov")
    plt.savefig(PLOTS_DIR / "pca_variance.png", dpi=150)
    plt.close()


def plot_residuals_comparison(results):
    # hore trenovacia, dole testovacia mnozina, kazdy stlpec jedna mnozina priznakov
    fig, axes = plt.subplots(2, len(results), figsize=(4.2 * len(results), 7.5), sharex=True, sharey=True)
    for ax in axes[0]:
        ax.tick_params(labelbottom=True)  # cisla na osi x aj pri hornych grafoch
    for col, (label, model, data) in enumerate(results):
        X_train, X_test, y_train, y_test = data
        for row, name, X, y in [(0, "train", X_train, y_train), (1, "test", X_test, y_test)]:
            prediction = model.predict(X)
            residuals = y - prediction
            ax = axes[row, col]
            ax.scatter(prediction, residuals, s=4, alpha=0.3)
            ax.axhline(0, color="red", linestyle="--")
            ax.set_title(f"{label}\n{name}, RMSE {residuals.pow(2).mean() ** 0.5:.3f}", fontsize=10)
        axes[1, col].set_xlabel("predikovaná koncentrácia CO (mg/m³)")
    axes[0, 0].set_ylabel("reziduál (mg/m³)")
    axes[1, 0].set_ylabel("reziduál (mg/m³)")
    add_title(fig, "Reziduály SVR pri rôznych množinách príznakov", BEST_MODEL)
    plt.savefig(PLOTS_DIR / "residuals_selection.png", dpi=150)
    plt.close()


def select_features():
    X_train_raw, X_test_raw, y_train, y_test = split_data(prepare_data())
    X_train, X_test = scale(X_train_raw, X_test_raw)
    features = X_train_raw.columns

    print("--- (a) korelacna matica ---")
    corr_selected, corr_without_pairs = select_by_correlation(X_train_raw, y_train)
    print("|r| s co >= 0.3:", corr_selected)
    print("bez silno korelovanych dvojic:", corr_without_pairs)

    print("\n--- (b) dolezitost z nahodneho lesa ---")
    importance_selected = select_by_importance(X_train, y_train, features)
    print("vybrane:", importance_selected)

    print("\n--- (c) PCA podla variancie ---")
    plot_pca_variance(X_train)
    pca = PCA(n_components=PCA_VARIANCE).fit(X_train)
    print("pocet komponentov:", pca.n_components_)
    no_season = [column for column in features if not column.startswith("season")]

    # kazda mnozina sa skaluje znova, scaler aj PCA su nastavene len na trenovacich datach
    variants = [
        ("všetky príznaky", scale(X_train_raw, X_test_raw)),
        ("korelácia s co", scale(X_train_raw[corr_selected], X_test_raw[corr_selected])),
        ("korelácia s co, bez dvojíc",
         scale(X_train_raw[corr_without_pairs], X_test_raw[corr_without_pairs])),
        ("dôležitosť z lesa", scale(X_train_raw[importance_selected], X_test_raw[importance_selected])),
        ("PCA 95 % variancie", (pca.transform(X_train), pca.transform(X_test))),
        # obdobie je dane mesiacom (cast 1.4), skusam, ci ho model potrebuje
        ("bez ročného obdobia", scale(X_train_raw[no_season], X_test_raw[no_season])),
    ]

    print(f"\n--- {BEST_MODEL} na zmensenych mnozinach ---")
    rows, results = [], []
    for label, (X_tr, X_te) in variants:
        model = SVR(C=100).fit(X_tr, y_train)
        data = (X_tr, X_te, y_train, y_test)
        rows.append({"mnozina": label, "vstupov": X_tr.shape[1], **evaluate(model, *data),
                     "test rezidual < -1.5": (y_test - model.predict(X_te) < -1.5).sum()})
        if label not in ("korelácia s co, bez dvojíc", "bez ročného obdobia"):
            results.append((label, model, data))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    plot_residuals_comparison(results)


# 5.1 EDA (nepovinne)


SEASONS = ["winter", "spring", "summer", "autumn"]


def eda():
    # data bez duplikatov a outlierov, este s chybajucimi hodnotami a so slovnym rocnym obdobim
    df = remove_outliers(load_data())
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    # 1. co podla hodiny, pracovny den a vikend (0 = nedela, 6 = sobota)
    weekend = df["weekday"].isin([0, 6]).map({False: "pracovný deň", True: "víkend"})
    by_hour = df.groupby([df["hour"], weekend])["co"].mean().unstack()
    print(by_hour.round(2).to_string())
    by_hour.plot(ax=axes[0, 0], marker="o", markersize=3)
    axes[0, 0].set_title("1. Priemerné CO podľa hodiny dňa")
    axes[0, 0].set_xlabel("hodina")
    axes[0, 0].set_ylabel("CO (mg/m³)")
    axes[0, 0].legend(title="")

    # 2. rozdelenie co podla mesiaca
    print(df.groupby("month")["co"].median().round(2).to_string())
    sns.boxplot(data=df, x="month", y="co", color="lightsteelblue", fliersize=1.5, ax=axes[0, 1])
    axes[0, 1].set_title("2. Rozdelenie CO podľa mesiaca")
    axes[0, 1].set_xlabel("mesiac")
    axes[0, 1].set_ylabel("CO (mg/m³)")

    # 3. teplota a vlhkost, farba = rocne obdobie
    print("korelacia teplota a vlhkost:", round(df["temperature"].corr(df["humidity"]), 2))
    sns.scatterplot(data=df, x="temperature", y="humidity", hue="season", hue_order=SEASONS,
                    s=5, alpha=0.4, linewidth=0, ax=axes[0, 2])
    axes[0, 2].set_title("3. Teplota a vlhkosť podľa ročného obdobia")
    axes[0, 2].set_xlabel("teplota (°C)")
    axes[0, 2].set_ylabel("relatívna vlhkosť (%)")
    axes[0, 2].legend(title="obdobie", markerscale=3)

    # 4. podiel hodin bez nameraneho co v kazdom mesiaci
    missing = df["co"].isna().groupby(df["month"]).mean() * 100
    print(missing.round(1).to_string())
    axes[1, 0].bar(missing.index, missing.values, color="indianred")
    axes[1, 0].set_xticks(missing.index)
    axes[1, 0].set_title("4. Hodiny bez nameranej hodnoty CO")
    axes[1, 0].set_xlabel("mesiac")
    axes[1, 0].set_ylabel("podiel hodín (%)")

    # 5. odozva senzora no2 a teplota
    print("korelacia sensor_no2 a teplota:", round(df["sensor_no2"].corr(df["temperature"]), 2))
    axes[1, 1].hexbin(df["temperature"], df["sensor_no2"], gridsize=40, cmap="Blues", mincnt=1)
    axes[1, 1].set_title("5. Odozva senzora NO2 a teplota")
    axes[1, 1].set_xlabel("teplota (°C)")
    axes[1, 1].set_ylabel("sensor_no2")

    axes[1, 2].axis("off")
    add_title(fig, "EDA: päť vzťahov v dátach")
    plt.savefig(PLOTS_DIR / "eda.png", dpi=150)
    plt.close()


# 5.2 Zhlukovanie (nepovinne)


def choose_k(X_train):
    # zadanie chce aspon 3 zhluky, z k = 3 az 6 beriem to s najvyssim silhouette skore
    scores = {}
    for k in range(3, 7):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X_train)
        scores[k] = silhouette_score(X_train, labels)
        print(f"k = {k}: silhouette {scores[k]:.3f}")
    return max(scores, key=scores.get)


def plot_clusters(X_train, labels):
    # zhlukujem v 14 rozmeroch, do grafu idu 3 komponenty PCA
    points = PCA(n_components=3).fit_transform(X_train)
    fig = plt.figure(figsize=(9, 7.5))
    ax = fig.add_subplot(projection="3d")
    for cluster in np.unique(labels):
        part = points[labels == cluster]
        ax.scatter(part[:, 0], part[:, 1], part[:, 2], s=3, alpha=0.5, label=f"zhluk {cluster}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.legend(markerscale=4)
    add_title(fig, "Zhluky K-means v priestore prvých troch komponentov PCA",
              "zhlukovanie na 14 normalizovaných vstupoch bez CO, trénovacia množina")
    plt.savefig(PLOTS_DIR / "clusters_3d.png", dpi=150)
    plt.close()


def scores(y, prediction):
    return {"RMSE": mean_squared_error(y, prediction) ** 0.5, "R2": r2_score(y, prediction)}


def cluster_data():
    X_train_raw, X_test_raw, y_train, y_test = split_data(prepare_data())
    X_train, X_test = scale(X_train_raw, X_test_raw)

    k = choose_k(X_train)
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X_train)
    train_clusters = kmeans.labels_
    test_clusters = kmeans.predict(X_test)   # testovacie hodiny priradim k najblizsiemu stredu
    plot_clusters(X_train, train_clusters)

    # profil zhlukov: priemery povodnych hodnot, co sa do zhlukovania nepouzilo, je len na porovnanie
    profile = X_train_raw.assign(co=y_train).groupby(train_clusters).mean()
    profile.insert(0, "hodin", np.bincount(train_clusters))
    print(profile.round(2).T.to_string())

    # najlepsi model z casti 2 na vsetkych datach a zvlast pre kazdy zhluk
    global_model = SVR(C=100).fit(X_train, y_train)
    global_test = global_model.predict(X_test)
    cluster_train, cluster_test = np.zeros(len(y_train)), np.zeros(len(y_test))
    rows = []
    for cluster in range(k):
        tr, te = train_clusters == cluster, test_clusters == cluster
        model = SVR(C=100).fit(X_train[tr], y_train[tr])
        cluster_train[tr] = model.predict(X_train[tr])
        cluster_test[te] = model.predict(X_test[te])
        rows.append({"zhluk": cluster, "train": tr.sum(), "test": te.sum(),
                     **{f"jeden model {key}": value for key, value in scores(y_test[te], global_test[te]).items()},
                     **{f"model zhluku {key}": value for key, value in scores(y_test[te], cluster_test[te]).items()}})
    rows.append({"zhluk": "spolu", "train": len(y_train), "test": len(y_test),
                 **{f"jeden model {key}": value for key, value in scores(y_test, global_test).items()},
                 **{f"model zhluku {key}": value for key, value in scores(y_test, cluster_test).items()}})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("modely zhlukov na trenovacej mnozine:", {key: round(value, 3) for key, value in scores(y_train, cluster_train).items()})


# 5.3 Neuronova siet (nepovinne)


# (skryte vrstvy, rychlost ucenia), prve je zakladne nastavenie, ostatne menia jednu vec
EXPERIMENTS = [((64, 32), 0.001), ((32,), 0.001), ((128, 64), 0.001), ((64, 32), 0.01)]
PATIENCE = 20


class NetworkModel:
    # obal okolo siete, aby sa dala vyhodnotit rovnakymi funkciami ako modely zo sklearn
    def __init__(self, network):
        self.network = network

    def predict(self, X):
        self.network.eval()
        with torch.no_grad():
            return self.network(torch.tensor(X, dtype=torch.float32)).squeeze(1).numpy()


def build_network(input_size, hidden_layers):
    layers = []
    size = input_size
    for neurons in hidden_layers:
        layers += [nn.Linear(size, neurons), nn.ReLU()]
        size = neurons
    layers.append(nn.Linear(size, 1))   # linearny vystup, siet predpoveda priamo koncentraciu
    return nn.Sequential(*layers)


def train_network(X_train, y_train, X_val, y_val, hidden_layers, lr, epochs=500, batch_size=64):
    torch.manual_seed(0)
    X_train, X_val = torch.tensor(X_train, dtype=torch.float32), torch.tensor(X_val, dtype=torch.float32)
    y_train = torch.tensor(y_train.values, dtype=torch.float32)
    y_val = torch.tensor(y_val.values, dtype=torch.float32)
    network = build_network(X_train.shape[1], hidden_layers)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    loss_fn = nn.MSELoss()   # regresia: stredna kvadraticka chyba namiesto cross-entropy
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    history = []
    best_val_loss, best_weights, best_epoch = float("inf"), None, None
    for epoch in range(1, epochs + 1):
        network.train()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(network(X_batch).squeeze(1), y_batch)
            loss.backward()
            optimizer.step()

        network.eval()
        with torch.no_grad():
            train_loss = loss_fn(network(X_train).squeeze(1), y_train).item()
            val_loss = loss_fn(network(X_val).squeeze(1), y_val).item()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss, best_weights, best_epoch = val_loss, copy.deepcopy(network.state_dict()), epoch
        elif epoch - best_epoch >= PATIENCE:
            break   # EarlyStopping: validacna chyba sa 20 epoch nezlepsila

    network.load_state_dict(best_weights)   # vratim sa k vaham z najlepsej epochy
    return NetworkModel(network), pd.DataFrame(history), best_epoch


def describe(hidden_layers, lr):
    return f"skryté vrstvy {', '.join(str(neurons) for neurons in hidden_layers)}, rýchlosť učenia {lr:g}"


def plot_history(history, best_epoch, settings):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(history["epoch"], history["train_loss"], label="trénovacia")
    ax.plot(history["epoch"], history["val_loss"], label="validačná")
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"najlepšia epocha ({best_epoch})")
    ax.set_xlabel("epocha")
    ax.set_ylabel("MSE (mg/m³)²")
    ax.set_ylim(0, history["val_loss"].iloc[2:].max() * 1.1)
    ax.legend()
    add_title(fig, "Priebeh trénovania najlepšej neurónovej siete",
              f"{settings}, Adam, EarlyStopping (patience {PATIENCE})")
    plt.savefig(PLOTS_DIR / "nn_history.png", dpi=150)
    plt.close()


def neural_network_experiments():
    X_train_raw, X_test_raw, y_train, y_test = split_data(prepare_data())
    # validacnu mnozinu pre EarlyStopping odrezem z trenovacej (15 %), testovacia ostava rovnaka ako pri ostatnych modeloch
    X_fit_raw, X_val_raw, y_fit, y_val = train_test_split(X_train_raw, y_train, test_size=0.15, random_state=42)
    scaler = StandardScaler().fit(X_fit_raw)
    X_fit, X_val, X_test = (scaler.transform(X) for X in (X_fit_raw, X_val_raw, X_test_raw))
    print("train:", X_fit.shape, "val:", X_val.shape, "test:", X_test.shape)

    rows, runs = [], []
    for hidden_layers, lr in EXPERIMENTS:
        model, history, best_epoch = train_network(X_fit, y_fit, X_val, y_val, hidden_layers, lr)
        settings = describe(hidden_layers, lr)
        rows.append({"nastavenie": settings, "epoch": len(history), "najlepsia epocha": best_epoch,
                     "MSE val": history["val_loss"].min(), **evaluate(model, X_fit, X_test, y_fit, y_test)})
        runs.append((model, history, best_epoch, settings))
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))

    # najlepsia siet podla validacnej chyby, testovacia mnozina sa do vyberu nemiesa
    model, history, best_epoch, settings = runs[table["MSE val"].idxmin()]
    print("najlepsia:", settings)
    residuals = y_test - model.predict(X_test)
    print(f"test rezidualov v rozsahu +-0.5: {(residuals.abs() <= 0.5).mean():.1%}")
    plot_history(history, best_epoch, settings)
    plot_residuals(model, X_fit, X_test, y_fit, y_test, "residuals_nn.png", "Reziduály: neurónová sieť",
                   f"{settings}, najlepšia epocha {best_epoch}")


if __name__ == "__main__":
    steps = [("1. Priprava dat", explore_data),
             ("1.5 Rozdelenie a normalizacia", check_split),
             ("2. Modely", train_models),
             ("3. Redukcia dimenzie", reduce_dimensions),
             ("4. Vyber priznakov", select_features),
             ("5.1 EDA", eda),
             ("5.2 Zhlukovanie", cluster_data),
             ("5.3 Neuronova siet", neural_network_experiments)]
    for title, step in steps:
        print(f"\n\n########## {title} ##########")
        step()
