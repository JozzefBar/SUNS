import copy
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models
from PIL import Image, ImageOps
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits





# 1. Priprava dat


TASK_DIR = Path(__file__).parent
DATA_DIR = TASK_DIR / "data"
PLOTS_DIR = TASK_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# nech vypocty nezaberu cely procesor (10 jadier), siete bezia na GPU (mps)
torch.set_num_threads(4)
threadpool_limits(4)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# 640x480 zmensene 4x, pomer stran 4:3 ostava
IMAGE_HEIGHT, IMAGE_WIDTH = 120, 160
# jeden tanier ma 3 943 kcal a 3 051 g, dalsi najvacsi ma 1 324 kcal
MAX_CALORIES = 2000


def add_title(fig, title, subtitle=None):
    # tucny nadpis grafu, pod nim normalnym pismom podnadpis
    fig.suptitle(title, fontweight="bold", y=0.985)
    if subtitle is not None:
        fig.text(0.5, 0.92, subtitle, ha="center", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.91 if subtitle is not None else 0.96))


def load_metadata():
    # ostatne stlpce (hmotnost, tuky, ...) zadanie zakazuje pouzit ako vstup
    return pd.read_csv(DATA_DIR / "metadata.csv")[["file_name", "total_calories"]]


def prepare_data():
    df = load_metadata()
    return df[df["total_calories"] <= MAX_CALORIES]


def split_data(df, seed=42):
    # delim cele riadky, takze obrazok a jeho kalorie ostanu vzdy spolu, 70 / 15 / 15 %
    train, rest = train_test_split(df, test_size=0.3, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, random_state=seed)
    return train, val, test


def load_images():
    # vsetky obrazky zmensene raz dopredu a ulozene do .npy, PNG 640x480 by sa inak dekodovalo v kazdej epoche
    # poradie je rovnake ako v metadata.csv, takze index riadku = index obrazka
    path = DATA_DIR / f"images_{IMAGE_WIDTH}x{IMAGE_HEIGHT}.npy"
    if not path.exists():
        names = pd.read_csv(DATA_DIR / "metadata.csv")["file_name"]
        images = [np.asarray(Image.open(DATA_DIR / name).convert("RGB").resize((IMAGE_WIDTH, IMAGE_HEIGHT),
                                                                               Image.BILINEAR)) for name in names]
        np.save(path, np.stack(images))
    return np.load(path)


class FoodDataset(Dataset):
    # generator: vracia normalizovany obrazok (3 x 120 x 160) a jeho kalorie
    def __init__(self, images, calories, mean, std, augment=False):
        self.images = torch.from_numpy(images).permute(0, 3, 1, 2)   # N x 3 x V x S, uint8
        self.calories = torch.tensor(calories, dtype=torch.float32)
        self.mean, self.std = mean.view(3, 1, 1), std.view(3, 1, 1)
        self.augment = augment

    def __len__(self):
        return len(self.calories)

    def __getitem__(self, i):
        image = (self.images[i].float() / 255 - self.mean) / self.std
        if self.augment:
            # fotky su zhora, prevrateny tanier je stale rovnake jedlo s rovnakymi kaloriami
            if torch.rand(1) < 0.5:
                image = image.flip(2)
            if torch.rand(1) < 0.5:
                image = image.flip(1)
        return image, self.calories[i]


def channel_stats(images):
    # priemer a odchylka kazdeho farebneho kanala, len z trenovacich obrazkov
    pixels = torch.from_numpy(images).float().div(255).reshape(-1, 3)
    return pixels.mean(0), pixels.std(0)


def make_loaders(train, val, test, images, batch_size=32, augment=False):
    mean, std = channel_stats(images[train.index])

    def dataset(part, augment=False):
        return FoodDataset(images[part.index], part["total_calories"].values, mean, std, augment)

    # miesa sa len trenovacia mnozina, ostatne idu v poradi riadkov, aby predikcie sedeli s kaloriami
    return {"train": DataLoader(dataset(train, augment), batch_size=batch_size, shuffle=True),
            "train_eval": DataLoader(dataset(train), batch_size=128),
            "val": DataLoader(dataset(val), batch_size=128),
            "test": DataLoader(dataset(test), batch_size=128)}


def explore_data():
    print("--- obrazky ---")
    files = sorted((DATA_DIR / "images").glob("*.png"))
    print("pocet obrazkov:", len(files))
    sizes, modes = Counter(), Counter()
    for file in files:
        with Image.open(file) as image:   # cita sa len hlavicka, nie cely obrazok
            sizes[image.size] += 1
            modes[image.mode] += 1
    print("rozlisenie (sirka, vyska):", dict(sizes), "| farebny rezim:", dict(modes))

    print("\n--- metadata.csv ---")
    df = pd.read_csv(DATA_DIR / "metadata.csv")
    print(df.shape)
    df.info()
    print(df.describe().T.round(1).to_string())
    print("chybajuce hodnoty:", df.isna().sum().sum())
    print("opakovany file_name:", df["file_name"].duplicated().sum(), "| opakovane id:", df["id"].duplicated().sum())
    on_disk = {f"images/{file.name}" for file in files}
    listed = set(df["file_name"])
    print("obrazok bez zaznamu:", len(on_disk - listed), "| zaznam bez obrazka:", len(listed - on_disk))
    print("id sedi s nazvom suboru:", (df["file_name"] == "images/" + df["id"] + ".png").all())

    print("\n--- metadata.json (ingrediencie) ---")
    dishes = json.loads((DATA_DIR / "metadata.json").read_text())
    print("jedal:", len(dishes), "| kluce:", list(dishes[0].keys()), "| kluce ingrediencie:", list(dishes[0]["ingredients"][0].keys()))
    counts = pd.Series([len(dish["ingredients"]) for dish in dishes])
    print("ingredienci na jedlo:", counts.describe().round(1).to_dict())
    names = pd.Series([ingredient["name"] for dish in dishes for ingredient in dish["ingredients"]])
    print("roznych ingrediencii:", names.nunique())
    print("najcastejsie:", names.value_counts().head(15).to_dict())
    total = pd.Series({dish["id"]: sum(i["calories"] for i in dish["ingredients"]) for dish in dishes})
    print("najvacsi rozdiel suctu kalorii ingrediencii a total_calories:",
          round((total - df.set_index("id")["total_calories"]).abs().max(), 4))

    print("\n--- total_calories ---")
    calories = df["total_calories"]
    print("kvantily:", calories.quantile([0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]).round(1).to_dict())
    print("najvacsie:", df.nlargest(5, "total_calories")[["id", "total_calories", "total_mass"]].round(0).to_string(index=False))
    print("pod 10 kcal:", (calories < 10).sum())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(calories[calories <= MAX_CALORIES], bins=60)
    axes[0].set_xlabel("total_calories (kcal)")
    axes[0].set_ylabel("počet jedál")
    axes[0].set_title("rozdelenie kalórií (bez odstráneného taniera)")
    values = calories.sort_values().values[-100:]
    axes[1].plot(values, ".")
    axes[1].plot(len(values) - 1, values[-1], ".", color="red", label=f"odstránený tanier ({values[-1]:.0f} kcal)")
    axes[1].axhline(MAX_CALORIES, color="red", linestyle="--", label=f"hranica {MAX_CALORIES} kcal")
    axes[1].set_xlabel("poradie (100 najväčších hodnôt)")
    axes[1].set_ylabel("total_calories (kcal)")
    axes[1].set_title("najväčšie hodnoty")
    axes[1].legend(loc="upper left")
    add_title(fig, "Cieľová premenná total_calories")
    plt.savefig(PLOTS_DIR / "calories.png", dpi=150)
    plt.close()

    # ukazka obrazkov od najmenej po najviac kalorii + odstraneny tanier
    examples = df.sort_values("total_calories").iloc[np.linspace(0, len(df) - 1, 8).astype(int)]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (_, row) in zip(axes.flat, examples.iterrows()):
        ax.imshow(Image.open(DATA_DIR / row["file_name"]))
        ax.set_title(f"{row['total_calories']:.0f} kcal, {row['total_mass']:.0f} g")
        ax.axis("off")
    add_title(fig, "Ukážka obrázkov od najmenej po najviac kalórií", "posledný je tanier s chybnou hodnotou")
    plt.savefig(PLOTS_DIR / "examples.png", dpi=120)
    plt.close()


def check_split():
    df = prepare_data()
    print("po odstraneni chybneho taniera:", len(df))
    train, val, test = split_data(df)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        calories = part["total_calories"]
        print(f"{name}: {len(part)} obrazkov, kalorie priemer {calories.mean():.1f}, median {calories.median():.1f},"
              f" odchylka {calories.std():.1f}")
    print("spolocne obrazky medzi mnozinami:", len(set(train.file_name) & set(val.file_name)),
          len(set(train.file_name) & set(test.file_name)), len(set(val.file_name) & set(test.file_name)))

    images = load_images()
    print("pole obrazkov:", images.shape, images.dtype)
    # kontrola sparovania: obrazok na pozicii indexu je naozaj subor z toho riadku
    row = test.iloc[0]
    original = np.asarray(Image.open(DATA_DIR / row["file_name"]).convert("RGB").resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.BILINEAR))
    print("obrazok v poli sedi so suborom:", np.array_equal(original, images[row.name]))

    loaders = make_loaders(train, val, test, images)
    mean, std = channel_stats(images[train.index])
    print("priemer kanalov RGB (train):", mean.numpy().round(3), "| odchylka:", std.numpy().round(3))
    X, y = next(iter(loaders["train"]))
    print("davka:", tuple(X.shape), "| priemer po normalizacii:", X.mean((0, 2, 3)).numpy().round(2),
          "| odchylka:", X.std((0, 2, 3)).numpy().round(2))
    first_val = next(iter(loaders["val"]))[1][:5].numpy()
    print("val ide v poradi riadkov:", np.allclose(first_val, val["total_calories"].values[:5]))


# 2. Vlastna konvolucna siet


CHECKPOINT_DIR = TASK_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

# validacna chyba pri BatchNorm dost skace, pri patience 10 sa niektore behy zastavili uz okolo 5. epochy
MAX_EPOCHS = 100
PATIENCE = 20

# prve je zakladne nastavenie, kazde dalsie meni oproti predchadzajucemu jednu vec
EXPERIMENTS = [
    {"channels": (16, 32, 64), "batch_norm": False, "dropout": 0.0, "augment": False, "lr": 1e-3},
    {"channels": (16, 32, 64), "batch_norm": True, "dropout": 0.0, "augment": False, "lr": 1e-3},
    {"channels": (16, 32, 64), "batch_norm": True, "dropout": 0.3, "augment": False, "lr": 1e-3},
    {"channels": (16, 32, 64), "batch_norm": True, "dropout": 0.3, "augment": True, "lr": 1e-3},
    {"channels": (32, 64, 128, 256), "batch_norm": True, "dropout": 0.3, "augment": True, "lr": 1e-3},
    {"channels": (32, 64, 128, 256), "batch_norm": True, "dropout": 0.3, "augment": True, "lr": 3e-4},
]


def build_cnn(channels, batch_norm, dropout):
    layers, size = [], 3
    for out in channels:
        # blok: konvolucia 3x3, normalizacia, ReLU, polovicne rozlisenie
        layers.append(nn.Conv2d(size, out, 3, padding=1))
        if batch_norm:
            layers.append(nn.BatchNorm2d(out))
        layers += [nn.ReLU(), nn.MaxPool2d(2)]
        size = out
    # priemer cez celu mapu priznakov, potom mala plne prepojena hlava s linearnym vystupom
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(size, 64), nn.ReLU(),
               nn.Dropout(dropout), nn.Linear(64, 1)]
    return nn.Sequential(*layers)


def describe(settings):
    parts = ["konvolúcie " + "-".join(str(c) for c in settings["channels"])]
    parts.append("BatchNorm" if settings["batch_norm"] else "bez BatchNorm")
    parts.append(f"dropout {settings['dropout']:g}")
    parts.append("augmentácia" if settings["augment"] else "bez augmentácie")
    parts.append(f"lr {settings['lr']:g}")
    return ", ".join(parts)


def predict(network, loader):
    network.eval()
    with torch.no_grad():
        return np.concatenate([network(X.to(DEVICE)).squeeze(1).cpu().numpy() for X, _ in loader])


def metrics(y, prediction):
    mse = mean_squared_error(y, prediction)
    return {"MSE": mse, "MAE": mean_absolute_error(y, prediction), "RMSE": mse ** 0.5, "R2": r2_score(y, prediction)}


def train_cnn(settings, loaders, y_mean, y_std, checkpoint, max_epochs=MAX_EPOCHS, patience=PATIENCE, use_scheduler=True):
    torch.manual_seed(0)
    network = build_cnn(settings["channels"], settings["batch_norm"], settings["dropout"]).to(DEVICE)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["lr"])
    # validacna chyba pri konstantnom lr 0,001 silno skakala, ked sa 5 epoch nezlepsi, lr sa znizi na polovicu
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    loss_fn = nn.MSELoss()

    history = []
    best_val, best_weights, best_epoch = float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        network.train()
        losses = []
        for X, y in loaders["train"]:
            # siet sa uci na normalizovanych kaloriach (priemer 0, odchylka 1), rozsah 1 az 1 300 kcal by Adamu robil problem
            X, y = X.to(DEVICE), ((y - y_mean) / y_std).to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(network(X).squeeze(1), y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val_prediction = predict(network, loaders["val"]) * y_std + y_mean
        val_mse = mean_squared_error(loaders["val"].dataset.calories.numpy(), val_prediction)
        if use_scheduler:
            scheduler.step(val_mse)
        # trenovacia chyba je priemer cez davky pocas epochy (s dropoutom a augmentaciou), prepocitana na kcal^2
        history.append({"epoch": epoch, "train_mse": np.mean(losses) * y_std ** 2, "val_mse": val_mse})
        if val_mse < best_val:
            best_val, best_weights, best_epoch = val_mse, copy.deepcopy(network.state_dict()), epoch
            torch.save(best_weights, checkpoint)   # checkpoint najlepsich vah
        elif epoch - best_epoch >= patience:
            break   # EarlyStopping
    network.load_state_dict(best_weights)
    return network, pd.DataFrame(history), best_epoch


def plot_history(history, best_epoch, settings, filename, title, ylabel="MSE (kcal²)"):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(history["epoch"], history["train_mse"], label="trénovacia")
    ax.plot(history["epoch"], history["val_mse"], label="validačná")
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"najlepšia epocha ({best_epoch})")
    ax.set_xlabel("epocha")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, history[["train_mse", "val_mse"]].iloc[1:].max().max() * 1.05)
    ax.legend()
    add_title(fig, title, settings)
    plt.savefig(PLOTS_DIR / filename, dpi=150)
    plt.close()


def plot_predictions(results, filename, title, subtitle):
    # results: [(nazov mnoziny, skutocne, predikovane)], vlavo predikcia vs skutocnost, v strede rezidualy, vpravo histogram
    fig, axes = plt.subplots(len(results), 3, figsize=(15, 4.3 * len(results)))
    limit = max(max(y.max(), p.max()) for _, y, p in results) * 1.05
    low = min(0, min(p.min() for _, _, p in results))   # aby boli vidno aj pripadne zaporne predikcie
    for row, (name, y, prediction) in zip(axes, results):
        residuals = y - prediction
        row[0].scatter(y, prediction, s=5, alpha=0.4)
        row[0].plot([low, limit], [low, limit], color="red", linestyle="--")
        row[0].set_xlim(low, limit)
        row[0].set_ylim(low, limit)
        row[0].set_xlabel("skutočné kalórie (kcal)")
        row[0].set_ylabel("predikované kalórie (kcal)")
        row[0].set_title(f"{name}: predikcia vs skutočnosť, R² {r2_score(y, prediction):.3f}")
        row[1].scatter(prediction, residuals, s=5, alpha=0.4)
        row[1].axhline(0, color="red", linestyle="--")
        row[1].set_xlabel("predikované kalórie (kcal)")
        row[1].set_ylabel("reziduál (kcal)")
        row[1].set_title(f"{name}: reziduál podľa predikcie")
        row[2].hist(residuals, bins=50)
        row[2].axvline(0, color="red", linestyle="--")
        row[2].set_xlabel("reziduál = skutočná − predikovaná hodnota (kcal)")
        row[2].set_ylabel("počet jedál")
        row[2].set_title(f"{name}: rozdelenie reziduálov, RMSE {np.sqrt((residuals ** 2).mean()):.1f}")
    add_title(fig, title, subtitle)
    plt.savefig(PLOTS_DIR / filename, dpi=150)
    plt.close()


# prve pokusy pred pridanim ReduceLROnPlateau: (cislo siete, max. epoch, patience), konstantna rychlost ucenia
FIRST_ATTEMPTS = [(3, 80, 10), (6, 80, 10), (2, 100, 20)]


def first_attempts():
    train, val, test = split_data(prepare_data())
    images = load_images()
    y_mean, y_std = train["total_calories"].mean(), train["total_calories"].std()
    for number, max_epochs, patience in FIRST_ATTEMPTS:
        settings = EXPERIMENTS[number - 1]
        loaders = make_loaders(train, val, test, images, augment=settings["augment"])
        _, history, best_epoch = train_cnn(settings, loaders, y_mean, y_std, CHECKPOINT_DIR / f"first_{number}.pt",
                                           max_epochs, patience, use_scheduler=False)
        peak = history.loc[history["val_mse"].idxmax()]
        print(f"siet c. {number}, patience {patience}: {len(history)} epoch, najlepsia epocha {best_epoch},"
              f" najnizsia val MSE {history['val_mse'].min():.0f}, najvyssia {peak['val_mse']:.0f} v epoche {peak['epoch']:.0f}")
    # posledny je siet c. 2 s patience 20, na nej je skakanie validacnej chyby najlepsie vidiet
    plot_history(history, best_epoch, describe(settings) + ", konštantná rýchlosť učenia", "cnn_no_scheduler.png",
                 "Sieť č. 2 bez ReduceLROnPlateau (EarlyStopping s patience 20)")


def cnn_experiments():
    train, val, test = split_data(prepare_data())
    images = load_images()
    y_mean, y_std = train["total_calories"].mean(), train["total_calories"].std()
    y = {"train": train["total_calories"].values, "test": test["total_calories"].values}
    print("zariadenie:", DEVICE)

    rows, runs = [], []
    for number, settings in enumerate(EXPERIMENTS, start=1):
        loaders = make_loaders(train, val, test, images, augment=settings["augment"])
        start = time.time()
        network, history, best_epoch = train_cnn(settings, loaders, y_mean, y_std, CHECKPOINT_DIR / f"cnn_{number}.pt")
        seconds = time.time() - start
        row = {"c.": number, "nastavenie": describe(settings), "parametre": sum(p.numel() for p in network.parameters()),
               "epoch (najlepsia)": f"{len(history)} ({best_epoch})", "MSE val": history["val_mse"].min()}
        for name, loader in [("train", loaders["train_eval"]), ("test", loaders["test"])]:
            prediction = predict(network, loader) * y_std + y_mean
            row.update({f"{key} {name}": value for key, value in metrics(y[name], prediction).items()})
        row["cas (s)"] = seconds
        rows.append(row)
        runs.append((network, history, best_epoch, loaders))
        print(pd.DataFrame([row]).round(3).to_string(index=False))
    table = pd.DataFrame(rows)
    print(table.drop(columns="nastavenie").round(3).to_string(index=False))

    # najlepsia siet podla validacnej chyby
    best = table["MSE val"].idxmin()
    network, history, best_epoch, loaders = runs[best]
    settings = describe(EXPERIMENTS[best])
    print("najlepsia:", best + 1, settings)
    (CHECKPOINT_DIR / "best.txt").write_text(str(best + 1))   # cislo najlepsej siete pre nepovinne ulohy
    plot_history(history, best_epoch, settings, "cnn_history.png",
                 f"Priebeh trénovania najlepšej CNN (ReduceLROnPlateau, EarlyStopping s patience {PATIENCE})")
    results = [(name, y[part], predict(network, loaders[key]) * y_std + y_mean)
               for name, part, key in [("trénovacia", "train", "train_eval"), ("testovacia", "test", "test")]]
    plot_predictions(results, "cnn_residuals.png", "Najlepšia CNN: predikcie a reziduály", settings)
    test_residuals = results[1][1] - results[1][2]
    print(f"test: priemer rezidualov {test_residuals.mean():.1f}, najmensia predikcia {results[1][2].min():.1f},"
          f" najvacsia {results[1][2].max():.1f}")
    return table


# 3. Extrakcia priznakov predtrenovanou sietou


FEATURES_FILE = DATA_DIR / "features.pkl"
VIT_FEATURES_FILE = DATA_DIR / "features_vit.pkl"
VIT_PAD_FEATURES_FILE = DATA_DIR / "features_vit_pad.pkl"
# ImageNet normalizacia, s takymi vstupmi sa siet trenovala
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# cely obrazok bez orezania (predvolena transformacia by orezala okraje taniera), pomer 4:3 ostava
INPUT_WIDTH, INPUT_HEIGHT = 320, 240

CANDIDATES = {
    "MobileNetV3 Small": models.mobilenet_v3_small,
    "MobileNetV3 Large": models.mobilenet_v3_large,
    "EfficientNet-B0": models.efficientnet_b0,
    "ResNet18": models.resnet18,
    "ResNet50": models.resnet50,
}


def compare_parameters():
    # len architektura bez vah, staci na spocitanie parametrov
    rows = []
    for name, build in CANDIDATES.items():
        model = build(weights=None)
        head = model.fc if hasattr(model, "fc") else model.classifier
        # presnost na ImageNet podla dokumentacie vah v torchvision
        top1 = models.get_model_weights(build).IMAGENET1K_V1.meta["_metrics"]["ImageNet-1K"]["acc@1"]
        rows.append({"siet": name, "parametre (mil.)": sum(p.numel() for p in model.parameters()) / 1e6,
                     "z toho klasifikator": sum(p.numel() for p in head.parameters()) / 1e6, "ImageNet top-1 (%)": top1})
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def build_extractor():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    # klasifikator (dropout + 1000 tried ImageNetu) nahradim identitou, siet vrati 1 280 cisel po global average pooling
    model.classifier = nn.Identity()
    return model.eval().to(DEVICE)


def pad_to_square(image):
    # 640x480 doplnim hore a dole ciernymi pasmi na 640x640, pomer stran po zmenseni ostane
    square = Image.new("RGB", (max(image.size),) * 2)
    square.paste(image, ((square.width - image.width) // 2, (square.height - image.height) // 2))
    return square


def to_batch(images, width, height):
    # zoznam obrazkov PIL -> zmenseny a ImageNet normalizovany tenzor N x 3 x V x S
    images = [np.asarray(image.resize((width, height), Image.BILINEAR)) for image in images]
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    return (batch - IMAGENET_MEAN) / IMAGENET_STD


def load_batch(names, width, height, pad=False):
    images = [Image.open(DATA_DIR / name).convert("RGB") for name in names]
    if pad:
        images = [pad_to_square(image) for image in images]
    return to_batch(images, width, height)


def extract_features(model, width, height, path, pad=False, batch_size=32):
    df = pd.read_csv(DATA_DIR / "metadata.csv")[["file_name", "total_calories"]]
    print("parametre extraktora:", sum(p.numel() for p in model.parameters()))
    vectors = []
    with torch.no_grad():
        for start in range(0, len(df), batch_size):
            batch = load_batch(df["file_name"].iloc[start:start + batch_size], width, height, pad)
            vectors.append(model(batch.to(DEVICE)).cpu().numpy())
    vectors = np.concatenate(vectors)
    # kazdy priznak vo vlastnom stlpci, k nim cesta k obrazku a vystupna hodnota, index = riadok v metadata.csv
    features = pd.DataFrame(vectors, columns=[f"f{i}" for i in range(vectors.shape[1])], index=df.index)
    features["file_name"] = df["file_name"]
    features["total_calories"] = df["total_calories"]
    features.to_pickle(path)
    return features


def load_features(path=FEATURES_FILE):
    # subor vytvara tento skript (extract_features), nie je to cudzi pickle
    return pd.read_pickle(path)


def feature_extraction():
    compare_parameters()
    features = extract_features(build_extractor(), INPUT_WIDTH, INPUT_HEIGHT, FEATURES_FILE)
    print("dataframe:", features.shape)
    print(features.iloc[:3, [0, 1, 2, -2, -1]].round(3).to_string())
    values = features.filter(regex=r"^f\d+$").to_numpy()
    print(f"priznaky: min {values.min():.3f}, max {values.max():.3f}, priemer {values.mean():.3f},"
          f" nulovych hodnot {(values == 0).mean():.1%}")


# 4. Zhlukovanie priznakov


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


# 5. Transfer learning: regresia na priznakoch


MLP_PATIENCE = 20
# (skryte vrstvy, dropout), Adam s lr 0,001 a weight decay 1e-4
MLP_EXPERIMENTS = [((256,), 0.3), ((512, 128), 0.3), ((256,), 0.5)]


def svr(C, pca=None):
    # priznaky aj kalorie normalizovane, epsilon 0,1 je potom 0,1 odchylky kalorii
    steps = [StandardScaler()] + ([PCA(pca, random_state=0)] if pca else []) + [SVR(C=C)]
    return TransformedTargetRegressor(make_pipeline(*steps), transformer=StandardScaler())


SKLEARN_EXPERIMENTS = {
    "Ridge, alpha 1000": make_pipeline(StandardScaler(), Ridge(alpha=1000)),
    "SVR RBF, C 1": svr(1),
    "SVR RBF, C 3": svr(3),
    "SVR RBF, C 10": svr(10),
    "PCA 256 + SVR RBF, C 3": svr(3, pca=256),
}


class MLPModel:
    # obal, aby sa siet dala volat ako model zo sklearn (predict v povodnych jednotkach)
    def __init__(self, network, scaler, y_mean, y_std):
        self.network, self.scaler, self.y_mean, self.y_std = network, scaler, y_mean, y_std

    def predict(self, X):
        self.network.eval()
        with torch.no_grad():
            X = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
            return self.network(X).squeeze(1).numpy() * self.y_std + self.y_mean


def build_mlp(input_size, hidden_layers, dropout, outputs=1):
    layers, size = [], input_size
    for neurons in hidden_layers:
        layers += [nn.Dropout(dropout), nn.Linear(size, neurons), nn.ReLU()]
        size = neurons
    layers += [nn.Dropout(dropout), nn.Linear(size, outputs)]
    return nn.Sequential(*layers)


def train_mlp(X_train, y_train, X_val, y_val, hidden_layers, dropout, epochs=300):
    torch.manual_seed(0)
    scaler = StandardScaler().fit(X_train)
    # y moze mat aj viac stlpcov (viacvystupova regresia), kazdy sa normalizuje zvlast
    multi = y_train.ndim > 1
    y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0)
    X = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
    y = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32)
    network = build_mlp(X.shape[1], hidden_layers, dropout, y_train.shape[1] if multi else 1)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)
    model = MLPModel(network, scaler, y_mean, y_std)

    history = []
    best_val, best_weights, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        network.train()
        losses = []
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(network(X_batch).squeeze(1), y_batch)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        prediction = model.predict(X_val)
        if multi:
            # premenne maju rozne jednotky, preto priemer normalizovanych MSE
            val_mse, train_mse = np.mean(((y_val - prediction) / y_std) ** 2), np.mean(losses)
        else:
            val_mse, train_mse = metrics(y_val, prediction)["MSE"], np.mean(losses) * y_std ** 2
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})
        if val_mse < best_val:
            best_val, best_weights, best_epoch = val_mse, copy.deepcopy(network.state_dict()), epoch
        elif epoch - best_epoch >= MLP_PATIENCE:
            break
    network.load_state_dict(best_weights)
    return model, pd.DataFrame(history), best_epoch


def describe_mlp(hidden_layers, dropout):
    return f"MLP {', '.join(str(n) for n in hidden_layers)}, dropout {dropout:g}"


def error_analysis(test, prediction):
    residuals = test["total_calories"].values - prediction
    bins = pd.cut(test["total_calories"], [0, 100, 300, 500, 2000], labels=["do 100", "100-300", "300-500", "nad 500"])
    table = pd.DataFrame({"skupina": bins, "rezidual": residuals, "chyba": np.abs(residuals),
                          "relativna": np.abs(residuals) / test["total_calories"].values})
    summary = table.groupby("skupina", observed=True).agg(jedal=("chyba", "size"), MAE=("chyba", "mean"),
                                                          priemerny_rezidual=("rezidual", "mean"),
                                                          relativna_chyba=("relativna", "median"))
    print(summary.round(2).to_string())
    return residuals


def plot_worst(test, prediction, residuals, count=10):
    images = load_images()
    worst = np.argsort(-np.abs(residuals))[:count]
    fig, axes = plt.subplots(2, count // 2, figsize=(3.2 * count // 2, 7))
    for ax, i in zip(axes.flat, worst):
        ax.imshow(images[test.index[i]])
        ax.set_title(f"skutočné {test['total_calories'].iloc[i]:.0f}\npredikcia {prediction[i]:.0f} kcal", fontsize=10)
        ax.axis("off")
    add_title(fig, f"{count} testovacích obrázkov s najväčšou chybou")
    plt.savefig(PLOTS_DIR / "transfer_worst.png", dpi=130)
    plt.close()


def transfer_learning():
    train, val, test = split_data(prepare_data())
    features = load_features()

    def X(part):
        return features.loc[part.index].filter(regex=r"^f\d+$").to_numpy()

    y = {name: part["total_calories"].values for name, part in [("train", train), ("val", val), ("test", test)]}

    rows, models = [], {}
    for name, model in SKLEARN_EXPERIMENTS.items():
        model.fit(X(train), y["train"])
        models[name] = model
        rows.append({"model": name, "epoch (najlepsia)": "", "MSE val": metrics(y["val"], model.predict(X(val)))["MSE"]})
    histories = {}
    for hidden_layers, dropout in MLP_EXPERIMENTS:
        name = describe_mlp(hidden_layers, dropout)
        model, history, best_epoch = train_mlp(X(train), y["train"], X(val), y["val"], hidden_layers, dropout)
        models[name], histories[name] = model, (history, best_epoch)
        rows.append({"model": name, "epoch (najlepsia)": f"{len(history)} ({best_epoch})", "MSE val": history["val_mse"].min()})
    for row in rows:
        model = models[row["model"]]
        for part_name, part in [("train", train), ("test", test)]:
            row.update({f"{key} {part_name}": value for key, value in metrics(y[part_name], model.predict(X(part))).items()})
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))

    best = table.loc[table["MSE val"].idxmin(), "model"]
    print("najlepsi podla validacnej chyby:", best)
    # priebeh trenovania najlepsej siete MLP (pri SVR a Ridge sa neda vykreslit)
    best_mlp = min(histories, key=lambda name: histories[name][0]["val_mse"].min())
    history, best_epoch = histories[best_mlp]
    plot_history(history, best_epoch, f"{best_mlp}, Adam, weight decay 1e-4, EarlyStopping (patience {MLP_PATIENCE})",
                 "transfer_history.png", "Priebeh trénovania MLP na príznakoch EfficientNet-B0")

    model = models[best]
    results = [(name, y[key], model.predict(X(part))) for name, key, part in
               [("trénovacia", "train", train), ("testovacia", "test", test)]]
    plot_predictions(results, "transfer_residuals.png", "Transfer learning: predikcie a reziduály",
                     f"{best} na príznakoch EfficientNet-B0")
    prediction = results[1][2]
    residuals = error_analysis(test, prediction)
    plot_worst(test, prediction, residuals)
    print(f"test: priemer rezidualov {residuals.mean():.1f}, korelacia rezidualu so skutocnou hodnotou "
          f"{np.corrcoef(residuals, y['test'])[0, 1]:.2f}")
    return table


# 6. Nepovinne ulohy


TARGETS = ["total_calories", "total_mass", "total_fat", "total_carb", "total_protein"]
TARGET_UNITS = {"total_calories": "kcal", "total_mass": "g", "total_fat": "g", "total_carb": "g", "total_protein": "g"}


def feature_columns(features, part):
    return features.loc[part.index].filter(regex=r"^f\d+$").to_numpy()


# 6.1 Filtre z prvej konvolucnej vrstvy


def load_best_cnn():
    # cislo najlepsej siete (najnizsia validacna chyba) ulozil cnn_experiments
    number = int((CHECKPOINT_DIR / "best.txt").read_text())
    settings = EXPERIMENTS[number - 1]
    network = build_cnn(settings["channels"], settings["batch_norm"], settings["dropout"])
    network.load_state_dict(torch.load(CHECKPOINT_DIR / f"cnn_{number}.pt", map_location="cpu", weights_only=True))
    return network.eval()


def plot_filters():
    network = load_best_cnn()
    weights = network[0].weight.detach()   # 32 filtrov x 3 kanaly RGB x 3 x 3
    print("prva vrstva:", tuple(weights.shape))
    # priemerna vaha kazdeho kanala: kladna = filter reaguje na tu farbu, zaporna = na jej nedostatok
    colors = pd.DataFrame(weights.mean(dim=(2, 3)).numpy(), columns=["R", "G", "B"])
    colors["stred - okolie"] = (weights[:, :, 1, 1] - weights.mean(dim=(2, 3))).mean(1).numpy()
    print(colors.round(3).to_string())

    rows = len(weights) // 8   # 32 filtrov pri 4 blokoch, 16 pri mensej sieti
    fig, axes = plt.subplots(rows, 8, figsize=(12, 1.65 * rows))
    for i, ax in enumerate(axes.flat):
        # kazdy filter natiahnem zvlast na 0..1, inak by bol skoro cely sivy
        f = weights[i].permute(1, 2, 0)
        ax.imshow(((f - f.min()) / (f.max() - f.min())).numpy(), interpolation="nearest")
        ax.set_title(f"filter {i}", fontsize=9)
        ax.axis("off")
    add_title(fig, "Filtre prvej konvolučnej vrstvy najlepšej CNN (3 × 3, RGB)",
              "každý filter je normalizovaný zvlášť na rozsah 0 až 1")
    plt.savefig(PLOTS_DIR / "filters_conv1.png", dpi=150)
    plt.close()

    # co filtre zachytia na konkretnom obrazku: vystup prvej konvolucie po BatchNorm a ReLU
    df = prepare_data()
    train, val, test = split_data(df)
    images = load_images()
    mean, std = channel_stats(images[train.index])
    index = test.index[2]   # tanier so zelenou zeleninou, pizzou aj bielym jedlom, nech je co porovnavat
    image = (torch.from_numpy(images[index]).permute(2, 0, 1).float() / 255 - mean.view(3, 1, 1)) / std.view(3, 1, 1)
    with torch.no_grad():
        maps = network[:3](image.unsqueeze(0))[0]
    fig, axes = plt.subplots(rows, 9, figsize=(16, 1.7 * rows))
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].imshow(images[index])
    axes[0, 0].set_title("vstup", fontsize=9)
    for i in range(len(weights)):
        ax = axes.flat[i + 1 + i // 8]   # prvy stlpec je vstup, filtre idu po 8 v riadku
        ax.imshow(maps[i].numpy(), cmap="gray")
        ax.set_title(f"filter {i}", fontsize=9)
    add_title(fig, "Výstup prvej konvolučnej vrstvy (po BatchNorm a ReLU) pre jeden testovací obrázok",
              "svetlé miesta = filter tam reaguje silno")
    plt.savefig(PLOTS_DIR / "filters_maps.png", dpi=130)
    plt.close()


# 6.2 Transformer (ViT-B/16) ako extraktor priznakov


def build_vit():
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    # hlavu pre 1 000 tried nahradim identitou, siet vrati 768 cisel z tokenu [class]
    model.heads = nn.Identity()
    return model.eval().to(DEVICE)


def transformer_regression():
    # ViT ma pevnu velkost vstupu 224 x 224 (196 kuskov 16 x 16), skusam obrazok zuzit alebo doplnit na stvorec
    variants = {"zúžený": (VIT_FEATURES_FILE, False), "doplnený na štvorec": (VIT_PAD_FEATURES_FILE, True)}
    train, val, test = split_data(prepare_data())
    parts = [("train", train), ("val", val), ("test", test)]
    y = {name: part["total_calories"].values for name, part in parts}

    rows, models_, histories, inputs = [], {}, {}, {}
    for variant, (path, pad) in variants.items():
        if not path.exists():
            extract_features(build_vit(), 224, 224, path, pad=pad)
        features = load_features(path)
        print(f"priznaky ViT ({variant}):", features.shape)
        X = {name: feature_columns(features, part) for name, part in parts}
        candidates = {}
        for hidden_layers, dropout in [((256,), 0.3), ((512, 128), 0.3)]:
            name = f"{variant}: {describe_mlp(hidden_layers, dropout)}"
            model, history, best_epoch = train_mlp(X["train"], y["train"], X["val"], y["val"], hidden_layers, dropout)
            candidates[name] = model
            histories[name] = (history, best_epoch)
            rows.append({"model": name, "epoch (najlepsia)": f"{len(history)} ({best_epoch})", "MSE val": history["val_mse"].min()})
        name = f"{variant}: SVR RBF, C 3"
        candidates[name] = svr(3).fit(X["train"], y["train"])
        rows.append({"model": name, "epoch (najlepsia)": "", "MSE val": metrics(y["val"], candidates[name].predict(X["val"]))["MSE"]})
        for name, model in candidates.items():
            models_[name], inputs[name] = model, X
    for row in rows:
        X = inputs[row["model"]]
        for part in ["train", "test"]:
            row.update({f"{key} {part}": value for key, value in metrics(y[part], models_[row["model"]].predict(X[part])).items()})
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))

    best = table.loc[table["MSE val"].idxmin(), "model"]
    print("najlepsi podla validacnej chyby:", best)
    best_mlp = min(histories, key=lambda name: histories[name][0]["val_mse"].min())
    history, best_epoch = histories[best_mlp]
    plot_history(history, best_epoch, f"{best_mlp}, Adam, weight decay 1e-4, EarlyStopping (patience 20)",
                 "vit_history.png", "Priebeh trénovania MLP na príznakoch ViT-B/16")
    X = inputs[best]
    results = [(name, y[part], models_[best].predict(X[part])) for name, part in [("trénovacia", "train"), ("testovacia", "test")]]
    plot_predictions(results, "vit_residuals.png", "Transformer ViT-B/16: predikcie a reziduály", f"{best}, príznaky ViT-B/16")


# 6.3 Viacvystupova regresia


def multi_output_regression():
    # ostatne stlpce su tu len vystupy, vstupom ostava obrazok (jeho priznaky z EfficientNet-B0)
    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    features = load_features()
    train, val, test = split_data(prepare_data())
    X = {name: feature_columns(features, part) for name, part in [("train", train), ("val", val), ("test", test)]}
    Y = {name: metadata.loc[part.index, TARGETS].to_numpy() for name, part in [("train", train), ("val", val), ("test", test)]}
    print("korelacia vystupov (train):")
    print(metadata.loc[train.index, TARGETS].corr().round(2).to_string())

    # jedna siet s 5 vystupmi, kazda premenna normalizovana na priemer 0 a odchylku 1 (inak by kalorie prebili gramy)
    model, history, best_epoch = train_mlp(X["train"], Y["train"], X["val"], Y["val"], (256,), 0.3)
    print("epoch:", len(history), "najlepsia:", best_epoch)
    prediction = {part: model.predict(X[part]) for part in ["train", "test"]}
    rows = []
    for j, target in enumerate(TARGETS):
        row = {"premenna": target, "jednotka": TARGET_UNITS[target]}
        for part in ["train", "test"]:
            row.update({f"{key} {part}": value for key, value in metrics(Y[part][:, j], prediction[part][:, j]).items()})
        # chyba v pomere k typickej hodnote, aby sa dali porovnat premenne s roznymi jednotkami
        row["RMSE test / odchylka"] = row["RMSE test"] / Y["test"][:, j].std()
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    plot_history(history, best_epoch, "MLP 256, dropout 0.3, 5 výstupov, Adam, EarlyStopping (patience 20)",
                 "multi_history.png", "Priebeh trénovania viacvýstupovej MLP",
                 ylabel="priemer normalizovaných MSE piatich premenných")

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6))
    for j, (ax, target) in enumerate(zip(axes, TARGETS)):
        y_true, y_pred = Y["test"][:, j], prediction["test"][:, j]
        limit = max(y_true.max(), y_pred.max()) * 1.05
        ax.scatter(y_true, y_pred, s=5, alpha=0.4)
        ax.plot([0, limit], [0, limit], color="red", linestyle="--")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_xlabel(f"skutočné ({TARGET_UNITS[target]})")
        ax.set_ylabel(f"predikované ({TARGET_UNITS[target]})")
        ax.set_title(f"{target}, R² {rows[j]['R2 test']:.3f}")
    add_title(fig, "Viacvýstupová MLP: predikcia vs skutočnosť na testovacej množine")
    plt.savefig(PLOTS_DIR / "multi_predictions.png", dpi=150)
    plt.close()


# 6.4 Vlastne fotky jedal


def load_own_photos():
    photos = []
    for path in sorted((TASK_DIR / "photos").glob("*.jp*g")):
        # otocenie podla EXIF (fotka z mobilu), fotky na vysku otocim na sirku ako v datasete (4:3)
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        if image.height > image.width:
            image = image.rotate(90, expand=True)
        photos.append((path.name, image))
    return photos


def own_photos():
    photos = load_own_photos()
    print("vlastnych fotiek:", len(photos))
    train, val, test = split_data(prepare_data())

    # vlastna CNN: rovnake zmensenie a normalizacia ako pri trenovani
    network = load_best_cnn()
    mean, std = channel_stats(load_images()[train.index])
    small = np.stack([np.asarray(image.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.BILINEAR)) for _, image in photos])
    X = (torch.from_numpy(small).permute(0, 3, 1, 2).float() / 255 - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
    y_mean, y_std = train["total_calories"].mean(), train["total_calories"].std()
    with torch.no_grad():
        cnn_prediction = network(X).squeeze(1).numpy() * y_std + y_mean

    # najlepsi model z casti 5: MLP 256 na priznakoch EfficientNet-B0 (natrenuje sa znova, je deterministicky)
    features = load_features()
    model, _, _ = train_mlp(feature_columns(features, train), train["total_calories"].values,
                            feature_columns(features, val), val["total_calories"].values, (256,), 0.3)
    with torch.no_grad():
        vectors = build_extractor()(to_batch([image for _, image in photos], INPUT_WIDTH, INPUT_HEIGHT).to(DEVICE)).cpu().numpy()
    mlp_prediction = model.predict(vectors)

    table = pd.DataFrame({"fotka": [name for name, _ in photos], "CNN (kcal)": cnn_prediction,
                          "EfficientNet + MLP (kcal)": mlp_prediction})
    print(table.round(0).to_string(index=False))
    print(f"priemer datasetu (train): {y_mean:.0f} kcal")

    fig, axes = plt.subplots(2, (len(photos) + 1) // 2, figsize=(4 * ((len(photos) + 1) // 2), 7.8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, image), cnn, mlp in zip(axes.flat, photos, cnn_prediction, mlp_prediction):
        ax.imshow(image.resize((IMAGE_WIDTH * 2, IMAGE_HEIGHT * 2)))
        ax.set_title(f"{name}\nCNN {cnn:.0f} kcal, MLP {mlp:.0f} kcal", fontsize=10)
    add_title(fig, "Vlastné fotky jedál a predikcie oboch modelov")
    plt.savefig(PLOTS_DIR / "own_photos.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    steps = [("1. Priprava dat", explore_data),
             ("1.2 Rozdelenie a generator", check_split),
             ("2.1 Prve pokusy CNN (bez ReduceLROnPlateau)", first_attempts),
             ("2.2 Vlastna CNN", cnn_experiments),
             ("3. Extrakcia priznakov", feature_extraction),
             ("4. Zhlukovanie", cluster_features),
             ("5. Transfer learning", transfer_learning),
             ("6.1 Filtre CNN", plot_filters),
             ("6.2 Transformer", transformer_regression),
             ("6.3 Viacvystupova regresia", multi_output_regression),
             ("6.4 Vlastne fotky", own_photos)]
    for title, step in steps:
        print(f"\n\n########## {title} ##########")
        step()
