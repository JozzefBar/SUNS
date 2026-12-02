import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Dataset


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


if __name__ == "__main__":
    explore_data()
    print("\n--- rozdelenie a generator ---")
    check_split()
