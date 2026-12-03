import numpy as np
from PIL import Image, ImageOps
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torchvision import models

from preprocessing import DATA_DIR, DEVICE, IMAGE_HEIGHT, IMAGE_WIDTH, PLOTS_DIR, TASK_DIR, add_title, channel_stats, load_images, prepare_data, split_data
from cnn import CHECKPOINT_DIR, EXPERIMENTS, build_cnn, metrics, plot_history, plot_predictions
from features import (INPUT_HEIGHT, INPUT_WIDTH, VIT_FEATURES_FILE, VIT_PAD_FEATURES_FILE, build_extractor,
                      extract_features, load_features, to_batch)
from transfer import describe_mlp, svr, train_mlp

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
    plot_filters()
    transformer_regression()
    multi_output_regression()
    own_photos()
