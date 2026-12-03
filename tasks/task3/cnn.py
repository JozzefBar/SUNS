import copy
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import DEVICE, PLOTS_DIR, TASK_DIR, add_title, load_images, make_loaders, prepare_data, split_data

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


if __name__ == "__main__":
    first_attempts()
    cnn_experiments()
