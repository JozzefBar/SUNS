import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from preprocessing import PLOTS_DIR, add_title, load_images, prepare_data, split_data
from features import load_features
from cnn import metrics, plot_history, plot_predictions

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


if __name__ == "__main__":
    transfer_learning()
