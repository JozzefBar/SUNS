import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models
from PIL import Image

from preprocessing import DATA_DIR, DEVICE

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


if __name__ == "__main__":
    feature_extraction()
