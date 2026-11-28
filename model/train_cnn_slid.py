import os
os.environ["USE_TF"] = "0"

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report


class CNN_SLID(nn.Module):
    """CNN-based Script & Language Identifier"""
    def __init__(self, vocab, n_classes=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        x = self.emb(x).transpose(1, 2)
        x = torch.relu(self.conv(x)).max(dim=2).values
        return self.fc(self.drop(x))


def encode(text, stoi, maxlen=150):
    ids = [stoi.get(c, 1) for c in str(text)[:maxlen]]
    return ids + [0] * (maxlen - len(ids))


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    langs = ["english", "hindi", "kannada", "marathi"]
    train_df = pd.read_csv("dataset/train_final.csv")
    test_df = pd.read_csv("dataset/test_final.csv")
    train_df["y"] = train_df.language.map({l: i for i, l in enumerate(langs)})
    test_df["y"] = test_df.language.map({l: i for i, l in enumerate(langs)})

    chars = sorted(set("".join(train_df.text)))
    stoi = {c: i + 2 for i, c in enumerate(chars)}
    MAXLEN = 150

    Xtr = torch.tensor([encode(t, stoi, MAXLEN) for t in train_df.text]).to(device)
    ytr = torch.tensor(train_df.y.values).to(device)
    Xte = torch.tensor([encode(t, stoi, MAXLEN) for t in test_df.text]).to(device)
    yte = torch.tensor(test_df.y.values).to(device)

    torch.manual_seed(0)
    net = CNN_SLID(len(stoi) + 2).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, 41):
        net.train()
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(Xtr), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(net(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                tr = (net(Xtr).argmax(1) == ytr).float().mean().item()
                te = (net(Xte).argmax(1) == yte).float().mean().item()
            print(f"Epoch {epoch}: train acc {tr:.3f} | test acc {te:.3f}")

    net.eval()
    with torch.no_grad():
        pred = net(Xte).argmax(1).cpu().numpy()
    true = yte.cpu().numpy()

    print("\nConfusion matrix (rows=true, cols=predicted):", langs)
    print(confusion_matrix(true, pred))
    print(classification_report(true, pred, target_names=langs, digits=3))

    save_path = "model/cnn_slid.pt"
    torch.save({
        "state": net.state_dict(),
        "stoi": stoi,
        "langs": langs,
        "maxlen": MAXLEN
    }, save_path)
    print("Saved model to:", save_path)


if __name__ == "__main__":
    main()