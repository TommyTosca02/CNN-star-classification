import torch
import pandas as pd
from sklearn.model_selection import train_test_split
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

SEED = 42
NUM_CLASSES = 10
LEARNING_RATE = 1e-3

torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # Usa la GPU attraverso CUDA se disponibile, altrimenti usa la CPU

weights = MobileNet_V2_Weights.DEFAULT
model_baseline = mobilenet_v2(weights=weights) # Costruisce la MobileNet con i pesi selezionati alla riga precedente a questa

# model_baseline.features seleziona i blocchi che trasformano l’immagine in una rappresentazione numerica. L’ultimo classificatore, model_baseline.classifier, è separato.
model_baseline.features.requires_grad_(False) # Mantiene fissi pesi e bias della FEN di MobileNet


# Sostituiamo l'ultimo strato con un classificatore per le 10 classi di galassie
input_features = model_baseline.classifier[-1].in_features
model_baseline.classifier[-1] = nn.Linear(input_features, NUM_CLASSES)
model_baseline = model_baseline.to(device) # porta l’intero modello sul dispositivo scelto

criterion = nn.CrossEntropyLoss() # Loss function
optimizer = torch.optim.Adam(model_baseline.classifier.parameters(), lr=LEARNING_RATE) # Optimizer (ciò che aggiorna i pesi per ridurre la loss)

dataset = pd.read_csv("an2dl2627/train.csv")
print(dataset)

train_df, val_df = train_test_split(
    dataset,
    test_size=0.20,
    random_state=SEED,
    stratify=dataset["label"]
)

print("Immagini di training:", len(train_df))
print("Immagini di validazione:", len(val_df))

# colleghiamo le righe del CSV alle immagini. Per esempio, se una riga contiene l’ID train_00000 e la label 3, vogliamo aprire train/train_00000.png
# e restituire l’immagine insieme all’etichetta 3.


class GalaxyDataset(Dataset):
    # questo è il costruttore: la funzione che viene chiamata quando viene inizializzata una variabile GalaxyDataset
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe
        self.transform = transform

    # questa è una funzione speciale di Python: quando scrivi len(oggetto), essa viene chiamata
    def __len__(self):
        # Numero di immagini presenti nel dataframe
        return len(self.dataframe)

    # questa è una funzione speciale di Python: quando scrivi oggetto[indice], Python cerca nella classe di quell’oggetto il metodo speciale __getitem__ e gli passa l’indice.
    def __getitem__(self, index):
        # Prendiamo l'id e la classe dalla riga richiesta
        row = self.dataframe.iloc[index]
        path = f"an2dl2627/train/{row['id']}.png"
        label = int(row["label"])

        # apriamo la foto e la trasformiamo nel tensore richiesto da MobileNetV2
        with Image.open(path) as foto:
            image = self.transform(foto.convert("RGB"))

        return image, label


# trasformiamo le immagini da 256x256->232x232->224x224, perchè i pesi pre-addestrati di MobileNetV2 prevedono questo preprocessing
transform = weights.transforms()
print(transform)

train_ds = GalaxyDataset(train_df, transform)
val_ds = GalaxyDataset(val_df, transform)

# proviamo a leggere la prima immagine del training set
x, y = train_ds[0] #chiama __getitem__(self, index) e gli passa l'index 0 
print("Dimensioni dell'immagine:", x.shape)
print("Classe corretta:", y)

BATCH_SIZE = 32

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    model.features.eval()  # la parte convoluzionale va in modalità valutazione (non devo modificare i suoi pesi, è congelata)
    total_loss = 0.0
    targets = []
    preds = []

    for images, labels in loader: # cicla ongni batch: batch 1, batch 2, ..., batch n
        images = images.to(device) # porta il batch di immagini sul dispositivo scelto.
        labels = labels.to(device) # porta il batch di label sul dispositivo scelto.

        logits = model(images)              # 10 punteggi per ogni immagine
        loss = criterion(logits, labels)    # # calcola la cross-entropy media del batch: più è alta la differenza tra logits e labels, più la loss sarà alta
        optimizer.zero_grad()               # azzera i gradienti rimasti dal batch precedente
        loss.backward()                     # calcola i gradienti
        optimizer.step()                    # aggiorna il classificatore

        total_loss += loss.item() * images.size(0)   # total loss = cross-entropy media del batch * numero di immagini del batch
        targets.append(labels.cpu())
        preds.append(logits.argmax(dim=1).cpu())

    train_loss = total_loss / len(loader.dataset) # loss media = total loss / numero di immagini del training set
    train_f1 = f1_score(torch.cat(targets), torch.cat(preds), average="weighted", zero_division=0)

    return train_loss, train_f1  


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    targets = []
    preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            targets.append(labels.cpu())
            preds.append(logits.argmax(dim=1).cpu())

    # Calcoliamo il weighted F1 su tutte le predizioni della validazione
    val_loss = total_loss / len(loader.dataset)
    val_f1 = f1_score(torch.cat(targets), torch.cat(preds), average="weighted", zero_division=0)

    return val_loss, val_f1