import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# 1. Set random seed so weight initialization is reproducible
torch.manual_seed(42)


# 2. Load preprocessed NumPy arrays
data = joblib.load("Models/processed_data.pkl")
X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]
y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]


# 3. Convert NumPy arrays to PyTorch float32 tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

# 4. Custom PyTorch Dataset
class ChurnDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# 5. Create Dataset and DataLoader objects
train_dataset = ChurnDataset(X_train_tensor, y_train_tensor)
val_dataset = ChurnDataset(X_val_tensor, y_val_tensor)
test_dataset = ChurnDataset(X_test_tensor, y_test_tensor)


train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# 6. Define the ANN Architecture
class ChurnANN(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, feature):
        return self.network(feature)

input_dim = X_train_tensor.shape[1]
model = ChurnANN(input_features=input_dim)
print(model)


# Loss function and Optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 20
best_val_loss = float("inf")

for epoch in range(epochs):

    # --- 1. TRAINING (Model learns here) ---
    model.train()
    train_loss = 0

    for X_batch, y_batch in train_loader:
        # Forward pass (predict + calculate error)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        # Backward pass (learn + update weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    # --- 2. VALIDATION (Only checking, NO learning) ---
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            # Forward pass only
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    # Save weights whenever validation gets better
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "Models/churn_ann.pth")

    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

# 1. Load the best saved weights back into the model
model.load_state_dict(torch.load("Models/churn_ann.pth", weights_only=True))


# 2. Switch to exam mode and predict on Test Data
model.eval()
with torch.no_grad():
    logits = model(X_test_tensor)
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.30).int()
# 3. Convert PyTorch tensors to simple 1D NumPy arrays
y_probs = probs.numpy().ravel()
y_preds = preds.numpy().ravel()


# 4. Print Test Set Metrics
print("\n--- Test Set Results ---")
print("Accuracy :", round(accuracy_score(y_test, y_preds), 4))
print("Precision:", round(precision_score(y_test, y_preds), 4))
print("Recall   :", round(recall_score(y_test, y_preds), 4))
print("F1-Score :", round(f1_score(y_test, y_preds), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_probs), 4))



print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_preds))
print("\nClassification Report:\n", classification_report(y_test, y_preds))














