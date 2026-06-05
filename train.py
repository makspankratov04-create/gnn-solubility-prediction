import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
import os

import config
from data import load_and_clean_data, scaffold_split, create_dataloader
from models import GCNModel  # можно заменить на GATModel / GATEdgeModel

# Создать папку для моделей, если её нет
os.makedirs(os.path.dirname(config.model_save_path), exist_ok=True)

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch)
        loss = criterion(pred.squeeze(), batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch).squeeze().cpu().numpy()
            true = batch.y.cpu().numpy()
            trues.append(true)
            preds.append(pred)
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    r2 = r2_score(trues, preds)
    rmse = np.sqrt(mean_squared_error(trues, preds))
    return r2, rmse

def run_exp():
    df = load_and_clean_data()
    train_idx, test_idx = scaffold_split(df)
    train_loader, test_loader = create_dataloader(df, train_idx, test_idx)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = GCNModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=config.patience)
    criterion = nn.MSELoss()

    best_rmse = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(1, config.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        r2, rmse = evaluate(model, test_loader, device)

        scheduler.step(rmse)

        if rmse < best_rmse:
            best_rmse = rmse
            best_state = model.state_dict().copy()
            torch.save(best_state, config.model_save_path)
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Test R²: {r2:.4f} | Test RMSE: {rmse:.4f}")

        if patience_counter >= config.patience:
            print(f"Early stopping triggered after {epoch} epochs without improvement.")
            break

    # Загружаем лучшую модель
    if best_state is not None:
        model.load_state_dict(best_state)
    final_r2, final_rmse = evaluate(model, test_loader, device)
    print(f"\nФинальные метрики (лучшая модель) — R²: {final_r2:.4f}, RMSE: {final_rmse:.4f}")
    print(f"Лучшая модель сохранена: {config.model_save_path}")

if __name__ == '__main__':
    run_exp()