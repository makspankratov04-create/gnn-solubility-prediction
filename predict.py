# predict.py – Загрузка модели и предсказание для новых SMILES

import torch
import numpy as np
from rdkit import Chem
from torch_geometric.data import Data

import config
from models import GCNModel   # убедитесь, что модель соответствует сохранённой
from data import mol_to_graph

def load_model(model_path=config.model_save_path, device='cpu'):
    model = GCNModel()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_smiles(smiles, model, device='cpu'):
    """Предсказывает LogS для одного SMILES."""
    g = mol_to_graph(smiles, 0.0)   # y фиктивный, не используется
    if g is None:
        return None
    # Добавляем batch-индекс (одна молекула)
    g.batch = torch.zeros(g.x.size(0), dtype=torch.long)
    g = g.to(device)
    with torch.no_grad():
        pred = model(g).item()
    return pred

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(device=device)

    test_smiles = [
    'CC(C)CC1=CC=C(C=C1)C(C)C(=O)O',  # ибупрофен
    'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',   # кофеин
    'CC(C)(C)NC(CC1=CC=C(C=C1)O)C(=O)O'  # атенолол
]
    for smi in test_smiles:
        pred = predict_smiles(smi, model, device)
        print(f"{smi} → {pred}")