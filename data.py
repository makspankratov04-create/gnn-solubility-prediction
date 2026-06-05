# _________________
# Работа с данными
# _________________
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data, DataLoader
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict
import random

import config

# __________________________
# загрузка и очистка данных
# __________________________
def load_and_clean_data():
    df = pd.read_csv(config.url)
    df = df.drop_duplicates(subset=['smiles']).reset_index(drop=True)
    print(f'загружено {len(df)} молекул')
    return df

# ___________________________________
# функция получения скелетов молекул
# ___________________________________
def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return smiles
    return Chem.MolToSmiles(scaffold)

# ___________________________________________
# Разделение на обучающую и тестовую выборки
# ___________________________________________
def scaffold_split(df):
    scaffold_to_indices = defaultdict(list)
    for idx, row in df.iterrows():          # исправлено: itterows -> iterrows
        smi = row['smiles']
        scaff = get_scaffold(smi)
        scaffold_to_indices[scaff].append(idx)

    scaffolds = list(scaffold_to_indices.keys())
    random.seed(config.seed)
    random.shuffle(scaffolds)

    split_idx = int((1 - config.test_size) * len(scaffolds))   # используем test_size из config
    train_scaffolds = scaffolds[:split_idx]
    test_scaffolds = scaffolds[split_idx:]

    train_idx = []
    for scaff in train_scaffolds:
        for idx in scaffold_to_indices[scaff]:
            train_idx.append(idx)

    test_idx = []
    for scaff in test_scaffolds:
        for idx in scaffold_to_indices[scaff]:
            test_idx.append(idx)

    print(f'train: {len(train_idx)}; test: {len(test_idx)}')
    return train_idx, test_idx

# __________________________________
# Создание графов признаков молекул
# __________________________________
def mol_to_graph(smiles, y):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # ___________________
    # Признаки атомов (7)
    # ___________________
    atom_feats_list = []   # переименовано, чтобы не конфликтовать с config.atom_features
    for atom in mol.GetAtoms():
        features = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetTotalValence(),
            atom.GetFormalCharge(),
            int(atom.GetIsAromatic()),
            atom.GetNumRadicalElectrons(),
            int(atom.IsInRing())
        ]
        atom_feats_list.append(features)

    x = torch.tensor(atom_feats_list, dtype=torch.float32)

    # _____________
    # Ребра молекул
    # _____________
    edge_list = []
    edge_attr_list = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_list.append([i, j])
        edge_list.append([j, i])

        bond_type = bond.GetBondType()
        if bond_type == Chem.rdchem.BondType.SINGLE:
            bt = [1, 0, 0, 0]
        elif bond_type == Chem.rdchem.BondType.DOUBLE:
            bt = [0, 1, 0, 0]
        elif bond_type == Chem.rdchem.BondType.TRIPLE:
            bt = [0, 0, 1, 0]
        elif bond_type == Chem.rdchem.BondType.AROMATIC:
            bt = [0, 0, 0, 1]
        else:
            bt = [0, 0, 0, 0]
        edge_attr_list.append(bt)
        edge_attr_list.append(bt)

    if len(edge_list) == 0:
        edge_list = [[0, 0]]
        edge_attr_list = [[0, 0, 0, 0]]

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32)

    data = Data(x=x, edge_attr=edge_attr, edge_index=edge_index)
    data.y = torch.tensor([y], dtype=torch.float32)
    return data

# ____________
# Dataloader'ы
# ____________
def create_dataloader(df, train_idx, test_idx):
    train_graphs = []
    for i in train_idx:
        g = mol_to_graph(df.iloc[i]['smiles'], df.iloc[i][config.target_column])
        if g is not None:
            train_graphs.append(g)

    test_graphs = []
    for i in test_idx:
        g = mol_to_graph(df.iloc[i]['smiles'], df.iloc[i][config.target_column])
        if g is not None:
            test_graphs.append(g)

    train_loader = DataLoader(train_graphs, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=config.batch_size, shuffle=False)  # shuffle=False для теста
    return train_loader, test_loader