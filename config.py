url = "C:/Users/user/PycharmProjects/PythonProject1/delaney-processed (1).csv"
target_column = 'measured log solubility in mols per litre'

# Scaffold split
test_size = 0.2
seed = 42

# признаки атомов
atom_features = 7

# модель
hidden_dim = 64
dropout = 0.3
heads = 4  # Для GAT

# обучение
batch_size = 32
epochs = 200
learning_rate = 0.001
weight_decay = 1e-2
patience = 25

# сохранение
model_save_path = 'models/best_gnn_model.pth'