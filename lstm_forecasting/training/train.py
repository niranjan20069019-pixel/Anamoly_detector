# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import json
import os

class Trainer:
    def __init__(self, model, config, device='cpu'):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)
        
    def train_epoch(self, loader):
        self.model.train()
        epoch_loss = 0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            self.optimizer.zero_grad()
            predictions = self.model(batch_x)
            loss = self.criterion(predictions, batch_y)
            loss.backward()
            self.optimizer.step()
            epoch_loss += loss.item() * batch_x.size(0)
        return epoch_loss / len(loader.dataset)

    def evaluate_epoch(self, loader):
        self.model.eval()
        epoch_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                epoch_loss += loss.item() * batch_x.size(0)
        return epoch_loss / len(loader.dataset)

    def fit(self, X_train, y_train, X_val, y_val):
        train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))
        
        train_loader = DataLoader(train_dataset, batch_size=self.config.BATCH_SIZE, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=self.config.BATCH_SIZE, shuffle=False)
        
        best_val_loss = float('inf')
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(1, self.config.EPOCHS + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.evaluate_epoch(val_loader)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            
            print(f"Epoch {epoch}/{self.config.EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save current best state parameters
                torch.save(self.model.state_dict(), self.config.MODEL_PATH)
            else:
                patience_counter += 1
                if patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
                    print("Early stopping triggered!")
                    break
                    
        # Load the best weights
        if os.path.exists(self.config.MODEL_PATH):
            self.model.load_state_dict(torch.load(self.config.MODEL_PATH))
            
        # Save training metadata
        metadata = {
            'best_val_loss': best_val_loss,
            'history': history
        }
        with open(self.config.METADATA_PATH, 'w') as f:
            json.dump(metadata, f, indent=4)
            
        return history
