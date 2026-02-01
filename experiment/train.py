import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import dataloader
import model


def train_model(net : nn.Module, train_loader, val_loader, num_epochs=100, device='cpu'):
    net.to(device)
    criterion = model.RMSELoss()
    optimizer = optim.AdamW(net.parameters(), weight_decay=0)

    for epoch in range(num_epochs):
        net.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch : torch.Tensor
            y_batch : torch.Tensor
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs : torch.Tensor = net(x_batch)
            loss : torch.Tensor = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x_batch.size(0)
        train_loss /= len(train_loader.dataset)

        net.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch : torch.Tensor
                y_batch : torch.Tensor
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                outputs : torch.Tensor = net(x_batch)
                loss : torch.Tensor = criterion(outputs, y_batch)
                val_loss += loss.item() * x_batch.size(0)
        val_loss /= len(val_loader.dataset)

        print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')


def test_model(net : nn.Module, test_loader, device='cpu'):
    net.to(device)
    net.eval()
    criterion_rmse = model.RMSELoss()
    criterion_pte = model.PTELoss()

    preds = []
    trues = []

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch : torch.Tensor
            y_batch : torch.Tensor
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            outputs : torch.Tensor = net(x_batch)
            out = outputs.squeeze(0)  # denormalize
            tgt = y_batch.squeeze(0)  # denormalize
            preds.append(out.detach().cpu().numpy())
            trues.append(tgt.detach().cpu().numpy())
    test_loss_rmse = criterion_rmse(torch.tensor(np.array(preds)), torch.tensor(np.array(trues))).item()
    test_loss_pte = criterion_pte(torch.tensor(np.array(preds)), torch.tensor(np.array(trues))).item()
    print(f'Test RMSE Loss: {test_loss_rmse:.4f}, Test PTE Loss: {test_loss_pte:.4f}')

    preds = np.stack(preds, axis=0)
    trues = np.stack(trues, axis=0)
    num_steps, d = preds.shape
    time_axis = np.arange(num_steps)
    fig, axes = plt.subplots(d, 1, figsize=(10, 3 * d), sharex=True)
    if d == 1:
        axes = [axes]
    for i in range(d):
        axes[i].plot(time_axis, trues[:, i], label="Ground Truth", linewidth=2)
        axes[i].plot(time_axis, preds[:, i], label="Prediction", linestyle="--")
        axes[i].set_title(f"Channel {i}")
        axes[i].legend()
        axes[i].grid(True)
    axes[-1].set_xlabel("Time Step")
    plt.tight_layout()
    plt.savefig("./plot/test_prediction.png", dpi=500)


if __name__ == "__main__":
    # Hyperparameters
    window_size = 20
    horizon = 15
    batch_size = 32
    num_epochs = 10
    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')

    d = 64

    # Load dataset
    dataset = dataloader.EpidemicDataset(
        data_path="./data/us_hhs.txt",
        adj_path="./data/us_hhs-adj.txt",
        window_size=window_size,
        horizon=horizon,
        train_ratio=0.6,
        val_ratio=0.2,
    )

    train_loader = dataset.get_dataloader(batch_size=batch_size, mode='train', shuffle=True)
    val_loader = dataset.get_dataloader(batch_size=batch_size, mode='val', shuffle=False)
    test_loader = dataset.get_dataloader(batch_size=1, mode='test', shuffle=False)

    # Initialize model
    n_regions = dataset.num_regions
    net = model.EARTHModel(d=d, adj=dataset.adj_matrix)
    # net = model.VAR(window_size)

    # Initialize weights
    def init_weights(m):
        if isinstance(m, nn.Linear):
            m.weight.data.normal_(0, 0.1)
            m.bias.data.fill_(0)
    net.apply(init_weights)

    # Train the model
    train_model(net, train_loader, val_loader, num_epochs=num_epochs, device=device)

    # Test the model
    test_model(net, test_loader, device=device)