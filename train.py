
import torch
import time


def train_one_epoch(model, loader, criterion,
                    optimizer, device, max_batches=None):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0
    start = time.time()

    for batch_idx, (images, labels) in enumerate(loader):

        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return {
        "loss": running_loss / total,
        "accuracy": 100.0 * correct / total,
        "time": time.time() - start,
        "samples": total
    }


@torch.no_grad()
def evaluate(model, loader, criterion,
             device, max_batches=None):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    start = time.time()

    for batch_idx, (images, labels) in enumerate(loader):

        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return {
        "loss": running_loss / total,
        "accuracy": 100.0 * correct / total,
        "time": time.time() - start,
        "samples": total
    }
