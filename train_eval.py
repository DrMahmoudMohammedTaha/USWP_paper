import os
import glob
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
from sklearn.svm import SVC

from models.mobilenet import MobileNetGEI
from models.vit import VisionTransformerGEI
from models.yolov8_clf import YOLOv8Classifier
from models.few_shot import PrototypicalNetwork, MatchingNetwork, RelationNetwork


class GEIDataset(Dataset):
    """
    Standard PyTorch Dataset for loading 2D Gait Energy Image (GEI) PNG files.
    """
    def __init__(self, split_dir, img_size=(88, 88)):
        self.split_dir = split_dir
        self.img_size = img_size
        self.class_names = ['Walk-Front', 'Walk-Side', 'Drunkenness', 'Violent']
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        self.image_paths = []
        self.labels = []
        
        for class_name in self.class_names:
            class_path = os.path.join(split_dir, class_name)
            search_pattern = os.path.join(class_path, "*.png")
            paths = glob.glob(search_pattern)
            
            for p in paths:
                self.image_paths.append(p)
                self.labels.append(self.class_to_idx[class_name])
                
        if len(self.image_paths) == 0:
            print(f"[Warning] No GEI images found in {split_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image as grayscale
        img = Image.open(path).convert('L')
        # Resize to standard size
        img = img.resize(self.img_size)
        
        # Convert to numpy array and normalize to [0.0, 1.0]
        img_arr = np.array(img, dtype=np.float32) / 255.0
        # Add channel dimension: [1, H, W]
        img_tensor = torch.tensor(img_arr).unsqueeze(0)
        
        return img_tensor, label


class FewShotEpisodeSampler:
    """
    Samples episodic tasks for few-shot learning: N-way, K-shot, Q-query.
    """
    def __init__(self, dataset, n_way=4, k_shot=5, q_query=5):
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        
        # Group indices by class label
        self.class_indices = {}
        for idx, label in enumerate(dataset.labels):
            if label not in self.class_indices:
                self.class_indices[label] = []
            self.class_indices[label].append(idx)

    def sample_episode(self):
        """
        Samples an episode: returns support set and query set tensors.
        support_x: [n_way * k_shot, 1, 88, 88]
        support_y: [n_way * k_shot] (local labels in [0, n_way - 1])
        query_x: [n_way * q_query, 1, 88, 88]
        query_y: [n_way * q_query] (local labels in [0, n_way - 1])
        """
        # 1. Sample N classes (N-way)
        sampled_classes = random.sample(list(self.class_indices.keys()), self.n_way)
        
        support_x_list = []
        support_y_list = []
        query_x_list = []
        query_y_list = []
        
        for local_class_idx, class_label in enumerate(sampled_classes):
            all_indices = self.class_indices[class_label]
            # Sample K support and Q query samples
            sampled_indices = random.sample(all_indices, self.k_shot + self.q_query)
            
            support_indices = sampled_indices[:self.k_shot]
            query_indices = sampled_indices[self.k_shot:]
            
            for idx in support_indices:
                img_tensor, _ = self.dataset[idx]
                support_x_list.append(img_tensor.unsqueeze(0))
                support_y_list.append(local_class_idx)
                
            for idx in query_indices:
                img_tensor, _ = self.dataset[idx]
                query_x_list.append(img_tensor.unsqueeze(0))
                query_y_list.append(local_class_idx)
                
        # Stack all samples to make batch tensors
        support_x = torch.cat(support_x_list, dim=0) # [n_way * k_shot, 1, H, W]
        support_y = torch.tensor(support_y_list, dtype=torch.long)
        query_x = torch.cat(query_x_list, dim=0)     # [n_way * q_query, 1, H, W]
        query_y = torch.tensor(query_y_list, dtype=torch.long)
        
        return support_x, support_y, query_x, query_y


def train_classifier(model, train_loader, val_loader, epochs=10, lr=0.001, device="cpu"):
    """
    Generic training loop for standard classification models (MobileNet, ViT, YOLOv8-PyTorch).
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        train_loss = running_loss / total
        train_acc = correct / total
        
        # Validation
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        val_loss = val_running_loss / val_total
        val_acc = val_correct / val_total
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
        print(f"Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        
    return best_val_acc


def evaluate_classifier(model, test_loader, device="cpu"):
    """
    Evaluates a standard classifier model on test set.
    Returns: accuracy, precision, recall, f1, classification_report
    """
    model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    
    class_report = classification_report(
        all_labels, all_preds, 
        target_names=['Walk-Front', 'Walk-Side', 'Drunkenness', 'Violent'], 
        zero_division=0
    )
    
    return accuracy, precision, recall, f1, class_report


# =====================================================================
# Few-Shot Learning training & evaluation
# =====================================================================

def train_few_shot_model(model_name, model, train_sampler, val_sampler, episodes=200, val_episodes=50, lr=0.001, device="cpu"):
    """
    Trains Prototypical, Matching, or Relation Networks in an episodic loop.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Matching and Prototypical use CrossEntropyLoss on log probabilities / logits
    # Relation Network uses MSE Loss on similarity scores
    relation_criterion = nn.MSELoss()
    
    for ep in range(episodes):
        model.train()
        support_x, support_y, query_x, query_y = train_sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)
        
        optimizer.zero_grad()
        
        if model_name == 'Prototypical':
            # Returns logits: [n_query, n_way]
            logits = model(support_x, query_x, train_sampler.n_way, train_sampler.k_shot)
            loss = F.cross_entropy(logits, query_y)
            _, preds = logits.max(dim=1)
            acc = preds.eq(query_y).float().mean().item()
            
        elif model_name == 'Matching':
            # Matching network needs support one-hot labels
            support_y_onehot = F.one_hot(support_y, num_classes=train_sampler.n_way).float()
            probs = model(support_x, query_x, support_y_onehot, train_sampler.n_way, train_sampler.k_shot)
            # Clip for numerical stability in cross-entropy log
            loss = -torch.mean(torch.log(torch.clamp(probs, 1e-8, 1.0))[torch.arange(query_y.size(0)), query_y])
            _, preds = probs.max(dim=1)
            acc = preds.eq(query_y).float().mean().item()
            
        elif model_name == 'Relation':
            # Returns relation scores: [n_query, n_way]
            scores = model(support_x, query_x, train_sampler.n_way, train_sampler.k_shot)
            # Create target: 1 if query class == support class, 0 otherwise
            targets = F.one_hot(query_y, num_classes=train_sampler.n_way).float()
            loss = relation_criterion(scores, targets)
            _, preds = scores.max(dim=1)
            acc = preds.eq(query_y).float().mean().item()
            
        loss.backward()
        optimizer.step()
        
        if (ep + 1) % 50 == 0 or ep == 0:
            # Run Validation
            val_acc = eval_few_shot_model(model_name, model, val_sampler, val_episodes, device)
            print(f"Few-Shot [{model_name}] Episode {ep+1:03d}/{episodes:03d} | Train Loss: {loss.item():.4f} Train Acc: {acc:.4f} | Val Acc: {val_acc:.4f}")


def eval_few_shot_model(model_name, model, sampler, episodes=50, device="cpu"):
    """
    Evaluates a few-shot learning model on episodic tasks.
    Returns: Average accuracy over validation episodes.
    """
    model.to(device)
    model.eval()
    
    accuracies = []
    
    with torch.no_grad():
        for _ in range(episodes):
            support_x, support_y, query_x, query_y = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)
            
            if model_name == 'Prototypical':
                logits = model(support_x, query_x, sampler.n_way, sampler.k_shot)
                _, preds = logits.max(dim=1)
                
            elif model_name == 'Matching':
                support_y_onehot = F.one_hot(support_y, num_classes=sampler.n_way).float()
                probs = model(support_x, query_x, support_y_onehot, sampler.n_way, sampler.k_shot)
                _, preds = probs.max(dim=1)
                
            elif model_name == 'Relation':
                scores = model(support_x, query_x, sampler.n_way, sampler.k_shot)
                _, preds = scores.max(dim=1)
                
            acc = preds.eq(query_y).float().mean().item()
            accuracies.append(acc)
            
    return np.mean(accuracies)


# =====================================================================
# Main orchestration and comparison
# =====================================================================

def run_experiments(data_dir, epochs=10, few_shot_episodes=200, device="cpu"):
    """
    Loads data, trains all models, evaluates them, and displays comparative results.
    """
    print(f"Loading datasets from {data_dir}...")
    train_dataset = GEIDataset(os.path.join(data_dir, 'train'))
    val_dataset = GEIDataset(os.path.join(data_dir, 'val'))
    test_dataset = GEIDataset(os.path.join(data_dir, 'test'))
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    results = {}
    
    # ----------------------------------------------------
    # 1. Train Support Vector Machine (SVM) Baseline
    # ----------------------------------------------------
    print("\n" + "="*50)
    print("Running Support Vector Machine (SVM) baseline classification experiment...")
    print("="*50)
    
    def extract_svm_features(dataset):
        features_list = []
        labels_list = []
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        for inputs, labels in loader:
            # Downsample from [B, 1, 88, 88] to [B, 1, 44, 44]
            inputs_downsampled = F.interpolate(inputs, size=(44, 44), mode='bilinear', align_corners=False)
            # Flatten to [B, 1936]
            flattened = inputs_downsampled.view(inputs.size(0), -1)
            features_list.append(flattened.numpy())
            labels_list.append(labels.numpy())
        X = np.concatenate(features_list, axis=0)
        y = np.concatenate(labels_list, axis=0)
        return X, y

    X_train, y_train = extract_svm_features(train_dataset)
    X_test, y_test = extract_svm_features(test_dataset)

    svm_clf = SVC(kernel='linear', C=1.0)
    svm_clf.fit(X_train, y_train)
    y_pred = svm_clf.predict(X_test)
    
    svm_acc = accuracy_score(y_test, y_pred)
    svm_prec, svm_rec, svm_f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
    svm_rep = classification_report(
        y_test, y_pred,
        target_names=['Walk-Front', 'Walk-Side', 'Drunkenness', 'Violent'],
        zero_division=0
    )
    
    print(f"SVM Test Accuracy: {svm_acc * 100:.2f}%")
    print(svm_rep)
    results['Support Vector Machine (SVM)'] = {
        'method': 'Classical ML (Linear SVM)',
        'accuracy': svm_acc * 100,
        'paper_acc': 75.40,
        'report': svm_rep
    }

    # ----------------------------------------------------
    # 2. Train MobileNet
    # ----------------------------------------------------
    print("\n" + "="*50)
    print("Running MobileNet classification experiment...")
    print("="*50)
    mobilenet = MobileNetGEI(num_classes=4, use_fallback=True)
    train_classifier(mobilenet, train_loader, val_loader, epochs=epochs, lr=0.001, device=device)
    mn_acc, mn_prec, mn_rec, mn_f1, mn_rep = evaluate_classifier(mobilenet, test_loader, device=device)
    print(f"MobileNet Test Accuracy: {mn_acc * 100:.2f}%")
    print(mn_rep)
    results['MobileNet'] = {
        'method': 'Efficient lightweight CNN',
        'accuracy': mn_acc * 100,
        'paper_acc': 91.00,
        'report': mn_rep
    }
    
    # ----------------------------------------------------
    # 3. Train Vision Transformer (ViT)
    # ----------------------------------------------------
    print("\n" + "="*50)
    print("Running Vision Transformer (ViT) classification experiment...")
    print("="*50)
    vit = VisionTransformerGEI(img_size=88, patch_size=8, num_classes=4, embed_dim=128, depth=4, num_heads=4)
    train_classifier(vit, train_loader, val_loader, epochs=epochs, lr=0.0005, device=device)
    vit_acc, vit_prec, vit_rec, vit_f1, vit_rep = evaluate_classifier(vit, test_loader, device=device)
    print(f"Vision Transformer Test Accuracy: {vit_acc * 100:.2f}%")
    print(vit_rep)
    results['Vision Transformer'] = {
        'method': 'Self-attention mechanism',
        'accuracy': vit_acc * 100,
        'paper_acc': 95.83,
        'report': vit_rep
    }

    # ----------------------------------------------------
    # 4. Train YOLOv8-cls (PyTorch Mode)
    # ----------------------------------------------------
    print("\n" + "="*50)
    print("Running YOLOv8-cls classification experiment...")
    print("="*50)
    yolov8 = YOLOv8Classifier(num_classes=4, use_pytorch=True)
    yolov8.fit_pytorch(train_loader, val_loader, epochs=epochs, lr=0.001, device=device)
    yolo_acc, yolo_prec, yolo_rec, yolo_f1, yolo_rep = evaluate_classifier(yolov8.model, test_loader, device=device)
    print(f"YOLOv8 Test Accuracy: {yolo_acc * 100:.2f}%")
    print(yolo_rep)
    results['YOLOv8'] = {
        'method': 'End-to-end image classification',
        'accuracy': yolo_acc * 100,
        'paper_acc': 97.00,
        'report': yolo_rep
    }

    # ----------------------------------------------------
    # Few-Shot Learning Setup
    # ----------------------------------------------------
    # We evaluate in a 4-way 5-shot setting (N=4, K=5)
    train_sampler = FewShotEpisodeSampler(train_dataset, n_way=4, k_shot=5, q_query=5)
    val_sampler = FewShotEpisodeSampler(val_dataset, n_way=4, k_shot=5, q_query=5)
    test_sampler = FewShotEpisodeSampler(test_dataset, n_way=4, k_shot=5, q_query=5)

    # ----------------------------------------------------
    # 5. Prototypical Networks
    # ----------------------------------------------------
    print("\n" + "="*50)
    print("Running Prototypical Networks few-shot experiment...")
    print("="*50)
    proto_net = PrototypicalNetwork()
    train_few_shot_model('Prototypical', proto_net, train_sampler, val_sampler, episodes=few_shot_episodes, device=device)
    proto_acc = eval_few_shot_model('Prototypical', proto_net, test_sampler, episodes=100, device=device)
    print(f"Prototypical Networks Test Accuracy (5-shot): {proto_acc * 100:.2f}%")
    results['Prototypical Networks'] = {
        'method': 'Distance-based prototype learning',
        'accuracy': proto_acc * 100,
        'paper_acc': 82.50,
        'report': 'N/A (Few-shot episodic evaluation)'
    }

    # ----------------------------------------------------
    # 6. Matching Networks
    # ----------------------------------------------------
    print("\n" + "="*50)
    print("Running Matching Networks few-shot experiment...")
    print("="*50)
    matching_net = MatchingNetwork()
    train_few_shot_model('Matching', matching_net, train_sampler, val_sampler, episodes=few_shot_episodes, device=device)
    matching_acc = eval_few_shot_model('Matching', matching_net, test_sampler, episodes=100, device=device)
    print(f"Matching Networks Test Accuracy (5-shot): {matching_acc * 100:.2f}%")
    results['Matching Networks'] = {
        'method': 'Attention-based embedding',
        'accuracy': matching_acc * 100,
        'paper_acc': 92.50,
        'report': 'N/A (Few-shot episodic evaluation)'
    }

    # ----------------------------------------------------
    # 7. Relation Networks
    # ----------------------------------------------------
    print("\n" + "="*50)
    print("Running Relation Networks few-shot experiment...")
    print("="*50)
    relation_net = RelationNetwork()
    train_few_shot_model('Relation', relation_net, train_sampler, val_sampler, episodes=few_shot_episodes, device=device)
    relation_acc = eval_few_shot_model('Relation', relation_net, test_sampler, episodes=100, device=device)
    print(f"Relation Networks Test Accuracy (5-shot): {relation_acc * 100:.2f}%")
    results['Relation Networks'] = {
        'method': 'Learnable Similarity Module',
        'accuracy': relation_acc * 100,
        'paper_acc': 70.94,
        'report': 'N/A (Few-shot episodic evaluation)'
    }
    
    # ----------------------------------------------------
    # Comparison summary printing
    # ----------------------------------------------------
    print("\n" + "="*80)
    print("EXPERIMENTAL SUMMARY AND COMPARISON WITH PAPER")
    print("="*80)
    print(f"{'Model':<30} | {'Methodology':<35} | {'Ours Acc':<15} | {'Paper Acc':<10}")
    print("-"*95)
    for model_name, data in results.items():
        print(f"{model_name:<30} | {data['method']:<35} | {data['accuracy']:>13.2f}% | {data['paper_acc']:>8.2f}%")
    print("="*95)
    
    return results
