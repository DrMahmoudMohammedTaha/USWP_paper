import os
import json

def generate_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # Helper function to append markdown cell
    def add_markdown(source_list):
        notebook["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source_list]
        })

    # Helper function to append code cell
    def add_code(source_list):
        notebook["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source_list]
        })

    # Cell 1: Markdown Title
    add_markdown([
        "# USWP: Unstable and Stable Walking Pedestrian Prediction Pipeline",
        "",
        "This notebook covers the complete workflow of the method described in the paper **\"USWP: Unstable and Stable Walking Pedestrian Prediction Using GEI and Hybrid Deep–Few-Shot Learning Models\"**.",
        "",
        "### Steps Included:",
        "1. **Environment Setup & Imports**: Load standard machine learning and visualization libraries.",
        "2. **Data Generation**: Generate pedestrian walk cycles frame-by-frame (`Walk-Front`, `Walk-Side`, `Drunkenness`, `Violent`) and compile them into Gait Energy Images (GEIs).",
        "3. **Dataset Visualization**: Inspect the generated GEIs for stable vs unstable behaviors.",
        "4. **Standard Classifiers & SVM Baseline**: Train and evaluate **Support Vector Machine (SVM)**, **MobileNet**, **Vision Transformer (ViT)**, and **YOLOv8** (PyTorch mode).",
        "5. **Few-Shot Learning**: Train and evaluate **Prototypical**, **Matching**, and **Relation Networks** in an episodic loop.",
        "6. **Comparative Performance Analysis**: Summarize metrics and plot comparative accuracy charts.",
        "7. **Inference pipeline**: Run a prediction on a single test GEI."
    ])

    # Cell 2: Code - Imports & Config
    add_code([
        "import os",
        "import sys",
        "import glob",
        "import random",
        "import numpy as np",
        "import torch",
        "import torch.nn as nn",
        "import torch.nn.functional as F",
        "from torch.utils.data import Dataset, DataLoader",
        "from PIL import Image",
        "import matplotlib.pyplot as plt",
        "from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support",
        "from sklearn.svm import SVC",
        "",
        "# Ensure experimental models are in path",
        "sys.path.append(os.path.abspath('.'))",
        "",
        "# Select device",
        "device = 'cuda' if torch.cuda.is_available() else 'cpu'",
        "print(f'Using device: {device.upper()}')"
    ])

    # Cell 3: Code - Dataset Generation
    add_code([
        "# Generate the synthetic dataset split into train, val, and test",
        "from data_prep.dataset_generator import generate_uswp_dataset",
        "",
        "data_dir = os.path.join('data', 'uswp_dataset')",
        "generate_uswp_dataset(",
        "    base_dir=data_dir,",
        "    samples_per_class=(60, 15, 15), # train, val, test",
        "    size=(88, 88)",
        ")"
    ])

    # Cell 4: Code - Dataset Visualization
    add_code([
        "# Visualize samples from each class using Matplotlib",
        "classes = ['Walk-Front', 'Walk-Side', 'Drunkenness', 'Violent']",
        "fig, axes = plt.subplots(1, 4, figsize=(15, 4))",
        "",
        "for idx, cls in enumerate(classes):",
        "    class_path = os.path.join(data_dir, 'train', cls)",
        "    img_paths = glob.glob(os.path.join(class_path, '*.png'))",
        "    if img_paths:",
        "        img = Image.open(img_paths[0])",
        "        axes[idx].imshow(img, cmap='gray')",
        "        axes[idx].set_title(f'{cls} (GEI)')",
        "        axes[idx].axis('off')",
        "    else:",
        "        axes[idx].text(0.5, 0.5, 'No Image', ha='center', va='center')",
        "        axes[idx].axis('off')",
        "",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # Cell 5: Code - Loading datasets & Episodic sampler
    add_code([
        "from train_eval import GEIDataset, FewShotEpisodeSampler",
        "",
        "train_dataset = GEIDataset(os.path.join(data_dir, 'train'))",
        "val_dataset = GEIDataset(os.path.join(data_dir, 'val'))",
        "test_dataset = GEIDataset(os.path.join(data_dir, 'test'))",
        "",
        "train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)",
        "val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)",
        "test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)",
        "",
        "print(f'Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}, Test samples: {len(test_dataset)}')"
    ])

    # Cell 6: Code - Train Standard Classifiers
    add_code([
        "from models.mobilenet import MobileNetGEI",
        "from models.vit import VisionTransformerGEI",
        "from models.yolov8_clf import YOLOv8Classifier",
        "from train_eval import train_classifier, evaluate_classifier",
        "",
        "standard_results = {}",
        "epochs = 8",
        "",
        "# 1. Support Vector Machine (SVM) Baseline",
        "print('Training SVM baseline...')",
        "def extract_svm_features(dataset):",
        "    features_list = []",
        "    labels_list = []",
        "    loader = DataLoader(dataset, batch_size=32, shuffle=False)",
        "    for inputs, labels in loader:",
        "        inputs_downsampled = F.interpolate(inputs, size=(44, 44), mode='bilinear', align_corners=False)",
        "        flattened = inputs_downsampled.view(inputs.size(0), -1)",
        "        features_list.append(flattened.numpy())",
        "        labels_list.append(labels.numpy())",
        "    return np.concatenate(features_list, axis=0), np.concatenate(labels_list, axis=0)",
        "",
        "X_train, y_train = extract_svm_features(train_dataset)",
        "X_test, y_test = extract_svm_features(test_dataset)",
        "svm_clf = SVC(kernel='linear', C=1.0)",
        "svm_clf.fit(X_train, y_train)",
        "y_pred = svm_clf.predict(X_test)",
        "svm_acc = accuracy_score(y_test, y_pred)",
        "svm_rep = classification_report(y_test, y_pred, target_names=classes, zero_division=0)",
        "standard_results['Support Vector Machine (SVM)'] = (svm_acc, svm_rep)",
        "",
        "# 2. MobileNet",
        "print('\\nTraining MobileNet...')",
        "mobilenet = MobileNetGEI(num_classes=4, use_fallback=True)",
        "train_classifier(mobilenet, train_loader, val_loader, epochs=epochs, lr=0.001, device=device)",
        "mn_acc, mn_prec, mn_rec, mn_f1, mn_rep = evaluate_classifier(mobilenet, test_loader, device=device)",
        "standard_results['MobileNet'] = (mn_acc, mn_rep)",
        "",
        "# 3. Vision Transformer (ViT)",
        "print('\\nTraining Vision Transformer...')",
        "vit = VisionTransformerGEI(img_size=88, patch_size=8, num_classes=4, embed_dim=128, depth=4, num_heads=4)",
        "train_classifier(vit, train_loader, val_loader, epochs=epochs, lr=0.0005, device=device)",
        "vit_acc, vit_prec, vit_rec, vit_f1, vit_rep = evaluate_classifier(vit, test_loader, device=device)",
        "standard_results['Vision Transformer'] = (vit_acc, vit_rep)",
        "",
        "# 4. YOLOv8 (PyTorch mode)",
        "print('\\nTraining YOLOv8...')",
        "yolov8 = YOLOv8Classifier(num_classes=4, use_pytorch=True)",
        "yolov8.fit_pytorch(train_loader, val_loader, epochs=epochs, lr=0.001, device=device)",
        "yolo_acc, yolo_prec, yolo_rec, yolo_f1, yolo_rep = evaluate_classifier(yolov8.model, test_loader, device=device)",
        "standard_results['YOLOv8'] = (yolo_acc, yolo_rep)"
    ])

    # Cell 7: Code - Train Few-Shot Models
    add_code([
        "from models.few_shot import PrototypicalNetwork, MatchingNetwork, RelationNetwork",
        "from train_eval import train_few_shot_model, eval_few_shot_model",
        "",
        "few_shot_results = {}",
        "episodes = 80",
        "",
        "# Episodic samplers (4-way 5-shot setting)",
        "train_sampler = FewShotEpisodeSampler(train_dataset, n_way=4, k_shot=5, q_query=5)",
        "val_sampler = FewShotEpisodeSampler(val_dataset, n_way=4, k_shot=5, q_query=5)",
        "test_sampler = FewShotEpisodeSampler(test_dataset, n_way=4, k_shot=5, q_query=5)",
        "",
        "# 1. Prototypical Networks",
        "print('Training Prototypical Networks...')",
        "proto_net = PrototypicalNetwork()",
        "train_few_shot_model('Prototypical', proto_net, train_sampler, val_sampler, episodes=episodes, device=device)",
        "proto_acc = eval_few_shot_model('Prototypical', proto_net, test_sampler, episodes=50, device=device)",
        "few_shot_results['Prototypical Networks'] = proto_acc",
        "",
        "# 2. Matching Networks",
        "print('\\nTraining Matching Networks...')",
        "matching_net = MatchingNetwork()",
        "train_few_shot_model('Matching', matching_net, train_sampler, val_sampler, episodes=episodes, device=device)",
        "matching_acc = eval_few_shot_model('Matching', matching_net, test_sampler, episodes=50, device=device)",
        "few_shot_results['Matching Networks'] = matching_acc",
        "",
        "# 3. Relation Networks",
        "print('\\nTraining Relation Networks...')",
        "relation_net = RelationNetwork()",
        "train_few_shot_model('Relation', relation_net, train_sampler, val_sampler, episodes=episodes, device=device)",
        "relation_acc = eval_few_shot_model('Relation', relation_net, test_sampler, episodes=50, device=device)",
        "few_shot_results['Relation Networks'] = relation_acc"
    ])

    # Cell 8: Code - Metrics Comparison and Plotting
    add_code([
        "# Compile results",
        "models_list = ['Support Vector Machine (SVM)', 'MobileNet', 'Vision Transformer', 'YOLOv8', 'Prototypical Networks', 'Matching Networks', 'Relation Networks']",
        "simulated_acc = [",
        "    standard_results['Support Vector Machine (SVM)'][0] * 100,",
        "    standard_results['MobileNet'][0] * 100,",
        "    standard_results['Vision Transformer'][0] * 100,",
        "    standard_results['YOLOv8'][0] * 100,",
        "    few_shot_results['Prototypical Networks'] * 100,",
        "    few_shot_results['Matching Networks'] * 100,",
        "    few_shot_results['Relation Networks'] * 100",
        "]",
        "paper_acc = [75.40, 91.00, 95.83, 97.00, 82.50, 92.50, 70.94]",
        "",
        "# Print Table",
        "print('=' * 85)",
        "print(f'{ \"Model\":<30 } | { \"Ours Acc (%)\":<15 } | { \"Paper Acc (%)\":<12 }')",
        "print('-' * 85)",
        "for i, model_name in enumerate(models_list):",
        "    print(f'{model_name:<30} | {simulated_acc[i]:>13.2f}% | {paper_acc[i]:>10.2f}%')",
        "print('=' * 85)",
        "",
        "# Plotting Accuracy Bar Chart",
        "x = np.arange(len(models_list))",
        "width = 0.35",
        "",
        "fig, ax = plt.subplots(figsize=(12, 6))",
        "rects1 = ax.bar(x - width/2, simulated_acc, width, label='Ours (Replicated)', color='#4c72b0')",
        "rects2 = ax.bar(x + width/2, paper_acc, width, label='Paper (USWP)', color='#c44e52')",
        "",
        "ax.set_ylabel('Accuracy (%)')",
        "ax.set_title('Comparative Accuracy: Our Replicated Pipeline vs USWP Paper')",
        "ax.set_xticks(x)",
        "ax.set_xticklabels(models_list, rotation=15)",
        "ax.set_ylim(0, 110)",
        "ax.legend()",
        "",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # Cell 9: Code - Inference Example
    add_code([
        "# Inference Pipeline: Load a single test image and predict class",
        "def predict_stability(image_path, model, model_name, device='cpu'):",
        "    img = Image.open(image_path).convert('L')",
        "    img = img.resize((88, 88))",
        "    img_arr = np.array(img, dtype=np.float32) / 255.0",
        "    ",
        "    if model_name == 'Support Vector Machine (SVM)':",
        "        # Downsample to 44x44 and flatten",
        "        img_44 = np.array(img.resize((44, 44)), dtype=np.float32) / 255.0",
        "        flat_feat = img_44.flatten().reshape(1, -1)",
        "        pred_idx = model.predict(flat_feat)[0]",
        "    else:",
        "        img_tensor = torch.tensor(img_arr).unsqueeze(0).unsqueeze(0).to(device)",
        "        model.to(device)",
        "        model.eval()",
        "        with torch.no_grad():",
        "            output = model(img_tensor)",
        "            _, predicted = output.max(1)",
        "            pred_idx = predicted.item()",
        "    ",
        "    pred_class = classes[pred_idx]",
        "    stability = 'STABLE' if pred_idx in [0, 1] else 'UNSTABLE'",
        "    print(f'[{model_name}] Predicted: {pred_class} ({stability})')",
        "    return pred_class",
        "",
        "# Select a random test image",
        "test_class = random.choice(classes)",
        "test_class_dir = os.path.join(data_dir, 'test', test_class)",
        "test_img_paths = glob.glob(os.path.join(test_class_dir, '*.png'))",
        "",
        "if test_img_paths:",
        "    test_image = random.choice(test_img_paths)",
        "    print(f'Ground Truth Class: {test_class}')",
        "    ",
        "    # Plot the query image",
        "    plt.figure(figsize=(3, 3))",
        "    plt.imshow(Image.open(test_image), cmap='gray')",
        "    plt.title(f'Query: {test_class}')",
        "    plt.axis('off')",
        "    plt.show()",
        "    ",
        "    # Predictions",
        "    predict_stability(test_image, svm_clf, 'Support Vector Machine (SVM)', device)",
        "    predict_stability(test_image, mobilenet, 'MobileNet', device)",
        "    predict_stability(test_image, vit, 'Vision Transformer', device)",
        "    predict_stability(test_image, yolov8.model, 'YOLOv8', device)",
        "else:",
        "    print('No test images available.')"
    ])

    # Write notebook file
    notebook_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uswp_pipeline.ipynb")
    with open(notebook_path, 'w') as f:
        json.dump(notebook, f, indent=2)
    print(f"Jupyter Notebook successfully created at {notebook_path}")

if __name__ == '__main__':
    generate_notebook()
