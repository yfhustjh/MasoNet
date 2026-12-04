import os
import json
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc)
from sklearn.preprocessing import label_binarize
from MasoNet import MasoNet

def set_seed(seed: int = 96):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    set_seed(96)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    test_image_path = r"E:\MasoNet\Testing"
    class_indices_path = "class_indices.json"
    model_weight_path = r"E:\MasoNet\best.pth"
    output_dir = "./outputs"
    model_name = "MasoNet"
    os.makedirs(output_dir, exist_ok=True)
    print(f"using {device} device.")
    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    assert os.path.exists(test_image_path), "Test image path does not exist."
    assert os.path.exists(class_indices_path), "Class indices file does not exist."
    assert os.path.exists(model_weight_path), "Model weight file does not exist."
    with open(class_indices_path, "r", encoding="utf-8") as f:
        raw_cla_dict = json.load(f)
    idx_to_cla = {int(k): v for k, v in raw_cla_dict.items()}
    cla_to_idx = {v: int(k) for k, v in raw_cla_dict.items()}
    num_classes = len(idx_to_cla)
    print(f"Loaded class indices: {idx_to_cla}, num_classes={num_classes}")
    test_img_paths = []
    y_true = []
    for class_name in os.listdir(test_image_path):
        class_folder_path = os.path.join(test_image_path, class_name)
        if not os.path.isdir(class_folder_path):
            continue
        if class_name not in cla_to_idx:
            print(f"Warning: Skip unknown class {class_name}")
            continue
        class_label = cla_to_idx[class_name]
        for img_file in os.listdir(class_folder_path):
            img_suffix = img_file.lower()
            if img_suffix.endswith((".jpg", ".jpeg", ".png")):
                img_full_path = os.path.join(class_folder_path, img_file)
                test_img_paths.append(img_full_path)
                y_true.append(class_label)
    assert len(test_img_paths) > 0, "No test images loaded, check your path."
    print(f"Loaded {len(test_img_paths)} test images, {num_classes} classes.")
    net = MasoNet(num_classes=num_classes).to(device)
    net.load_state_dict(torch.load(model_weight_path, map_location=device, weights_only=True))
    net.eval()
    print("Loaded model weights successfully.")
    y_pred = []
    y_prob = []
    with torch.no_grad():
        for idx, img_path in enumerate(test_img_paths):
            try:
                img = Image.open(img_path).convert('RGB')
                img_tensor = data_transform(img)
                img_tensor = torch.unsqueeze(img_tensor, dim=0)
                img_tensor = img_tensor.to(device)
                outputs = net(img_tensor)
                prob = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                pred_label = np.argmax(prob)
                y_pred.append(pred_label)
                y_prob.append(prob)
                if (idx + 1) % 10 == 0 or (idx + 1) == len(test_img_paths):
                    print(f"Processed {idx + 1}/{len(test_img_paths)} images.")
            except Exception as e:
                print(f"Warning: Failed to process {img_path}, error: {e}")
                continue
    y_prob = np.array(y_prob)
    assert len(y_true) == len(y_pred), "True labels and pred labels length mismatch."
    test_acc = accuracy_score(y_true, y_pred)
    test_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    test_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    test_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    specificity_per_class = []
    for i in range(num_classes):
        tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        fp = np.sum(cm[:, i]) - cm[i, i]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificity_per_class.append(spec)
    macro_specificity = np.mean(specificity_per_class)
    class_weights = np.sum(cm, axis=1) / np.sum(cm)
    weighted_specificity = np.sum(np.array(specificity_per_class) * class_weights)
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
    auc_per_class = []
    fpr_dict = {}
    tpr_dict = {}
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        auc_score = auc(fpr, tpr)
        fpr_dict[i] = fpr
        tpr_dict[i] = tpr
        auc_per_class.append(auc_score)
    macro_auc = np.mean(auc_per_class)
    class_acc_list = []
    for i in range(num_classes):
        tp = cm[i, i]
        total = np.sum(cm[i, :])
        class_acc = tp / total if total > 0 else 0
        class_acc_list.append(class_acc)
    print("\n" + "="*60)
    print(f"{model_name} Test Performance Metrics")
    print("="*60)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Precision (Macro): {test_precision:.4f}")
    print(f"Test Recall (Macro): {test_recall:.4f}")
    print(f"Test F1‑Score (Macro): {test_f1:.4f}")
    print(f"Macro Specificity: {macro_specificity:.4f}")
    print(f"Weighted Specificity: {weighted_specificity:.4f}")
    print(f"Macro AUC: {macro_auc:.4f}")
    print("\n" + "-"*40)
    print("Per Class Metrics")
    print("-"*40)
    for idx in range(num_classes):
        class_name = idx_to_cla[idx]
        print(f"Class {class_name} (Label {idx}):")
        print(f"  Precision: {precision_per_class[idx]:.4f} | Recall: {recall_per_class[idx]:.4f}")
        print(f"  F1: {f1_per_class[idx]:.4f} | Specificity: {specificity_per_class[idx]:.4f}")
        print(f"  AUC: {auc_per_class[idx]:.4f} | Class Acc: {class_acc_list[idx]:.4f}")
    print("\nConfusion Matrix")
    print(cm)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'{model_name} Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(num_classes)
    class_names = [idx_to_cla[i] for i in range(num_classes)]
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    cm_save_path = os.path.join(output_dir, f'{model_name}_confusion_matrix.png')
    plt.savefig(cm_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    plt.figure(figsize=(8, 6))
    colors = ["blue", "red", "green", "orange", "purple", "brown"]
    for i in range(num_classes):
        plt.plot(fpr_dict[i], tpr_dict[i], color=colors[i % len(colors)],
                 lw=2, label=f'{idx_to_cla[i]} (AUC={auc_per_class[i]:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{model_name} ROC Curves (One‑vs‑Rest), Macro AUC={macro_auc:.4f}')
    plt.legend(loc="lower right")
    roc_save_path = os.path.join(output_dir, f'{model_name}_roc_curve.png')
    plt.savefig(roc_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    txt_save_path = os.path.join(output_dir, f'{model_name}_test_results.txt')
    with open(txt_save_path, 'w', encoding="utf-8") as f:
        f.write(f"{model_name} Test Performance Summary\n")
        f.write(f"Accuracy: {test_acc:.4f}\n")
        f.write(f"Precision (Macro): {test_precision:.4f}\n")
        f.write(f"Recall (Macro): {test_recall:.4f}\n")
        f.write(f"F1‑Score (Macro): {test_f1:.4f}\n")
        f.write(f"Macro Specificity: {macro_specificity:.4f}\n")
        f.write(f"Weighted Specificity: {weighted_specificity:.4f}\n")
        f.write(f"Macro AUC: {macro_auc:.4f}\n\n")
        f.write("Per Class Metrics\n")
        for idx in range(num_classes):
            class_name = idx_to_cla[idx]
            f.write(f"{class_name}(Label{idx}): P:{precision_per_class[idx]:.4f}, R:{recall_per_class[idx]:.4f}, "
                    f"F1:{f1_per_class[idx]:.4f}, Spec:{specificity_per_class[idx]:.4f}, AUC:{auc_per_class[idx]:.4f}, "
                    f"ClassAcc:{class_acc_list[idx]:.4f}\n")
        f.write("\nConfusion Matrix\n")
        f.write(np.array2string(cm, separator='\t'))

    print(f"\n✅ Test finished. Output files saved to {output_dir}:")
    print(f"  -> {model_name}_test_results.txt")
    print(f"  -> {model_name}_confusion_matrix.png")
    print(f"  -> {model_name}_roc_curve.png")

if __name__ == '__main__':
    main()
