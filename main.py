import os
import sys
import torch
import argparse
from data_prep.dataset_generator import generate_uswp_dataset
from train_eval import run_experiments

def main():
    parser = argparse.ArgumentParser(description="USWP Pedestrian Walking Stability Prediction Experiment Runner")
    parser.add_argument('--epochs', type=int, default=12, help="Number of training epochs for standard models")
    parser.add_argument('--episodes', type=int, default=150, help="Number of episodes for few-shot learning models")
    parser.add_argument('--samples_train', type=int, default=80, help="Synthetic training samples per class")
    parser.add_argument('--samples_val', type=int, default=20, help="Synthetic validation samples per class")
    parser.add_argument('--samples_test', type=int, default=20, help="Synthetic test samples per class")
    args = parser.parse_args()

    # Paths setup
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data", "uswp_dataset")
    
    # 1. Generate Synthetic Dataset
    print("="*60)
    print("STEP 1: GENERATING SYNTHETIC PEDESTRIAN WALK CYCLES AND GEIs...")
    print("="*60)
    generate_uswp_dataset(
        base_dir=data_dir,
        samples_per_class=(args.samples_train, args.samples_val, args.samples_test),
        size=(88, 88)
    )
    
    # Device selection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device.upper()}")
    
    # 2. Run training and evaluation experiments
    print("\n" + "="*60)
    print("STEP 2: RUNNING USWP EXPERIMENTAL PIPELINE...")
    print("="*60)
    
    results = run_experiments(
        data_dir=data_dir,
        epochs=args.epochs,
        few_shot_episodes=args.episodes,
        device=device
    )
    
    # 3. Save Summary Markdown Report
    summary_path = os.path.join(base_dir, "results_summary.md")
    print(f"\nSaving results summary report to: {summary_path}")
    
    with open(summary_path, 'w') as f:
        f.write("# USWP Pedestrian Stability Experiment Results Summary\n\n")
        f.write("This report displays the results of running the USWP implementation pipeline ")
        f.write("using pedestrian Gait Energy Images (GEIs).\n\n")
        f.write("## Comparative Classification Accuracy\n\n")
        f.write("| Model | Methodology | Ours Acc (%) | Paper Acc (%) |\n")
        f.write("|---|---|:---:|:---:|\n")
        
        model_order = [
            'Support Vector Machine (SVM)', 'MobileNet', 'Vision Transformer', 'YOLOv8',
            'Prototypical Networks', 'Matching Networks', 'Relation Networks'
        ]
        
        for name in model_order:
            if name in results:
                data = results[name]
                f.write(f"| {name} | {data['method']} | {data['accuracy']:.2f}% | {data['paper_acc']:.2f}% |\n")
                
        f.write("\n## Standard Classifiers Detailed Reports (Test Set)\n\n")
        for name in ['Support Vector Machine (SVM)', 'MobileNet', 'Vision Transformer', 'YOLOv8']:
            if name in results:
                f.write(f"### {name} Classification Report\n")
                f.write("```\n")
                f.write(results[name]['report'])
                f.write("```\n\n")
                
    print("="*60)
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == '__main__':
    main()
