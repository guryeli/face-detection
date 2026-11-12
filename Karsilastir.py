import os
import sys
import json
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime

# Project root and PYTHONPATH (for portability)
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Detector classes
from RetinaFace import RetinaFaceDetector  # noqa: E402
from MTCNN import MTCNNDetector  # noqa: E402

import importlib.util  # noqa: E402

# YOLOv8-Face is loaded via importlib because the filename contains a hyphen
_yolo_path = PROJECT_ROOT / "YOLOv8-Face.py"
yolo_spec = importlib.util.spec_from_file_location("YOLOv8_Face", str(_yolo_path))
yolo_module = importlib.util.module_from_spec(yolo_spec)
yolo_spec.loader.exec_module(yolo_module)
YOLOv8FaceDetector = yolo_module.YOLOv8FaceDetector

# Pull size labels from the shared module (consistent with the code)
from utils.face_metrics import SIZE_LABELS, SIZE_THRESHOLDS  # noqa: E402


class WIDERFaceEvaluator:
    def __init__(self, images_dir, gt_file):
        self.images_dir = images_dir
        self.gt_file = gt_file
        self.ground_truth = self.load_ground_truth()
        
    def load_ground_truth(self):
        """Load ground truth annotations from WIDER Face format"""
        gt_data = {}
        
        with open(self.gt_file, 'r') as f:
            lines = f.readlines()
        
        i = 0
        while i < len(lines):
            # Read image path
            img_path = lines[i].strip()
            i += 1
            
            # Read number of faces
            num_faces = int(lines[i].strip())
            i += 1
            
            # Read face annotations
            faces = []
            for j in range(num_faces):
                parts = lines[i].strip().split()
                if len(parts) >= 4:
                    x, y, w, h = map(int, parts[:4])
                    # Get blur, expression, illumination, invalid, occlusion, pose
                    blur = int(parts[4]) if len(parts) > 4 else 0
                    expression = int(parts[5]) if len(parts) > 5 else 0
                    illumination = int(parts[6]) if len(parts) > 6 else 0
                    invalid = int(parts[7]) if len(parts) > 7 else 0
                    occlusion = int(parts[8]) if len(parts) > 8 else 0
                    pose = int(parts[9]) if len(parts) > 9 else 0
                    
                    # Skip invalid faces
                    if invalid == 0 and w > 0 and h > 0:
                        faces.append({
                            'bbox': [x, y, w, h],
                            'blur': blur,
                            'expression': expression,
                            'illumination': illumination,
                            'occlusion': occlusion,
                            'pose': pose
                        })
                i += 1
            
            gt_data[img_path] = faces
        
        return gt_data
    
    def categorize_by_difficulty(self):
        """Categorize images by difficulty based on face size and attributes"""
        easy = []
        medium = []
        hard = []
        
        for img_path, faces in self.ground_truth.items():
            if not faces:
                continue
            
            # Calculate average face size
            avg_size = np.mean([max(f['bbox'][2], f['bbox'][3]) for f in faces])
            
            # Check for challenging attributes
            has_blur = any(f['blur'] >= 2 for f in faces)
            has_occlusion = any(f['occlusion'] >= 1 for f in faces)
            has_pose = any(f['pose'] >= 1 for f in faces)
            
            # ✅ FIX: categories aligned with the WIDER FACE standard
            if avg_size > 80 and not has_blur and not has_occlusion and not has_pose:
                easy.append(img_path)
            elif avg_size < 40 or (has_blur and has_occlusion):  # 30 -> 40 (WIDER standard)
                hard.append(img_path)
            else:
                medium.append(img_path)
        
        return easy, medium, hard
    
    def select_test_set(self, n_per_category=50):  # 30 -> 50 (more reliable)
        """Select random samples from each difficulty category"""
        easy, medium, hard = self.categorize_by_difficulty()
        
        random.seed(42)  # For reproducibility
        
        easy_samples = random.sample(easy, min(n_per_category, len(easy)))
        medium_samples = random.sample(medium, min(n_per_category, len(medium)))
        hard_samples = random.sample(hard, min(n_per_category, len(hard)))
        
        test_set = easy_samples + medium_samples + hard_samples
        
        # Create difficulty mapping
        difficulty_map = {}
        for img in easy_samples:
            difficulty_map[img] = 'Easy'
        for img in medium_samples:
            difficulty_map[img] = 'Medium'
        for img in hard_samples:
            difficulty_map[img] = 'Hard'
        
        return test_set, difficulty_map


class BenchmarkRunner:
    def __init__(self, evaluator):
        self.evaluator = evaluator
        
    def run_model_evaluation(self, detector, test_set, difficulty_map, output_dir):
        """Run full evaluation for a specific model"""
        model_name = detector.model_name
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}\n")
        
        # Create output directory for face crops
        model_output_dir = os.path.join(output_dir, f"{model_name.lower()}_cikti")
        os.makedirs(model_output_dir, exist_ok=True)
        
        # Statistics tracking
        stats = {
            'model': model_name,
            'total_images': len(test_set),
            'total_gt_faces': 0,
            'total_detections': 0,
            'total_tp': 0,
            'total_fp': 0,
            'total_fn': 0,
            'all_ious': [],
            'all_confidences': [],
            'all_times': [],
            'by_difficulty': {'Easy': {}, 'Medium': {}, 'Hard': {}},
            'by_size': {'small': {}, 'medium': {}, 'large': {}},
            'images_processed': []
        }
        
        # Initialize per-difficulty and per-size stats
        for difficulty in ['Easy', 'Medium', 'Hard']:
            stats['by_difficulty'][difficulty] = {
                'tp': 0, 'fp': 0, 'fn': 0, 'total_gt': 0, 'total_det': 0
            }
        
        for size in ['small', 'medium', 'large']:
            stats['by_size'][size] = {
                'tp': 0, 'fp': 0, 'fn': 0, 'total_gt': 0, 'total_det': 0
            }
        
        # Track one example image per difficulty for saving faces
        example_saved = {'Easy': False, 'Medium': False, 'Hard': False}
        
        # Process each image
        for idx, img_rel_path in enumerate(test_set, 1):
            img_path = os.path.join(self.evaluator.images_dir, img_rel_path)
            
            if not os.path.exists(img_path):
                print(f"Warning: Image not found: {img_path}")
                continue
            
            # Get ground truth
            gt_faces = self.evaluator.ground_truth.get(img_rel_path, [])
            gt_bboxes = [f['bbox'] for f in gt_faces]
            
            # Detect faces
            detections, det_time = detector.detect_faces(img_path)
            
            # Evaluate
            tp, fp, fn, ious, confidences = detector.evaluate_detections(
                detections, gt_bboxes, iou_threshold=0.5
            )
            
            # Get difficulty
            difficulty = difficulty_map.get(img_rel_path, 'Unknown')
            
            # Update statistics
            stats['total_gt_faces'] += len(gt_bboxes)
            stats['total_detections'] += len(detections)
            stats['total_tp'] += tp
            stats['total_fp'] += fp
            stats['total_fn'] += fn
            stats['all_ious'].extend(ious)
            stats['all_confidences'].extend(confidences)
            stats['all_times'].append(det_time)
            
            # Update difficulty stats
            if difficulty in stats['by_difficulty']:
                stats['by_difficulty'][difficulty]['tp'] += tp
                stats['by_difficulty'][difficulty]['fp'] += fp
                stats['by_difficulty'][difficulty]['fn'] += fn
                stats['by_difficulty'][difficulty]['total_gt'] += len(gt_bboxes)
                stats['by_difficulty'][difficulty]['total_det'] += len(detections)
            
            # Update size stats
            for gt_face in gt_faces:
                size_cat = detector.get_face_size_category(gt_face['bbox'])
                if size_cat in stats['by_size']:
                    stats['by_size'][size_cat]['total_gt'] += 1
            
            for det in detections:
                size_cat = detector.get_face_size_category(det[:4])
                if size_cat in stats['by_size']:
                    stats['by_size'][size_cat]['total_det'] += 1
            
            # Track matched faces by size for recall calculation
            gt_matched = [False] * len(gt_bboxes)
            for i, det in enumerate(detections):
                best_iou = 0
                best_gt_idx = -1
                for j, gt_bbox in enumerate(gt_bboxes):
                    if gt_matched[j]:
                        continue
                    iou = detector.calculate_iou(det[:4], gt_bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j
                if best_iou >= 0.5:
                    gt_matched[best_gt_idx] = True
                    size_cat = detector.get_face_size_category(gt_bboxes[best_gt_idx])
                    if size_cat in stats['by_size']:
                        stats['by_size'][size_cat]['tp'] += 1
            
            # Count FN by size
            for j, matched in enumerate(gt_matched):
                if not matched:
                    size_cat = detector.get_face_size_category(gt_bboxes[j])
                    if size_cat in stats['by_size']:
                        stats['by_size'][size_cat]['fn'] += 1
            
            # Count FP by size
            det_matched = [False] * len(detections)
            for i, det in enumerate(detections):
                for j, gt_bbox in enumerate(gt_bboxes):
                    iou = detector.calculate_iou(det[:4], gt_bbox)
                    if iou >= 0.5:
                        det_matched[i] = True
                        break
                if not det_matched[i]:
                    size_cat = detector.get_face_size_category(det[:4])
                    if size_cat in stats['by_size']:
                        stats['by_size'][size_cat]['fp'] += 1
            
            # Print progress
            has_faces = len(detections) > 0
            print(f"Processing Image [{idx}/{len(test_set)}]: {os.path.basename(img_rel_path)}")
            print(f"  Any Faces: {has_faces}")
            print(f"  Total Faces (Ground Truth): {len(gt_bboxes)}")
            print(f"  Detected Faces: {len(detections)}")
            print(f"  TP: {tp}, FP: {fp}, FN: {fn}")
            print(f"  Time: {det_time:.2f}ms")
            
            # Save detected faces for one example per difficulty
            if difficulty in example_saved and not example_saved[difficulty] and len(detections) > 0:
                img_name = os.path.splitext(os.path.basename(img_rel_path))[0]
                detector.save_detected_faces(img_path, detections, model_output_dir, img_name)
                example_saved[difficulty] = True
                print(f"  ✓ Saved {len(detections)} face crops")
            
            print()
        
        return stats
    
    def calculate_metrics(self, stats):
        """Calculate precision, recall, F1-score from stats"""
        tp = stats['total_tp']
        fp = stats['total_fp']
        fn = stats['total_fn']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        avg_iou = np.mean(stats['all_ious']) if stats['all_ious'] else 0
        avg_conf = np.mean(stats['all_confidences']) if stats['all_confidences'] else 0
        avg_time = np.mean(stats['all_times']) if stats['all_times'] else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'avg_iou': avg_iou,
            'avg_confidence': avg_conf,
            'avg_time': avg_time
        }
    
    def print_detailed_results(self, stats, metrics):
        """Print detailed results in the requested format"""
        model_name = stats['model']
        
        print(f"\n{'─'*60}")
        print(f"Model: {model_name}")
        print(f"{'─'*60}")
        print(f"Total Ground Truth Faces: {stats['total_gt_faces']}")
        print(f"Total Detected Faces: {stats['total_detections']}")
        print()
        print(f"True Positives: {stats['total_tp']}")
        print(f"False Positives: {stats['total_fp']}")
        print(f"False Negatives: {stats['total_fn']}")
        print()
        print(f"Precision: {metrics['precision']*100:.1f}%")
        print(f"Recall: {metrics['recall']*100:.1f}%")
        print(f"F1-Score: {metrics['f1_score']*100:.1f}%")
        print()
        print(f"Avg IoU: {metrics['avg_iou']:.2f}")
        print(f"Avg Confidence: {metrics['avg_confidence']:.2f}")
        print(f"Avg Time per Image: {metrics['avg_time']:.0f}ms")
        print()
        
        # By face size
        print("Performance by Face Size:")
        for size in ['small', 'medium', 'large']:
            size_stats = stats['by_size'][size]
            tp = size_stats['tp']
            fn = size_stats['fn']
            total = tp + fn
            recall = (tp / total * 100) if total > 0 else 0
            
            # Label = SIZE_LABELS (consistent with the code: small <40, medium 40-128, large >=128)
            size_label = SIZE_LABELS.get(size, size.capitalize())
            print(f"  {size_label:<24s}: {recall:.1f}%")
        print()
        
        # By difficulty
        print("Performance by Difficulty:")
        for difficulty in ['Easy', 'Medium', 'Hard']:
            diff_stats = stats['by_difficulty'][difficulty]
            tp = diff_stats['tp']
            fn = diff_stats['fn']
            total = tp + fn
            recall = (tp / total * 100) if total > 0 else 0
            print(f"  {difficulty:6s}: Recall {recall:.1f}%")
        print()
    
    def save_results_json(self, all_results, output_file):
        """Save all results to JSON"""
        
        # Convert NumPy types to Python native types for JSON serialization
        def convert_to_native(obj):
            if isinstance(obj, dict):
                return {key: convert_to_native(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return convert_to_native(obj.tolist())
            else:
                return obj
        
        # Convert all results
        serializable_results = convert_to_native(all_results)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        print(f"Results saved to: {output_file}")
    
    def create_comparison_charts(self, all_results, output_dir):
        """Create comparison charts for all models"""
        models = list(all_results.keys())
        
        # Extract metrics
        precisions = [all_results[m]['metrics']['precision'] * 100 for m in models]
        recalls = [all_results[m]['metrics']['recall'] * 100 for m in models]
        f1_scores = [all_results[m]['metrics']['f1_score'] * 100 for m in models]
        avg_times = [all_results[m]['metrics']['avg_time'] for m in models]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Face Detection Model Comparison', fontsize=16, fontweight='bold')
        
        # 1. Precision, Recall, F1-Score comparison
        ax1 = axes[0, 0]
        x = np.arange(len(models))
        width = 0.25
        ax1.bar(x - width, precisions, width, label='Precision', color='#2E86AB')
        ax1.bar(x, recalls, width, label='Recall', color='#A23B72')
        ax1.bar(x + width, f1_scores, width, label='F1-Score', color='#F18F01')
        ax1.set_xlabel('Models', fontweight='bold')
        ax1.set_ylabel('Score (%)', fontweight='bold')
        ax1.set_title('Precision, Recall, F1-Score', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(models)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 105])
        
        # 2. Average processing time
        ax2 = axes[0, 1]
        colors = ['#2E86AB', '#A23B72', '#F18F01']
        bars = ax2.bar(models, avg_times, color=colors[:len(models)])
        ax2.set_xlabel('Models', fontweight='bold')
        ax2.set_ylabel('Time (ms)', fontweight='bold')
        ax2.set_title('Average Processing Time per Image', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        for bar, time in zip(bars, avg_times):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{time:.0f}ms', ha='center', va='bottom', fontweight='bold')
        
        # 3. Performance by difficulty
        ax3 = axes[1, 0]
        difficulties = ['Easy', 'Medium', 'Hard']
        x = np.arange(len(difficulties))
        width = 0.25
        
        for i, model in enumerate(models):
            recalls_by_diff = []
            for diff in difficulties:
                diff_stats = all_results[model]['stats']['by_difficulty'][diff]
                tp = diff_stats['tp']
                fn = diff_stats['fn']
                total = tp + fn
                recall = (tp / total * 100) if total > 0 else 0
                recalls_by_diff.append(recall)
            
            offset = (i - len(models)/2 + 0.5) * width
            ax3.bar(x + offset, recalls_by_diff, width, label=model, 
                   color=colors[i % len(colors)])
        
        ax3.set_xlabel('Difficulty', fontweight='bold')
        ax3.set_ylabel('Recall (%)', fontweight='bold')
        ax3.set_title('Recall by Difficulty Level', fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(difficulties)
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        ax3.set_ylim([0, 105])
        
        # 4. Performance by face size
        ax4 = axes[1, 1]
        sizes = ['small', 'medium', 'large']
        size_labels = [
            f"Small\n(<{SIZE_THRESHOLDS['small_max_excl']}px)",
            f"Medium\n({SIZE_THRESHOLDS['small_max_excl']}-"
            f"{SIZE_THRESHOLDS['medium_max_excl']}px)",
            f"Large\n(>={SIZE_THRESHOLDS['medium_max_excl']}px)",
        ]
        x = np.arange(len(sizes))
        width = 0.25
        
        for i, model in enumerate(models):
            recalls_by_size = []
            for size in sizes:
                size_stats = all_results[model]['stats']['by_size'][size]
                tp = size_stats['tp']
                fn = size_stats['fn']
                total = tp + fn
                recall = (tp / total * 100) if total > 0 else 0
                recalls_by_size.append(recall)
            
            offset = (i - len(models)/2 + 0.5) * width
            ax4.bar(x + offset, recalls_by_size, width, label=model,
                   color=colors[i % len(colors)])
        
        ax4.set_xlabel('Face Size', fontweight='bold')
        ax4.set_ylabel('Recall (%)', fontweight='bold')
        ax4.set_title('Recall by Face Size', fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(size_labels)
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        ax4.set_ylim([0, 105])
        
        plt.tight_layout()
        
        # Save figure
        chart_path = os.path.join(output_dir, 'comparison_chart.png')
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        print(f"Comparison chart saved to: {chart_path}")
        plt.close()
    
    def create_analysis_report(self, all_results, output_file):
        """Create detailed analysis report with best model recommendation"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("FACE DETECTION MODEL COMPARISON REPORT\n")
            f.write("="*70 + "\n\n")
            f.write(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Number of Models Tested: {len(all_results)}\n\n")
            
            # Summary table
            f.write("SUMMARY PERFORMANCE TABLE\n")
            f.write("-"*70 + "\n")
            f.write(f"{'Model':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Time (ms)':<10}\n")
            f.write("-"*70 + "\n")
            
            for model in all_results:
                metrics = all_results[model]['metrics']
                f.write(f"{model:<15} "
                       f"{metrics['precision']*100:>10.1f}%  "
                       f"{metrics['recall']*100:>10.1f}%  "
                       f"{metrics['f1_score']*100:>10.1f}%  "
                       f"{metrics['avg_time']:>8.0f}\n")
            
            f.write("\n\n")
            
            # Detailed analysis
            f.write("DETAILED ANALYSIS\n")
            f.write("="*70 + "\n\n")
            
            for model in all_results:
                metrics = all_results[model]['metrics']
                stats = all_results[model]['stats']
                
                f.write(f"Model: {model}\n")
                f.write("-"*70 + "\n")
                f.write(f"  Overall Performance:\n")
                f.write(f"    • Precision: {metrics['precision']*100:.1f}%\n")
                f.write(f"    • Recall: {metrics['recall']*100:.1f}%\n")
                f.write(f"    • F1-Score: {metrics['f1_score']*100:.1f}%\n")
                f.write(f"    • Average IoU: {metrics['avg_iou']:.2f}\n")
                f.write(f"    • Average Processing Time: {metrics['avg_time']:.0f}ms\n\n")
                
                f.write(f"  By Difficulty Level:\n")
                for diff in ['Easy', 'Medium', 'Hard']:
                    diff_stats = stats['by_difficulty'][diff]
                    tp = diff_stats['tp']
                    fn = diff_stats['fn']
                    total = tp + fn
                    recall = (tp / total * 100) if total > 0 else 0
                    f.write(f"    • {diff}: {recall:.1f}% recall\n")
                
                f.write(f"\n  By Face Size:\n")
                for size in ['small', 'medium', 'large']:
                    size_stats = stats['by_size'][size]
                    tp = size_stats['tp']
                    fn = size_stats['fn']
                    total = tp + fn
                    recall = (tp / total * 100) if total > 0 else 0
                    f.write(f"    • {size.capitalize()}: {recall:.1f}% recall\n")
                
                f.write("\n\n")
            
            # Best model recommendation
            f.write("="*70 + "\n")
            f.write("BEST MODEL RECOMMENDATION\n")
            f.write("="*70 + "\n\n")
            
            # Find best model based on F1-score
            best_f1_model = max(all_results.keys(), 
                               key=lambda m: all_results[m]['metrics']['f1_score'])
            best_f1_score = all_results[best_f1_model]['metrics']['f1_score']
            
            # Find fastest model
            fastest_model = min(all_results.keys(),
                               key=lambda m: all_results[m]['metrics']['avg_time'])
            fastest_time = all_results[fastest_model]['metrics']['avg_time']
            
            # Find best recall model
            best_recall_model = max(all_results.keys(),
                                   key=lambda m: all_results[m]['metrics']['recall'])
            best_recall = all_results[best_recall_model]['metrics']['recall']
            
            f.write(f"1. HIGHEST OVERALL PERFORMANCE (F1-Score): {best_f1_model}\n")
            f.write(f"   F1-Score: {best_f1_score*100:.1f}%\n")
            f.write(f"   Precision: {all_results[best_f1_model]['metrics']['precision']*100:.1f}%\n")
            f.write(f"   Recall: {all_results[best_f1_model]['metrics']['recall']*100:.1f}%\n\n")
            
            f.write(f"2. FASTEST MODEL: {fastest_model}\n")
            f.write(f"   Average Time: {fastest_time:.0f}ms\n")
            f.write(f"   F1-Score: {all_results[fastest_model]['metrics']['f1_score']*100:.1f}%\n\n")
            
            f.write(f"3. HIGHEST RECALL: {best_recall_model}\n")
            f.write(f"   Recall: {best_recall*100:.1f}%\n")
            f.write(f"   F1-Score: {all_results[best_recall_model]['metrics']['f1_score']*100:.1f}%\n\n")
            
            # Overall recommendation
            f.write("-"*70 + "\n")
            f.write("OVERALL RECOMMENDATION:\n\n")
            
            # Calculate overall best considering both accuracy and speed
            scores = {}
            for model in all_results:
                # Normalize F1-score and time (inverse)
                f1_norm = all_results[model]['metrics']['f1_score']
                time_norm = 1 / (all_results[model]['metrics']['avg_time'] + 1)
                
                # Weighted score: 70% accuracy, 30% speed
                scores[model] = 0.7 * f1_norm + 0.3 * time_norm
            
            overall_best = max(scores.keys(), key=lambda m: scores[m])
            
            f.write(f"BEST MODEL in the overall evaluation: {overall_best}\n\n")
            f.write("This model shows the best performance in the balance of accuracy and speed.\n\n")
            
            # Use case recommendations
            f.write("RECOMMENDATIONS BY USE CASE:\n\n")
            f.write(f"• If high accuracy is required: {best_f1_model}\n")
            f.write(f"• If real-time processing is required: {fastest_model}\n")
            f.write(f"• If maximum face detection is required: {best_recall_model}\n")
            f.write(f"• For general-purpose use: {overall_best}\n\n")
            
            f.write("="*70 + "\n")
        
        print(f"Analysis report saved to: {output_file}")


def main():
    # Configuration (portable; machine-independent)
    BASE_DIR = str(PROJECT_ROOT)
    IMAGES_DIR = os.path.join(BASE_DIR, "WIDER_val", "images")
    GT_FILE = os.path.join(BASE_DIR, "wider_face_split", "wider_face_val_bbx_gt.txt")
    OUTPUT_DIR = os.path.join(BASE_DIR, "benchmark_results")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*60)
    print("FACE DETECTION MODEL COMPARISON BENCHMARK")
    print("="*60)
    print()
    
    # Load and prepare dataset
    print("Loading WIDER Face dataset...")
    evaluator = WIDERFaceEvaluator(IMAGES_DIR, GT_FILE)
    test_set, difficulty_map = evaluator.select_test_set(n_per_category=50)  # 30 -> 50
    print(f"Selected {len(test_set)} test images")
    print(f"  Easy: {sum(1 for d in difficulty_map.values() if d == 'Easy')}")
    print(f"  Medium: {sum(1 for d in difficulty_map.values() if d == 'Medium')}")
    print(f"  Hard: {sum(1 for d in difficulty_map.values() if d == 'Hard')}")
    print()
    
    # Initialize models
    # NOTE: On some keras 3 versions, initializing MTCNN after a RetinaFace-based
    # model can cause a state conflict; RetinaFace FIRST.
    # Running the three detectors one-by-one in subprocesses (as in eval_pr.py)
    # is a safer academic protocol.
    print("Initializing models...")
    detectors = [
        RetinaFaceDetector(),
        MTCNNDetector(),
        YOLOv8FaceDetector()
    ]
    print(f"Loaded {len(detectors)} models")
    print()
    
    # Run benchmark
    runner = BenchmarkRunner(evaluator)
    all_results = {}
    
    for detector in detectors:
        try:
            stats = runner.run_model_evaluation(
                detector, test_set, difficulty_map, OUTPUT_DIR
            )
            metrics = runner.calculate_metrics(stats)
            runner.print_detailed_results(stats, metrics)
            
            all_results[detector.model_name] = {
                'stats': stats,
                'metrics': metrics
            }
        except Exception as e:
            print(f"Error evaluating {detector.model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not all_results:
        print("No models were successfully evaluated!")
        return
    
    # Save results
    print("\n" + "="*60)
    print("Saving results...")
    print("="*60 + "\n")
    
    json_file = os.path.join(OUTPUT_DIR, "results.json")
    runner.save_results_json(all_results, json_file)
    
    # Create comparison charts
    runner.create_comparison_charts(all_results, OUTPUT_DIR)
    
    # Create analysis report
    analysis_file = os.path.join(OUTPUT_DIR, "analiz.txt")
    runner.create_analysis_report(all_results, analysis_file)
    
    print("\n" + "="*60)
    print("BENCHMARK COMPLETE!")
    print("="*60)
    print(f"\nResults: {OUTPUT_DIR}")
    print(f"  • JSON: {json_file}")
    print(f"  • Chart: {os.path.join(OUTPUT_DIR, 'comparison_chart.png')}")
    print(f"  • Analysis: {analysis_file}")
    print(f"  • Face outputs: {OUTPUT_DIR}/*_cikti/")
    print()


if __name__ == "__main__":
    main()

