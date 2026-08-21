"""
NEXUS Tiny AI Automation Brain - Phase B: Feature Analysis
============================================================

Quantitative verification of audit conclusions about feature leakage.
Creates detailed feature/action overlap report and measures accuracy of simple threshold rules.
"""

import random
import math
from pathlib import Path
from collections import defaultdict

# Import the V0.2 implementation
exec(Path("tiny_automation_brain_v02.py").read_text(encoding="utf-8"))


def compute_feature_statistics(samples_by_action):
    """
    Compute detailed statistics for each feature for each action.
    
    Returns: dict[action][feature] = {min, max, mean, std, count}
    """
    feature_names = [
        "page_loaded",
        "element_visible",
        "text_similarity",
        "aria_similarity",
        "element_count",
        "page_changed",
        "stale_error",
        "not_clickable"
    ]
    
    stats = {}
    
    for action in ACTIONS:
        stats[action] = {}
        samples = samples_by_action[action]
        
        for feature_idx, feature_name in enumerate(feature_names):
            values = [sample[feature_name] for sample in samples]
            
            # Compute statistics
            min_val = min(values)
            max_val = max(values)
            mean_val = sum(values) / len(values)
            
            # Standard deviation
            variance = sum((v - mean_val) ** 2 for v in values) / len(values)
            std_val = math.sqrt(variance)
            
            stats[action][feature_name] = {
                "min": min_val,
                "max": max_val,
                "mean": mean_val,
                "std": std_val,
                "count": len(values)
            }
    
    return stats


def compute_overlap_statistics(stats):
    """
    Compute overlap between feature ranges for different actions.
    
    For each pair of actions, compute the overlap ratio for each feature.
    """
    feature_names = [
        "page_loaded",
        "element_visible",
        "text_similarity",
        "aria_similarity",
        "element_count",
        "page_changed",
        "stale_error",
        "not_clickable"
    ]
    
    overlap_report = []
    
    for feature_name in feature_names:
        for action1 in ACTIONS:
            for action2 in ACTIONS:
                if action1 >= action2:
                    continue
                
                range1 = (stats[action1][feature_name]["min"], stats[action1][feature_name]["max"])
                range2 = (stats[action2][feature_name]["min"], stats[action2][feature_name]["max"])
                
                # Calculate overlap
                overlap_start = max(range1[0], range2[0])
                overlap_end = min(range1[1], range2[1])
                overlap = max(0.0, overlap_end - overlap_start)
                
                # Calculate range widths
                range1_width = range1[1] - range1[0]
                range2_width = range2[1] - range2[0]
                avg_width = (range1_width + range2_width) / 2 if (range1_width + range2_width) > 0 else 1.0
                
                # Overlap ratio
                overlap_ratio = overlap / avg_width if avg_width > 0 else 0.0
                
                # Classification by overlap severity
                if overlap_ratio < 0.1:
                    severity = "CRITICAL"
                elif overlap_ratio < 0.3:
                    severity = "HIGH"
                elif overlap_ratio < 0.5:
                    severity = "MEDIUM"
                else:
                    severity = "LOW"
                
                overlap_report.append({
                    "feature": feature_name,
                    "action1": action1,
                    "action2": action2,
                    "range1": range1,
                    "range2": range2,
                    "overlap": overlap,
                    "overlap_ratio": overlap_ratio,
                    "severity": severity
                })
    
    return overlap_report


def test_simple_threshold_rules(samples_by_action):
    """
    Test how well simple threshold rules can classify actions.
    
    This quantifies how much of the 100% accuracy came from feature leakage.
    """
    feature_names = [
        "page_loaded",
        "element_visible",
        "text_similarity",
        "aria_similarity",
        "element_count",
        "page_changed",
        "stale_error",
        "not_clickable"
    ]
    
    # Generate test set
    test_samples = []
    for action in ACTIONS:
        for sample in samples_by_action[action][:200]:  # 200 samples per action
            test_samples.append((sample, action))
    
    random.shuffle(test_samples)
    
    # Test single-feature threshold rules
    print("\n" + "=" * 80)
    print("SINGLE-FEATURE THRESHOLD RULE ACCURACY")
    print("=" * 80)
    print("\nTesting rules like: if feature > threshold: predict specific action\n")
    
    single_feature_results = []
    
    for feature_name in feature_names:
        for target_action in ACTIONS:
            # Find optimal threshold for this feature-action pair
            best_threshold = None
            best_accuracy = 0.0
            
            # Try different thresholds
            thresholds = [i / 100.0 for i in range(0, 101)]
            
            for threshold in thresholds:
                correct = 0
                total = 0
                
                for sample, true_action in test_samples:
                    feature_value = sample[feature_name]
                    
                    # Rule: if feature > threshold, predict target_action
                    if feature_value > threshold:
                        predicted = target_action
                    else:
                        # For negative cases, predict the most common other action
                        # Simplified: just count as wrong for this analysis
                        predicted = None
                    
                    if predicted == target_action:
                        if true_action == target_action:
                            correct += 1
                        total += 1
                    elif feature_value <= threshold:
                        # Negative case - not predicting target_action
                        if true_action != target_action:
                            correct += 1
                        total += 1
                
                if total > 0:
                    accuracy = correct / total
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_threshold = threshold
            
            if best_accuracy > 0:
                single_feature_results.append({
                    "feature": feature_name,
                    "action": target_action,
                    "threshold": best_threshold,
                    "accuracy": best_accuracy
                })
    
    # Sort by accuracy
    single_feature_results.sort(key=lambda x: x["accuracy"], reverse=True)
    
    # Print top 20 single-feature rules
    print("Top 20 Single-Feature Rules:")
    print("-" * 80)
    for i, result in enumerate(single_feature_results[:20]):
        print(f"{i+1:2d}. if {result['feature']:<15} > {result['threshold']:.2f}: predict {result['action']:<18} Accuracy: {result['accuracy']:.4f}")
    
    # Test multi-feature rules (simple combinations)
    print("\n" + "=" * 80)
    print("MULTI-FEATURE THRESHOLD RULE ACCURACY")
    print("=" * 80)
    print("\nTesting rules like: if feature1 > t1 AND feature2 > t2: predict action\n")
    
    multi_feature_results = []
    
    # Test pairs of features
    for i, feature1_name in enumerate(feature_names):
        for j, feature2_name in enumerate(feature_names):
            if j <= i:
                continue
            
            for target_action in ACTIONS:
                best_thresholds = None
                best_accuracy = 0.0
                
                # Try threshold combinations (coarse grid)
                thresholds = [i / 20.0 for i in range(0, 21)]  # 0.0, 0.05, ..., 1.0
                
                for t1 in thresholds:
                    for t2 in thresholds:
                        correct = 0
                        total = 0
                        
                        for sample, true_action in test_samples:
                            f1_val = sample[feature1_name]
                            f2_val = sample[feature2_name]
                            
                            # Rule: if both features above thresholds, predict target_action
                            if f1_val > t1 and f2_val > t2:
                                predicted = target_action
                            else:
                                predicted = None
                            
                            if predicted == target_action:
                                if true_action == target_action:
                                    correct += 1
                                total += 1
                            elif not (f1_val > t1 and f2_val > t2):
                                if true_action != target_action:
                                    correct += 1
                                total += 1
                        
                        if total > 0:
                            accuracy = correct / total
                            if accuracy > best_accuracy:
                                best_accuracy = accuracy
                                best_thresholds = (t1, t2)
                
                if best_accuracy > 0:
                    multi_feature_results.append({
                        "features": (feature1_name, feature2_name),
                        "action": target_action,
                        "thresholds": best_thresholds,
                        "accuracy": best_accuracy
                    })
    
    # Sort by accuracy
    multi_feature_results.sort(key=lambda x: x["accuracy"], reverse=True)
    
    # Print top 10 multi-feature rules
    print("Top 10 Multi-Feature Rules:")
    print("-" * 80)
    for i, result in enumerate(multi_feature_results[:10]):
        f1, f2 = result["features"]
        t1, t2 = result["thresholds"]
        print(f"{i+1:2d}. if {f1:<15} >= {t1:.2f} AND {f2:<15} >= {t2:.2f}: predict {result['action']:<18} Accuracy: {result['accuracy']:.4f}")
    
    return single_feature_results, multi_feature_results


def generate_feature_overlap_report(stats, overlap_report):
    """
    Generate a comprehensive feature overlap report.
    """
    print("\n" + "=" * 80)
    print("COMPREHENSIVE FEATURE STATISTICS REPORT")
    print("=" * 80)
    
    feature_names = [
        "page_loaded",
        "element_visible",
        "text_similarity",
        "aria_similarity",
        "element_count",
        "page_changed",
        "stale_error",
        "not_clickable"
    ]
    
    # Print statistics for each feature-action pair
    for feature_name in feature_names:
        print(f"\n{feature_name.upper()}:")
        print("-" * 80)
        
        for action in ACTIONS:
            s = stats[action][feature_name]
            print(f"  {action:<20} Min: {s['min']:.3f}  Max: {s['max']:.3f}  Mean: {s['mean']:.3f}  Std: {s['std']:.3f}")
    
    # Print overlap summary
    print("\n" + "=" * 80)
    print("FEATURE OVERLAP ANALYSIS")
    print("=" * 80)
    
    # Count overlaps by severity
    severity_counts = defaultdict(int)
    critical_overlaps = []
    
    for overlap in overlap_report:
        severity_counts[overlap["severity"]] += 1
        if overlap["severity"] == "CRITICAL":
            critical_overlaps.append(overlap)
    
    print(f"\nOverlap Severity Distribution:")
    print(f"  CRITICAL (overlap < 0.1): {severity_counts['CRITICAL']}")
    print(f"  HIGH (overlap < 0.3): {severity_counts['HIGH']}")
    print(f"  MEDIUM (overlap < 0.5): {severity_counts['MEDIUM']}")
    print(f"  LOW (overlap >= 0.5): {severity_counts['LOW']}")
    
    # Print critical overlaps
    print(f"\nCRITICAL FEATURE LEAKAGE (overlap < 0.1):")
    print("-" * 80)
    
    for overlap in critical_overlaps:
        print(f"Feature: {overlap['feature']}")
        print(f"  {overlap['action1']:<20} [{overlap['range1'][0]:.3f}, {overlap['range1'][1]:.3f}]")
        print(f"  {overlap['action2']:<20} [{overlap['range2'][0]:.3f}, {overlap['range2'][1]:.3f}]")
        print(f"  Overlap ratio: {overlap['overlap_ratio']:.4f}")
        print()


def main():
    """Run Phase B analysis."""
    
    print("=" * 80)
    print("PHASE B: QUANTITATIVE FEATURE ANALYSIS")
    print("=" * 80)
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Collect samples
    env = AutomationEnvironment()
    samples_by_action = {action: [] for action in ACTIONS}
    
    print("\nCollecting 10,000 samples...")
    for _ in range(10000):
        scenario = env.create_scenario()
        action = scenario["correct_action"]
        samples_by_action[action].append(scenario)
    
    # Compute statistics
    print("Computing feature statistics...")
    stats = compute_feature_statistics(samples_by_action)
    
    # Compute overlap
    print("Computing overlap statistics...")
    overlap_report = compute_overlap_statistics(stats)
    
    # Generate report
    generate_feature_overlap_report(stats, overlap_report)
    
    # Test threshold rules
    print("\nTesting simple threshold rules...")
    single_results, multi_results = test_simple_threshold_rules(samples_by_action)
    
    # Summary
    print("\n" + "=" * 80)
    print("PHASE B SUMMARY")
    print("=" * 80)
    
    best_single = single_results[0] if single_results else None
    best_multi = multi_results[0] if multi_results else None
    
    print(f"\nBest single-feature rule accuracy: {best_single['accuracy']:.4f}")
    print(f"  Rule: if {best_single['feature']} > {best_single['threshold']:.2f}: predict {best_single['action']}")
    
    print(f"\nBest multi-feature rule accuracy: {best_multi['accuracy']:.4f}")
    f1, f2 = best_multi['features']
    t1, t2 = best_multi['thresholds']
    print(f"  Rule: if {f1} >= {t1:.2f} AND {f2} >= {t2:.2f}: predict {best_multi['action']}")
    
    print("\nCONCLUSION:")
    if best_single['accuracy'] > 0.95:
        print("  CRITICAL: Single-feature rules achieve near-perfect accuracy.")
        print("  This confirms severe feature leakage in the dataset.")
    elif best_single['accuracy'] > 0.80:
        print("  HIGH: Single-feature rules achieve very high accuracy.")
        print("  This indicates significant feature leakage.")
    else:
        print("  MODERATE: Single-feature rules have limited accuracy.")
        print("  Feature leakage is present but not extreme.")


if __name__ == "__main__":
    main()
