"""
Metrics calculation for NER evaluation
"""
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
from collections import Counter


def flatten_predictions(y_true, y_pred):
    """
    Flatten nested lists of labels
    """
    true_labels = []
    pred_labels = []

    for true_sent, pred_sent in zip(y_true, y_pred):
        true_labels.extend(true_sent)
        pred_labels.extend(pred_sent)

    return true_labels, pred_labels


def calculate_metrics(y_true, y_pred):
    """
    Calculate comprehensive metrics
    Returns dictionary with accuracy, precision, recall, f1
    """
    true_labels, pred_labels = flatten_predictions(y_true, y_pred)

    # Calculate metrics
    accuracy = accuracy_score(true_labels, pred_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels, average='weighted', zero_division=0
    )

    metrics = {
        'accuracy': round(accuracy, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4)
    }

    return metrics


def get_entity_metrics(y_true, y_pred):
    """
    Get per-entity type metrics
    Returns dictionary with metrics for each entity type
    """
    true_labels, pred_labels = flatten_predictions(y_true, y_pred)

    # Get unique entity types (excluding 'O')
    entity_types = set([label.split('-')[1] for label in true_labels if label != 'O'])

    entity_metrics = {}

    for entity_type in entity_types:
        # Convert to binary classification for this entity
        true_binary = [1 if entity_type in label else 0 for label in true_labels]
        pred_binary = [1 if entity_type in label else 0 for label in pred_labels]

        precision, recall, f1, _ = precision_recall_fscore_support(
            true_binary, pred_binary, average='binary', zero_division=0
        )

        entity_metrics[entity_type] = {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4)
        }

    return entity_metrics


def get_classification_report(y_true, y_pred):
    """
    Get detailed classification report
    """
    true_labels, pred_labels = flatten_predictions(y_true, y_pred)
    return classification_report(true_labels, pred_labels, zero_division=0)


def count_entities(tags):
    """
    Count entities by type from tags
    Returns Counter object
    """
    entity_counts = Counter()

    for tag in tags:
        if tag.startswith('B-'):
            entity_type = tag[2:]
            entity_counts[entity_type] += 1

    return entity_counts


def get_entity_distribution(y_true):
    """
    Get distribution of entities in dataset
    """
    true_labels, _ = flatten_predictions(y_true, y_true)
    return count_entities(true_labels)


def format_metrics_display(metrics):
    """
    Format metrics for display
    """
    display = f"""
    ╔══════════════════════════════════╗
    ║     MODEL PERFORMANCE METRICS    ║
    ╠══════════════════════════════════╣
    ║  Accuracy:  {metrics['accuracy'] * 100:6.2f}%            ║
    ║  Precision: {metrics['precision']:6.4f}              ║
    ║  Recall:    {metrics['recall']:6.4f}              ║
    ║  F1-Score:  {metrics['f1']:6.4f}              ║
    ╚══════════════════════════════════╝
    """
    return display


def format_entity_metrics_display(entity_metrics):
    """
    Format entity-wise metrics for display
    """
    display = "\n    Per-Entity Metrics:\n"
    display += "    " + "=" * 50 + "\n"
    display += f"    {'Entity':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}\n"
    display += "    " + "-" * 50 + "\n"

    for entity, metrics in sorted(entity_metrics.items()):
        display += f"    {entity:<12} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} {metrics['f1']:<12.4f}\n"

    display += "    " + "=" * 50 + "\n"

    return display