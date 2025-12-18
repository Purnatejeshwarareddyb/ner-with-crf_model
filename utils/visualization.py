"""
Visualization utilities for GUI
"""
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
from collections import Counter

# Color scheme for entities
ENTITY_COLORS = {
    'LAW': '#3498db',  # Blue
    'PERSON': '#2ecc71',  # Green
    'ORG': '#f39c12',  # Orange
    'DATE': '#e74c3c',  # Red
    'CASE': '#9b59b6',  # Purple
}


def get_entity_color(entity_type):
    """Get color for entity type"""
    return ENTITY_COLORS.get(entity_type, '#95a5a6')  # Gray for unknown


def create_entity_chart(entities, figure, title="Entity Distribution"):
    """
    Create bar chart showing entity distribution
    entities: list of (text, type, start, end) tuples
    figure: matplotlib figure to draw on
    """
    # Count entities by type
    entity_counts = Counter([entity[1] for entity in entities])

    # Clear previous plot
    figure.clear()
    ax = figure.add_subplot(111)

    if not entity_counts:
        ax.text(0.5, 0.5, 'No entities detected',
                ha='center', va='center', fontsize=12)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        return

    # Sort by count
    sorted_entities = sorted(entity_counts.items(), key=lambda x: x[1], reverse=True)
    types = [item[0] for item in sorted_entities]
    counts = [item[1] for item in sorted_entities]
    colors = [get_entity_color(t) for t in types]

    # Create bar chart
    bars = ax.bar(types, counts, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # Add count labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold', fontsize=10)

    ax.set_xlabel('Entity Type', fontsize=11, fontweight='bold')
    ax.set_ylabel('Count', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # Style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()


def annotate_text_with_entities(text, entities):
    """
    Create annotated text with entity markers
    Returns formatted string with entity annotations
    """
    if not entities:
        return text

    # Sort entities by start position
    sorted_entities = sorted(entities, key=lambda x: x[2])

    words = text.split()
    annotated_words = []

    for i, word in enumerate(words):
        # Check if this word is part of any entity
        word_entity = None
        for entity_text, entity_type, start, end in sorted_entities:
            if start <= i <= end:
                word_entity = entity_type
                break

        if word_entity:
            annotated_words.append(f"[{word_entity}: {word}]")
        else:
            annotated_words.append(word)

    return ' '.join(annotated_words)


def format_entities_table(entities):
    """
    Format entities as a table string
    """
    if not entities:
        return "No entities found."

    header = f"{'Entity Text':<30} {'Type':<12} {'Position':<15}\n"
    header += "=" * 60 + "\n"

    rows = ""
    for entity_text, entity_type, start, end in entities:
        position = f"{start}-{end}"
        rows += f"{entity_text:<30} {entity_type:<12} {position:<15}\n"

    return header + rows


def get_color_tag_config():
    """
    Get tkinter text tag configuration for entity colors
    Returns dict mapping entity types to color configs
    """
    config = {}
    for entity_type, color in ENTITY_COLORS.items():
        config[entity_type] = {
            'background': color,
            'foreground': 'white',
            'font': ('Arial', 10, 'bold')
        }
    return config


def highlight_entities_in_text_widget(text_widget, text, entities):
    """
    Highlight entities in a tkinter Text widget with colors
    """
    # Clear existing tags
    for tag in text_widget.tag_names():
        text_widget.tag_remove(tag, '1.0', 'end')

    if not entities:
        return

    words = text.split()

    # Configure tags for each entity type
    tag_config = get_color_tag_config()
    for entity_type, config in tag_config.items():
        text_widget.tag_configure(entity_type, **config)

    # Highlight entities
    for entity_text, entity_type, start_idx, end_idx in entities:
        # Calculate character positions
        char_start = len(' '.join(words[:start_idx]))
        if start_idx > 0:
            char_start += 1  # Add space before

        char_end = char_start + len(' '.join(words[start_idx:end_idx + 1]))

        # Apply tag
        text_widget.tag_add(
            entity_type,
            f"1.0+{char_start}c",
            f"1.0+{char_end}c"
        )