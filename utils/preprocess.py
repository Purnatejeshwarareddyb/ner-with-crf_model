"""
Data preprocessing utilities for Legal NER
"""


def load_data(file_path):
    """
    Load IOB formatted data from file
    Returns list of sentences, where each sentence is list of (word, tag) tuples
    """
    sentences = []
    sentence = []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()

                if line == '':
                    if sentence:
                        sentences.append(sentence)
                        sentence = []
                else:
                    parts = line.split()
                    if len(parts) >= 2:
                        word = parts[0]
                        tag = parts[1]
                        sentence.append((word, tag))

            # Add last sentence if exists
            if sentence:
                sentences.append(sentence)

    except FileNotFoundError:
        print(f"Error: File {file_path} not found!")
        return []

    return sentences


def extract_features(sentence, index):
    """
    Extract features for a word at given index in sentence
    Returns dictionary of features
    """
    word = sentence[index][0]

    features = {
        'bias': 1.0,
        'word.lower()': word.lower(),
        'word[-3:]': word[-3:],
        'word[-2:]': word[-2:],
        'word[:3]': word[:3],
        'word[:2]': word[:2],
        'word.isupper()': word.isupper(),
        'word.istitle()': word.istitle(),
        'word.isdigit()': word.isdigit(),
        'word.isalpha()': word.isalpha(),
        'word.length': len(word),
    }

    # Previous word features
    if index > 0:
        prev_word = sentence[index - 1][0]
        features.update({
            '-1:word.lower()': prev_word.lower(),
            '-1:word.istitle()': prev_word.istitle(),
            '-1:word.isupper()': prev_word.isupper(),
        })
    else:
        features['BOS'] = True  # Beginning of sentence

    # Next word features
    if index < len(sentence) - 1:
        next_word = sentence[index + 1][0]
        features.update({
            '+1:word.lower()': next_word.lower(),
            '+1:word.istitle()': next_word.istitle(),
            '+1:word.isupper()': next_word.isupper(),
        })
    else:
        features['EOS'] = True  # End of sentence

    return features


def sentence_to_features(sentence):
    """Convert sentence to feature list"""
    return [extract_features(sentence, i) for i in range(len(sentence))]


def sentence_to_labels(sentence):
    """Extract labels from sentence"""
    return [tag for word, tag in sentence]


def sentence_to_tokens(sentence):
    """Extract tokens from sentence"""
    return [word for word, tag in sentence]


def prepare_data(sentences):
    """
    Prepare features and labels from sentences
    Returns (X, y) where X is features and y is labels
    """
    X = [sentence_to_features(s) for s in sentences]
    y = [sentence_to_labels(s) for s in sentences]
    return X, y


def extract_entities(tokens, tags):
    """
    Extract entities from tokens and tags
    Returns list of (entity_text, entity_type, start_idx, end_idx)
    """
    entities = []
    current_entity = []
    current_type = None
    start_idx = 0

    for idx, (token, tag) in enumerate(zip(tokens, tags)):
        if tag.startswith('B-'):
            # Save previous entity if exists
            if current_entity:
                entity_text = ' '.join(current_entity)
                entities.append((entity_text, current_type, start_idx, idx - 1))

            # Start new entity
            current_entity = [token]
            current_type = tag[2:]
            start_idx = idx

        elif tag.startswith('I-') and current_entity:
            # Continue current entity
            current_entity.append(token)

        else:  # O tag or mismatch
            # Save previous entity if exists
            if current_entity:
                entity_text = ' '.join(current_entity)
                entities.append((entity_text, current_type, start_idx, idx - 1))
                current_entity = []
                current_type = None

    # Save last entity if exists
    if current_entity:
        entity_text = ' '.join(current_entity)
        entities.append((entity_text, current_type, start_idx, len(tokens) - 1))

    return entities


def text_to_sentence(text):
    """
    Convert plain text to sentence format for prediction
    Simple tokenization by splitting on spaces
    """
    words = text.split()
    return [(word, 'O') for word in words]