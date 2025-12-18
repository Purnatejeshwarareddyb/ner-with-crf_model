"""
CRF Model for Legal Named Entity Recognition
"""
import sklearn_crfsuite
from sklearn_crfsuite import metrics
import pickle
import os


class LegalNERCRF:
    """
    Conditional Random Field model for Legal NER
    """

    def __init__(self):
        """Initialize CRF model with optimal parameters"""
        self.model = sklearn_crfsuite.CRF(
            algorithm='lbfgs',
            c1=0.1,  # L1 regularization coefficient
            c2=0.1,  # L2 regularization coefficient
            max_iterations=100,
            all_possible_transitions=True,
            verbose=False
        )
        self.is_trained = False

    def train(self, X_train, y_train):
        """
        Train the CRF model
        X_train: list of sentences (each sentence is list of feature dicts)
        y_train: list of label sequences
        """
        print("Training CRF model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print("✓ Training completed successfully!")

    def predict(self, X):
        """
        Predict labels for input features
        X: list of sentences (each sentence is list of feature dicts)
        Returns: list of label sequences
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")

        return self.model.predict(X)

    def predict_single(self, X_sentence):
        """
        Predict labels for a single sentence
        X_sentence: list of feature dicts for one sentence
        Returns: list of labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")

        return self.model.predict_single(X_sentence)

    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test data
        Returns: dictionary with metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation!")

        y_pred = self.predict(X_test)

        # Flatten predictions
        true_labels = [label for sent in y_test for label in sent]
        pred_labels = [label for sent in y_pred for label in sent]

        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support

        accuracy = accuracy_score(true_labels, pred_labels)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, pred_labels, average='weighted', zero_division=0
        )

        results = {
            'accuracy': round(accuracy, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
            'y_pred': y_pred
        }

        return results

    def get_feature_weights(self):
        """
        Get feature weights from trained model
        Returns top features by weight
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first!")

        # Get state features
        state_features = self.model.state_features_
        return state_features

    def save_model(self, filepath):
        """
        Save trained model to file
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving!")

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)

        print(f"✓ Model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load trained model from file
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")

        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)

        self.is_trained = True
        print(f"✓ Model loaded from {filepath}")

    def get_model_info(self):
        """
        Get information about the model
        """
        info = {
            'model_type': 'Conditional Random Fields (CRF)',
            'algorithm': 'LBFGS',
            'is_trained': self.is_trained,
            'num_features': len(self.model.state_features_) if self.is_trained else 0,
            'num_labels': len(self.model.classes_) if self.is_trained else 0,
        }
        return info

    def print_model_info(self):
        """
        Print model information
        """
        info = self.get_model_info()
        print("\n" + "=" * 50)
        print("           CRF MODEL INFORMATION")
        print("=" * 50)
        print(f"Model Type:    {info['model_type']}")
        print(f"Algorithm:     {info['algorithm']}")
        print(f"Is Trained:    {info['is_trained']}")
        if self.is_trained:
            print(f"Features:      {info['num_features']}")
            print(f"Label Classes: {info['num_labels']}")
            print(f"Classes:       {', '.join(self.model.classes_)}")
        print("=" * 50 + "\n")


def create_and_train_model(X_train, y_train, X_test, y_test, save_path='outputs/crf_model.pkl'):
    """
    Convenience function to create, train, and evaluate CRF model
    """
    # Create model
    model = LegalNERCRF()

    # Train
    model.train(X_train, y_train)

    # Evaluate
    results = model.evaluate(X_test, y_test)

    # Print results
    print("\n" + "=" * 50)
    print("           EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy:  {results['accuracy'] * 100:.2f}%")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1-Score:  {results['f1']:.4f}")
    print("=" * 50 + "\n")

    # Save model
    model.save_model(save_path)

    return model, results