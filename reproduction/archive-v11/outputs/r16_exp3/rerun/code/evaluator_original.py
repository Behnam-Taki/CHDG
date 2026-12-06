import json
import random
import sys

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
from typing import List, Dict, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier, MLPRegressor
import warnings
from model import SyntheticGeneratorModel
import matplotlib

from toolbox import memoize

matplotlib.use("Agg")

warnings.filterwarnings('ignore')


# ============================================================================
# NEW: Language-Agnostic Feature Extractors
# ============================================================================

class LanguageAgnosticFeatureExtractor:
    """
    Feature extractor that doesn't assume natural language properties.
    Combines character-level, n-gram, and statistical features.
    """

    def __init__(self, ngram_range=(2, 4), max_ngrams=1000, use_char_features=True):
        """
        Args:
            ngram_range: tuple of (min_n, max_n) for character n-grams
            max_ngrams: maximum number of n-grams to keep (most frequent)
            use_char_features: whether to include character-level features
        """
        self.ngram_range = ngram_range
        self.max_ngrams = max_ngrams
        self.use_char_features = use_char_features

        # Will be set during fit
        self.char_to_idx = {}
        self.ngram_to_idx = {}
        self.vocab_size = 0

    def _extract_ngrams(self, text: str) -> Dict[str, int]:
        """Extract character n-grams from text"""
        ngram_counts = {}
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for i in range(len(text) - n + 1):
                ng = text[i:i + n]
                ngram_counts[ng] = ngram_counts.get(ng, 0) + 1
        return ngram_counts

    def _build_vocabulary(self, texts: List[str]):
        """Build character and n-gram vocabularies from training texts"""
        # Character vocabulary
        if self.use_char_features:
            all_chars = set()
            for text in texts:
                all_chars.update(text)
            self.char_to_idx = {ch: idx for idx, ch in enumerate(sorted(all_chars))}
            self.vocab_size = len(self.char_to_idx)

        # N-gram vocabulary - collect all n-grams with their frequencies
        ngram_freqs = {}
        for text in texts:
            ngrams = self._extract_ngrams(text)
            for ng, count in ngrams.items():
                ngram_freqs[ng] = ngram_freqs.get(ng, 0) + count

        # Keep only top max_ngrams most frequent
        sorted_ngrams = sorted(ngram_freqs.items(), key=lambda x: x[1], reverse=True)
        top_ngrams = [ng for ng, _ in sorted_ngrams[:self.max_ngrams]]
        self.ngram_to_idx = {ng: idx for idx, ng in enumerate(top_ngrams)}

    def _compute_statistical_features(self, text: str) -> np.ndarray:
        """Compute language-agnostic statistical features"""
        if len(text) == 0:
            return np.zeros(10)

        # Character diversity
        unique_chars = len(set(text))
        unique_ratio = unique_chars / len(text)

        # Character frequency entropy
        char_counts = {}
        for ch in text:
            char_counts[ch] = char_counts.get(ch, 0) + 1
        char_probs = np.array([count / len(text) for count in char_counts.values()])
        entropy = -np.sum(char_probs * np.log2(char_probs + 1e-10))

        # Repetition patterns
        max_repeat = 1
        current_repeat = 1
        for i in range(1, len(text)):
            if text[i] == text[i - 1]:
                current_repeat += 1
                max_repeat = max(max_repeat, current_repeat)
            else:
                current_repeat = 1

        # Length-based features
        text_length = len(text)

        # Bigram entropy
        bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
        bigram_counts = {}
        for bg in bigrams:
            bigram_counts[bg] = bigram_counts.get(bg, 0) + 1
        bigram_probs = np.array([count / len(bigrams) for count in bigram_counts.values()])
        bigram_entropy = -np.sum(bigram_probs * np.log2(bigram_probs + 1e-10))

        # Compressibility estimate (simple run-length)
        compressed_length = 1
        for i in range(1, len(text)):
            if text[i] != text[i - 1]:
                compressed_length += 1
        compression_ratio = compressed_length / len(text)

        return np.array([
            unique_chars,
            unique_ratio,
            entropy,
            max_repeat,
            text_length,
            bigram_entropy,
            compression_ratio,
            len(bigrams) / (len(text) + 1),  # bigram density
            len(char_counts),  # vocabulary size
            np.std(list(char_counts.values()))  # char frequency variance
        ])

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit on texts and transform to feature matrix"""
        self._build_vocabulary(texts)
        return self.transform(texts)

    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts to feature matrix"""
        features_list = []

        for text in texts:
            features = []

            # Character-level features (frequency vector)
            if self.use_char_features and self.char_to_idx:
                char_vec = np.zeros(len(self.char_to_idx))
                for ch in text:
                    if ch in self.char_to_idx:
                        char_vec[self.char_to_idx[ch]] += 1
                # Normalize by text length
                if len(text) > 0:
                    char_vec = char_vec / len(text)
                features.append(char_vec)

            # N-gram features (frequency vector)
            if self.ngram_to_idx:
                ngram_vec = np.zeros(len(self.ngram_to_idx))
                ngrams = self._extract_ngrams(text)
                for ng, count in ngrams.items():
                    if ng in self.ngram_to_idx:
                        ngram_vec[self.ngram_to_idx[ng]] += count
                # Normalize
                total_ngrams = sum(ngrams.values())
                if total_ngrams > 0:
                    ngram_vec = ngram_vec / total_ngrams
                features.append(ngram_vec)

            # Statistical features
            stat_features = self._compute_statistical_features(text)
            features.append(stat_features)

            # Concatenate all feature types
            combined = np.concatenate(features)
            features_list.append(combined)

        return np.array(features_list)


# ============================================================================
# MODIFIED: Updated MachineLearningPerformer with new feature extraction
# ============================================================================

class DataHolder:
    def __init__(self, model: SyntheticGeneratorModel, per_dist_sample_count: int):
        self.model = model
        self.per_dist_sample_count = per_dist_sample_count
        self._cache: Dict[str, List[str]] = dict()

    def get_data(self, dist_id: str, use_cache=True) -> List[str]:
        if not use_cache or dist_id not in self._cache:
            self._cache[dist_id] = [self.model.root_document_distribution.generate_sample(dist_id)
                                    for _ in range(self.per_dist_sample_count)]
        return self._cache[dist_id]


class MachineLearningPerfomer:
    @staticmethod
    def evaluate_classification(
            train_data: List[Tuple[str, int]],
            test_data: List[Tuple[str, int]]
    ) -> Dict[str, float]:
        """
        Train several classifiers and return metrics for the best model (selected by CV accuracy on the train set).

        MODIFIED: Now uses LanguageAgnosticFeatureExtractor instead of TfidfVectorizer

        Returns:
          - accuracy: test accuracy
          - error: log-loss on the test set (fallback to 1 - accuracy if unavailable)
          - best_model: name of the selected model
          - cv_score: mean CV accuracy of the selected model
        """
        try:
            # Split texts and labels
            X_train_texts = [x for x, _ in train_data]
            y_train = [y for _, y in train_data]
            X_test_texts = [x for x, _ in test_data]
            y_test = [y for _, y in test_data]

            # Edge cases
            if len(set(y_train)) < 2 or not X_train_texts or not X_test_texts:
                return {'accuracy': 0.0, 'error': float('inf'), 'best_model': 'none', 'cv_score': 0.0}

            # NEW: Language-agnostic feature extraction
            # Instead of TF-IDF, use custom feature extractor
            feature_extractor = LanguageAgnosticFeatureExtractor(
                ngram_range=(2, 4),  # character bigrams to 4-grams
                max_ngrams=800,  # keep top 800 n-grams
                use_char_features=True
            )

            X_train = feature_extractor.fit_transform(X_train_texts)
            X_test = feature_extractor.transform(X_test_texts)

            # Fixed model: Logistic Regression
            model = LogisticRegression(
                random_state=42,
                max_iter=1000,
                solver='liblinear'
            )

            # Cross-validation score
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
            cv_mean = float(np.mean(cv_scores))

            # Fit on full train
            model.fit(X_train, y_train)

            # Evaluate on test
            y_pred = model.predict(X_test)
            acc = float(accuracy_score(y_test, y_pred))

            # Log-loss
            try:
                y_proba = model.predict_proba(X_test)
                err = float(log_loss(y_test, y_proba))
            except Exception as e:
                print(f"[WARN] log_loss failed: {e}")
                err = float(1.0 - acc)

            return {
                'accuracy': acc,
                'error': err,
                'best_model': "logistic_regression",
                'cv_score': cv_mean
            }

        except Exception as e:
            print(f"Classification evaluation failed: {e}")
            return {'accuracy': 0.0, 'error': float('inf'), 'best_model': 'none', 'cv_score': 0.0}

    @staticmethod
    def evaluate_autoencoder(
            train_data: List[str],
            test_data: List[str]
    ) -> Dict[str, float]:
        """
        Neural-network autoencoder using MLPRegressor to reconstruct features.

        MODIFIED: Now uses LanguageAgnosticFeatureExtractor instead of TfidfVectorizer

        Returns:
          - error: MSE reconstruction error on the test set
          - mae_error / max_error / min_error / std_error: additional diagnostics
        """
        try:
            if not train_data or not test_data:
                return {'error': float('inf')}

            # NEW: Language-agnostic feature extraction
            # Instead of TF-IDF, use custom feature extractor
            feature_extractor = LanguageAgnosticFeatureExtractor(
                ngram_range=(2, 4),  # character bigrams to 4-grams
                max_ngrams=600,  # keep top 600 n-grams (smaller for autoencoder)
                use_char_features=True
            )

            X_train = feature_extractor.fit_transform(train_data)
            X_test = feature_extractor.transform(test_data)

            # Scale to zero-mean/unit-variance
            scaler = StandardScaler(with_mean=True, with_std=True)
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            input_dim = X_train_s.shape[1]
            # Symmetric bottleneck (autoencoder-like)
            hidden = (min(512, max(64, input_dim // 2)), max(64, input_dim // 4))

            ae = MLPRegressor(
                hidden_layer_sizes=(hidden[0], hidden[1], hidden[0]),
                activation='relu',
                learning_rate_init=1e-3,
                solver='adam',
                max_iter=400,
                random_state=42,
                early_stopping=True,
                n_iter_no_change=15,
                verbose=False
            )

            # Train to reconstruct X_train_s
            ae.fit(X_train_s, X_train_s)

            # Reconstruct test
            X_test_rec = ae.predict(X_test_s)

            # Errors
            mse = float(np.mean((X_test_s - X_test_rec) ** 2))
            mae = float(np.mean(np.abs(X_test_s - X_test_rec)))
            per_sample_mse = np.mean((X_test_s - X_test_rec) ** 2, axis=1)

            return {
                'error': mse,
                'mae_error': mae,
                'max_error': float(np.max(per_sample_mse)),
                'min_error': float(np.min(per_sample_mse)),
                'std_error': float(np.std(per_sample_mse))
            }

        except Exception as e:
            print(f"Autoencoder evaluation failed: {e}")
            return {'error': float('inf')}


# ============================================================================
# UNCHANGED: Rest of the code remains the same
# ============================================================================

class DistEvaluator:
    def __init__(
            self,
            model: SyntheticGeneratorModel,
            model_name: str = "model",
            dist_sample_count: int = 25,
            per_dist_sample_count: int = 12000,
            classification_train_ratio: float = 0.8,
            custom_lca_range: List[int] = None
    ):
        self.model_name = model_name
        self.dist_sample_count = dist_sample_count
        self.classification_train_ratio = classification_train_ratio
        self.custom_lca_range = custom_lca_range
        self._data_holder = DataHolder(model=model, per_dist_sample_count=per_dist_sample_count)
        self._model_depth = DistEvaluator._get_model_depth(model)
        self._model_branching_factor = DistEvaluator._get_model_branching_factor(model)

    @staticmethod
    def _get_model_depth(model: SyntheticGeneratorModel) -> int:
        model_depth = 0
        current_node = model.root_document_distribution
        while current_node.derivations:
            current_node = current_node.derivations[0]
            model_depth += 1
        return model_depth

    @staticmethod
    def _get_model_branching_factor(model: SyntheticGeneratorModel) -> int:
        return len(model.root_document_distribution.derivations)

    @memoize(cache_dir=f'.cache/{os.getenv("RUN_NAME", "no_name")}/metrics')
    def _compare(self, dist_id1: str, dist_id2: str) -> Dict[str, float]:
        data1 = self._data_holder.get_data(dist_id1)
        data2 = self._data_holder.get_data(dist_id2, use_cache=(dist_id1 != dist_id2))
        dataset = [(element, 0) for element in data1] + [(element, 1) for element in data2]
        random.shuffle(dataset)
        split_index = int(self.classification_train_ratio * len(dataset))
        classification_eval_metrics = MachineLearningPerfomer.evaluate_classification(
            train_data=dataset[:split_index], test_data=dataset[split_index:])
        autoencoder_eval_metrics = MachineLearningPerfomer.evaluate_autoencoder(
            train_data=data1, test_data=data2)
        eval_metrics = {f'classification_{metric}': value for metric, value in classification_eval_metrics.items()} | \
                       {f'autoencoder_{metric}': value for metric, value in autoencoder_eval_metrics.items()}
        return eval_metrics

    @memoize(cache_dir=f'.cache/{os.getenv("RUN_NAME", "no_name")}/leaves')
    def _random_choose_leaves(self, lca_farness: int, run_number: int) -> Tuple[str, str]:
        """
        :param lca_farness: The distance between each of two leaves from their lowest common ancestor
        """
        if lca_farness > self._model_depth:
            raise ValueError()
        first_node_address = [random.randint(1, self._model_branching_factor) for _ in range(self._model_depth)]
        if lca_farness == 0:
            second_node_address = first_node_address
        else:
            first_node_separtion_index = first_node_address[self._model_depth - lca_farness]
            r = random.randint(1, self._model_branching_factor - 1)
            second_node_separtion_index = r if r < first_node_separtion_index else r + 1
            second_node_address = \
                first_node_address[:self._model_depth - lca_farness] + \
                [second_node_separtion_index] + \
                [random.randint(1, self._model_branching_factor) for _ in range(lca_farness - 1)]
        address_to_id = lambda x: 'root' + ''.join([f'.#{ind}' for ind in x])
        return address_to_id(first_node_address), address_to_id(second_node_address)

    def save_results(self, results: Dict[str, Dict[int, float]]) -> str:
        """
        Save results to a text file with model name and lca_farness count in filename.
        Returns the filename.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        max_lca_farness = max(max(farness_dict.keys()) for farness_dict in results.values())
        filename = f"evaluation_results_{self.model_name}_lca{max_lca_farness + 1}_{timestamp}.txt"

        # Create results directory if it doesn't exist
        run_name = os.getenv("RUN_NAME", "no_name")
        os.makedirs(f".data/{run_name}/results", exist_ok=True)
        filepath = os.path.join(f".data/{run_name}/results", filename)

        with open(filepath, 'w') as f:
            f.write(f"Evaluation Results\n")
            f.write(f"==================\n\n")
            f.write(f"Model Name: {self.model_name}\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model Depth: {self._model_depth}\n")
            f.write(f"Model Branching Factor: {self._model_branching_factor}\n")
            f.write(f"Distribution Sample Count: {self.dist_sample_count}\n")
            f.write(f"Per Distribution Sample Count: {self._data_holder.per_dist_sample_count}\n")
            f.write(f"Classification Train Ratio: {self.classification_train_ratio}\n")
            f.write(f"Max LCA Farness: {max_lca_farness}\n")

            # Add information about LCA range used
            if self.custom_lca_range:
                f.write(f"Custom LCA Range: {self.custom_lca_range}\n")
            else:
                f.write(f"LCA Range: 0 to {self._model_depth} (default)\n")

            f.write("\n")

            f.write("Detailed Results:\n")
            f.write("-" * 50 + "\n\n")

            # Write results in a readable format
            for metric_name, farness_dict in results.items():
                f.write(f"{metric_name}:\n")
                for lca_farness, value in sorted(farness_dict.items()):
                    f.write(f"  LCA Farness {lca_farness}: {value:.6f}\n")
                f.write("\n")

            # Write JSON format for easy parsing
            f.write("\nJSON Format:\n")
            f.write("-" * 20 + "\n")
            f.write(json.dumps(results, indent=4))

        print(f"Results saved to: {filepath}")
        return filepath

    def get_metrics(self) -> Dict[str, Dict[int, float]]:
        print(f'Starting to evaluate')
        results = dict()

        # Determine LCA farness range to test
        if self.custom_lca_range:
            lca_range = self.custom_lca_range
            print(f'Using custom LCA range: {lca_range}')
        else:
            lca_range = range(self._model_depth + 1)
            print(f'Using default LCA range: 0 to {self._model_depth}')

        # Track which models were used for reporting
        used_models = {'classification': set(), 'autoencoder': set()}

        for lca_farness in lca_range:
            if lca_farness > self._model_depth:
                print(f'Skipping lca_farness={lca_farness} (exceeds model depth {self._model_depth})')
                continue

            print(f'  Running evaluations for lca_farness={lca_farness}')
            metric_values: Dict[str, List[float]] = dict()
            for run_number in range(self.dist_sample_count):
                dist_sample = self._random_choose_leaves(lca_farness, run_number)
                print(f'    Running all evaluations between {dist_sample}')
                metrics = self._compare(dist_sample[0], dist_sample[1])
                print(f'    Compare result: {metrics}')
                # Track which models were used
                if 'classification_best_model' in metrics:
                    used_models['classification'].add(metrics['classification_best_model'])
                if 'autoencoder_best_model' in metrics:
                    used_models['autoencoder'].add(metrics['autoencoder_best_model'])

                for metric, value in metrics.items():
                    if metric not in metric_values:
                        metric_values[metric] = []
                    metric_values[metric].append(value)

            aggregated_metrics = {f'mean_{metric}': sum(values) / len(values) for metric, values in
                                  metric_values.items() if not metric.endswith('_best_model')}
            aggregated_metrics.update({
                f'median_{metric}': float(np.median(values))
                for metric, values in metric_values.items()
                if not metric.endswith('_best_model')
            })
            aggregated_metrics.update({
                f'var_{metric}': sum((x - sum(values) / len(values)) ** 2 for x in values) / len(values)
                for metric, values in metric_values.items()
                if not metric.endswith('_best_model')
            })
            print(f'  Metrics for lca_farness={lca_farness}: {aggregated_metrics}')

            # Add more aggregation here
            for metric, value in aggregated_metrics.items():
                if metric not in results:
                    results[metric] = dict()
                results[metric][lca_farness] = value

        # Store model usage information
        self._used_models = used_models
        print(
            f'Models used - Classification: {used_models["classification"]}, Autoencoder: {used_models["autoencoder"]}')
        print(f'Final Metrics={results}')
        return results

    def run_complete_evaluation(self) -> Tuple[Dict[str, Dict[int, float]], str]:
        """
        Run complete evaluation including metrics calculation and saving results.
        No plots are generated.
        Returns: (results_dict, log_file_path)
        """
        print(f"Starting complete evaluation for model: {self.model_name}")
        print("=" * 60)

        # Get metrics
        results = self.get_metrics()

        # Save results to file
        log_file_path = self.save_results(results)

        print("\nEvaluation Complete!")
        print(f"Results saved to: {log_file_path}")

        return results, log_file_path


class Tee(object):
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def main():
    # List of models to evaluate
    models_to_evaluate = [
        "model_#115"
    ]

    # Get configuration from environment variables
    dist_sample_count = int(os.getenv('DIST_SAMPLE_COUNT', '25'))
    per_dist_sample_count = int(os.getenv('PER_DIST_SAMPLE_COUNT', '15000'))

    # Base path for models
    base_model_path = os.path.join("saved_models")

    # Iterate through each model
    for model_name in models_to_evaluate:
        print("\n" + "=" * 80)
        print(f"EVALUATING MODEL: {model_name}")
        print("=" * 80 + "\n")

        # Set RUN_NAME for this model
        os.environ["RUN_NAME"] = model_name

        # Construct full model path
        model_path = os.path.join(base_model_path, model_name)

        # Check if model exists
        if not os.path.exists(model_path):
            print(f"WARNING: Model not found at {model_path}. Skipping...")
            continue

        try:
            # Create evaluator for this model
            de = DistEvaluator(
                model=SyntheticGeneratorModel.load(model_path),
                model_name=model_name,
                dist_sample_count=dist_sample_count,
                per_dist_sample_count=per_dist_sample_count
            )

            # Run evaluation (no plots)
            results, log_file = de.run_complete_evaluation()

            # Print results to console in JSON format
            print(f"\nJSON Results for {model_name}:")
            print(json.dumps(results, indent=4))

        except Exception as e:
            print(f"ERROR: Failed to evaluate {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    print("\n" + "=" * 80)
    print("ALL MODEL EVALUATIONS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    # Setup logging for all models
    main_run_name = os.getenv("RUN_NAME", "batch_evaluation")
    os.makedirs(f".data/{main_run_name}", exist_ok=True)
    f = open(f".data/{main_run_name}/logs.logs", "a")
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    try:
        sys.stdout = Tee(sys.stdout, f)
        sys.stderr = Tee(sys.stderr, f)
        main()
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        f.close()
