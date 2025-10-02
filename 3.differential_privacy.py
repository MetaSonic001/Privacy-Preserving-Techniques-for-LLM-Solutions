"""
Differential Privacy - Privacy Preserving Technique #3

This script demonstrates differential privacy by adding calibrated noise
to model training to prevent the model from memorizing individual data points.

Key Concept: Add mathematical noise such that removing any single individual's
data doesn't significantly change the output.

Libraries used: NumPy, scikit-learn (simulated DP)
GPU Required: No

Note: For production DP, use libraries like Opacus or TensorFlow Privacy
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

class DifferentiallyPrivateLogisticRegression:
    """
    Simple implementation of differentially private logistic regression
    using output perturbation method
    """
    
    def __init__(self, epsilon=1.0, delta=1e-5):
        """
        Initialize DP logistic regression
        
        Parameters:
        - epsilon: Privacy budget (lower = more private, less accurate)
        - delta: Probability of privacy breach (should be very small)
        """
        self.epsilon = epsilon
        self.delta = delta
        self.model = LogisticRegression(max_iter=1000)
        self.is_private = False
        
    def fit(self, X, y, apply_dp=True):
        """
        Train the model with or without differential privacy
        """
        # Train the base model
        self.model.fit(X, y)
        
        if apply_dp:
            self._add_noise_to_parameters()
            self.is_private = True
        
        return self
    
    def _add_noise_to_parameters(self):
        """
        Add Laplacian noise to model parameters for differential privacy
        """
        # Calculate sensitivity (simplified version)
        # In practice, this depends on the algorithm and data
        sensitivity = 1.0
        
        # Calculate noise scale based on epsilon
        noise_scale = sensitivity / self.epsilon
        
        # Add noise to model coefficients
        original_coef = self.model.coef_.copy()
        noise = np.random.laplace(0, noise_scale, original_coef.shape)
        self.model.coef_ = original_coef + noise
        
        # Add noise to intercept
        original_intercept = self.model.intercept_.copy()
        noise_intercept = np.random.laplace(0, noise_scale, original_intercept.shape)
        self.model.intercept_ = original_intercept + noise_intercept
    
    def predict(self, X):
        """
        Make predictions using the (possibly private) model
        """
        return self.model.predict(X)
    
    def score(self, X, y):
        """
        Calculate accuracy
        """
        predictions = self.predict(X)
        return accuracy_score(y, predictions)

def create_dataset(n_samples=1000):
    """
    Create a synthetic binary classification dataset
    """
    print("Creating synthetic dataset...")
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_classes=2,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"✓ Created dataset: {len(X_train)} training, {len(X_test)} test samples\n")
    
    return X_train, X_test, y_train, y_test

def compare_models(X_train, X_test, y_train, y_test):
    """
    Compare non-private vs differentially private models
    """
    print("="*70)
    print("MODEL COMPARISON: NON-PRIVATE vs PRIVATE")
    print("="*70)
    print()
    
    # Train non-private model
    print("Training NON-PRIVATE model...")
    model_no_privacy = DifferentiallyPrivateLogisticRegression()
    model_no_privacy.fit(X_train, y_train, apply_dp=False)
    
    train_acc_no_privacy = model_no_privacy.score(X_train, y_train)
    test_acc_no_privacy = model_no_privacy.score(X_test, y_test)
    
    print(f"  Train Accuracy: {train_acc_no_privacy:.4f}")
    print(f"  Test Accuracy:  {test_acc_no_privacy:.4f}")
    print()
    
    # Train models with different privacy budgets
    epsilons = [10.0, 5.0, 1.0, 0.5]
    
    print("Training DIFFERENTIALLY PRIVATE models with varying privacy levels...")
    print("(Lower epsilon = stronger privacy = more noise = less accuracy)\n")
    
    results = []
    
    for epsilon in epsilons:
        model_private = DifferentiallyPrivateLogisticRegression(epsilon=epsilon)
        model_private.fit(X_train, y_train, apply_dp=True)
        
        train_acc_private = model_private.score(X_train, y_train)
        test_acc_private = model_private.score(X_test, y_test)
        
        results.append({
            'epsilon': epsilon,
            'train_acc': train_acc_private,
            'test_acc': test_acc_private
        })
        
        privacy_level = "Weak" if epsilon >= 5 else "Moderate" if epsilon >= 1 else "Strong"
        
        print(f"  ε = {epsilon:4.1f} ({privacy_level} Privacy)")
        print(f"    Train Accuracy: {train_acc_private:.4f}")
        print(f"    Test Accuracy:  {test_acc_private:.4f}")
        print()
    
    return model_no_privacy, results

def explain_differential_privacy():
    """
    Explain what differential privacy means
    """
    print("="*70)
    print("DIFFERENTIAL PRIVACY EXPLAINED")
    print("="*70)
    print()
    print("What is Differential Privacy?")
    print("─" * 40)
    print()
    print("Differential Privacy (DP) provides a mathematical guarantee:")
    print()
    print("  'Whether or not your data is in the dataset,")
    print("   the output of the algorithm will be nearly the same.'")
    print()
    print("This means an attacker cannot determine if a specific person's")
    print("data was used in training, protecting individual privacy.")
    print()
    
    print("Key Parameters:")
    print("─" * 40)
    print()
    print("• Epsilon (ε): Privacy budget")
    print("  ├─ Lower ε = Stronger privacy (more noise)")
    print("  ├─ Higher ε = Weaker privacy (less noise)")
    print("  └─ Typical values: 0.1 to 10")
    print()
    print("• Delta (δ): Probability of privacy breach")
    print("  └─ Should be very small (e.g., 1e-5)")
    print()
    
    print("How It Works:")
    print("─" * 40)
    print()
    print("1. Train model on sensitive data")
    print("2. Add calibrated noise to model parameters or outputs")
    print("3. Noise is carefully calculated based on ε and sensitivity")
    print("4. Result: Model works well but can't memorize individuals")
    print()
    
    print("Privacy-Utility Tradeoff:")
    print("─" * 40)
    print()
    print("  More Privacy (low ε) → More Noise → Lower Accuracy")
    print("  Less Privacy (high ε) → Less Noise → Higher Accuracy")
    print()
    print("The goal is to find the sweet spot where privacy is strong")
    print("but the model is still useful!")
    print()

def main():
    """
    Main demonstration of differential privacy
    """
    print("="*70)
    print("DIFFERENTIAL PRIVACY DEMONSTRATION")
    print("="*70)
    print()
    print("Scenario: Training a model on sensitive medical data")
    print("          while protecting individual patient privacy.")
    print()
    
    # Create dataset
    X_train, X_test, y_train, y_test = create_dataset(n_samples=1000)
    
    # Compare models
    model_no_privacy, private_results = compare_models(
        X_train, X_test, y_train, y_test
    )
    
    # Explain the concept
    explain_differential_privacy()
    
    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print()
    print("Key Insights:")
    print()
    print("✓ Non-private model: High accuracy but no privacy guarantees")
    print("✓ Private models: Mathematical privacy guarantees with small")
    print("  accuracy trade-off")
    print()
    print("Real-World Applications:")
    print("  • Apple: Differential privacy for iOS analytics")
    print("  • Google: Chrome browsing data analysis")
    print("  • US Census: Protecting individual responses")
    print("  • Healthcare: Medical research on patient data")
    print()
    print("Privacy Budget Management:")
    print("  • Each query/training 'spends' privacy budget (ε)")
    print("  • Once budget is exhausted, no more queries allowed")
    print("  • This prevents privacy leakage over multiple accesses")
    print()

if __name__ == "__main__":
    main()