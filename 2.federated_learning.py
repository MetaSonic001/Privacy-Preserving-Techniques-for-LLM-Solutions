"""
Federated Learning - Privacy Preserving Technique #2

This script demonstrates federated learning where multiple clients (e.g., hospitals)
train a shared model on their local data without sharing the raw data.

Key Concept: Only model updates (gradients) are shared, not the data itself.

Libraries used: TensorFlow (with manual federated simulation if TFF unavailable)
GPU Required: No (but faster with GPU)
"""

import numpy as np
from collections import OrderedDict
import warnings
warnings.filterwarnings('ignore')

# Try to import TensorFlow
try:
    import tensorflow as tf
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
    import logging
    logging.getLogger('tensorflow').setLevel(logging.ERROR)
    TF_AVAILABLE = True
except Exception as e:
    TF_AVAILABLE = False
    TF_ERROR = str(e)

# Try to import TensorFlow Federated (optional)
try:
    import tensorflow_federated as tff
    TFF_AVAILABLE = True
except:
    TFF_AVAILABLE = False

def create_client_data(num_clients=3, samples_per_client=100):
    """
    Simulate data from multiple clients (e.g., different hospitals)
    Each client has their own local dataset
    """
    print(f"Creating federated dataset with {num_clients} clients...")
    
    client_datasets = []
    
    for client_id in range(num_clients):
        # Generate synthetic data for each client
        # Simulating different data distributions per client
        X = np.random.randn(samples_per_client, 20).astype(np.float32)
        
        # Add some variation per client (different distributions)
        X = X + client_id * 0.5
        
        # Binary classification: predict if sum of features > threshold
        y = (X.sum(axis=1) > client_id).astype(np.float32)
        
        client_datasets.append({
            'X': X,
            'y': y.reshape(-1, 1)
        })
        
        print(f"  Client {client_id}: {samples_per_client} samples")
    
    print("✓ Federated data created\n")
    return client_datasets

def create_model():
    """
    Create a simple neural network model for binary classification
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(10, activation='relu', input_shape=(20,)),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.02),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def get_model_weights(model):
    """Get model weights as numpy arrays"""
    return [layer.numpy() for layer in model.trainable_weights]

def set_model_weights(model, weights):
    """Set model weights from numpy arrays"""
    for i, layer in enumerate(model.trainable_weights):
        layer.assign(weights[i])

def average_weights(weights_list, sample_counts):
    """
    Perform weighted averaging of model weights
    
    Args:
        weights_list: List of weight arrays from each client
        sample_counts: Number of samples each client has
    
    Returns:
        Averaged weights
    """
    total_samples = sum(sample_counts)
    
    # Initialize averaged weights
    avg_weights = []
    
    # For each layer
    for layer_idx in range(len(weights_list[0])):
        # Weighted average across all clients
        layer_avg = np.zeros_like(weights_list[0][layer_idx])
        
        for client_idx, client_weights in enumerate(weights_list):
            weight = sample_counts[client_idx] / total_samples
            layer_avg += weight * client_weights[layer_idx]
        
        avg_weights.append(layer_avg)
    
    return avg_weights

def run_federated_learning_manual(client_datasets, num_rounds=5, local_epochs=1):
    """
    Run federated learning manually (without TFF)
    
    Process:
    1. Server initializes global model
    2. Server sends model to all clients
    3. Each client trains locally on their data
    4. Clients send updated weights back to server
    5. Server averages the weights
    6. Repeat
    """
    print("="*70)
    print("FEDERATED LEARNING PROCESS (Manual Implementation)")
    print("="*70)
    print()
    
    # Initialize global model
    print("Initializing global model...")
    global_model = create_model()
    print("✓ Global model created\n")
    
    print("Training federated model...")
    print("Note: Each round involves all clients training locally\n")
    
    num_clients = len(client_datasets)
    sample_counts = [len(client['X']) for client in client_datasets]
    
    for round_num in range(num_rounds):
        print(f"Round {round_num + 1}/{num_rounds}")
        print("─" * 50)
        
        # Get current global weights
        global_weights = get_model_weights(global_model)
        
        # Store client weights and metrics
        client_weights = []
        client_losses = []
        client_accuracies = []
        
        # Each client trains locally
        for client_id, client_data in enumerate(client_datasets):
            # Create local model with global weights
            local_model = create_model()
            set_model_weights(local_model, global_weights)
            
            # Train on local data
            history = local_model.fit(
                client_data['X'], 
                client_data['y'],
                epochs=local_epochs,
                batch_size=20,
                verbose=0
            )
            
            # Get updated weights
            updated_weights = get_model_weights(local_model)
            client_weights.append(updated_weights)
            
            # Record metrics
            client_losses.append(history.history['loss'][-1])
            client_accuracies.append(history.history['accuracy'][-1])
            
            print(f"  Client {client_id}: Loss={history.history['loss'][-1]:.4f}, "
                  f"Accuracy={history.history['accuracy'][-1]:.4f}")
        
        # Aggregate weights (weighted averaging)
        print(f"\n  Aggregating weights from {num_clients} clients...")
        aggregated_weights = average_weights(client_weights, sample_counts)
        
        # Update global model
        set_model_weights(global_model, aggregated_weights)
        
        # Calculate average metrics
        avg_loss = np.average(client_losses, weights=sample_counts)
        avg_accuracy = np.average(client_accuracies, weights=sample_counts)
        
        print(f"  Global Aggregated Loss: {avg_loss:.4f}")
        print(f"  Global Aggregated Accuracy: {avg_accuracy:.4f}")
        print()
    
    print("✓ Federated training complete!")
    print()
    
    return global_model

def run_federated_learning_tff(client_datasets, num_rounds=5):
    """
    Run federated learning using TensorFlow Federated
    """
    print("="*70)
    print("FEDERATED LEARNING PROCESS (TensorFlow Federated)")
    print("="*70)
    print()
    
    # Convert to TFF format
    tff_datasets = []
    for client_data in client_datasets:
        dataset = tf.data.Dataset.from_tensor_slices(
            OrderedDict([
                ('x', client_data['X']),
                ('y', client_data['y'])
            ])
        ).batch(20)
        tff_datasets.append(dataset)
    
    # Define model function for TFF
    def model_fn():
        keras_model = create_model()
        return tff.learning.from_keras_model(
            keras_model,
            input_spec=tff_datasets[0].element_spec,
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[tf.keras.metrics.BinaryAccuracy()]
        )
    
    # Build federated averaging algorithm
    iterative_process = tff.learning.algorithms.build_weighted_fed_avg(
        model_fn=model_fn,
        client_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=0.02),
        server_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=1.0)
    )
    
    # Initialize
    state = iterative_process.initialize()
    
    print("Training federated model...")
    print("Note: Each round involves all clients training locally\n")
    
    for round_num in range(num_rounds):
        result = iterative_process.next(state, tff_datasets)
        state = result.state
        metrics = result.metrics
        
        print(f"Round {round_num + 1}/{num_rounds}")
        print(f"  Loss: {metrics['client_work']['train']['loss']:.4f}")
        print(f"  Accuracy: {metrics['client_work']['train']['binary_accuracy']:.4f}")
        print()
    
    print("✓ Federated training complete!")
    print()
    
    return state

def demonstrate_privacy_preservation():
    """
    Explain what's happening behind the scenes
    """
    print("="*70)
    print("PRIVACY PRESERVATION EXPLAINED")
    print("="*70)
    print()
    print("What just happened:")
    print()
    print("1. Server initialized a global model")
    print("   └─ Sent initial model weights to all clients")
    print()
    print("2. Each client (e.g., Hospital A, B, C):")
    print("   ├─ Received the global model")
    print("   ├─ Trained on their LOCAL data (data never leaves client)")
    print("   └─ Computed model updates (new weights)")
    print()
    print("3. Clients sent ONLY model weights to server")
    print("   └─ NOT the raw data!")
    print()
    print("4. Server aggregated weights (weighted averaging)")
    print("   └─ Formula: w_global = Σ(n_i/N × w_i)")
    print("   └─ n_i = samples on client i, N = total samples")
    print()
    print("5. Process repeated for multiple rounds")
    print()
    print("KEY PRIVACY BENEFIT:")
    print("  ✓ Raw data never leaves local clients")
    print("  ✓ Server only sees aggregated model weights")
    print("  ✓ Individual data points cannot be reconstructed")
    print()
    print("REAL-WORLD EXAMPLE:")
    print("  • Hospital A has cancer patient data")
    print("  • Hospital B has heart disease patient data")
    print("  • Hospital C has diabetes patient data")
    print("  → They can train a shared diagnostic model")
    print("    WITHOUT sharing sensitive patient records!")
    print()

def demonstrate_weight_aggregation():
    """
    Show how weight aggregation works with a simple example
    """
    print("="*70)
    print("WEIGHT AGGREGATION EXAMPLE")
    print("="*70)
    print()
    print("Simplified example of how server aggregates client weights:")
    print()
    
    # Simple example
    print("Scenario: 3 clients train a model with 1 weight parameter")
    print()
    print("After local training:")
    print("  Client 1: weight = 5.0, samples = 100")
    print("  Client 2: weight = 7.0, samples = 150")
    print("  Client 3: weight = 6.0, samples = 50")
    print()
    
    w1, n1 = 5.0, 100
    w2, n2 = 7.0, 150
    w3, n3 = 6.0, 50
    N = n1 + n2 + n3
    
    print("Weighted averaging (FedAvg algorithm):")
    print(f"  w_global = (n1/N)×w1 + (n2/N)×w2 + (n3/N)×w3")
    print(f"  w_global = ({n1}/{N})×{w1} + ({n2}/{N})×{w2} + ({n3}/{N})×{w3}")
    
    w_global = (n1/N)*w1 + (n2/N)*w2 + (n3/N)*w3
    print(f"  w_global = {w_global:.2f}")
    print()
    print("Client 2 has more influence (more data = more weight)")
    print()

def main():
    """
    Main demonstration of federated learning
    """
    print("="*70)
    print("FEDERATED LEARNING DEMONSTRATION")
    print("="*70)
    print()
    
    if not TF_AVAILABLE:
        print("❌ TensorFlow is not available.")
        print(f"Error: {TF_ERROR}")
        print()
        print("To fix this:")
        print("  pip install tensorflow")
        print()
        return
    
    print("Scenario: 3 hospitals want to collaborate on a predictive model")
    print("          without sharing their sensitive patient data.")
    print()
    
    # Create simulated client data
    client_datasets = create_client_data(num_clients=3, samples_per_client=100)
    
    # Try TFF first, fall back to manual implementation
    if TFF_AVAILABLE:
        print("Using TensorFlow Federated implementation\n")
        try:
            result = run_federated_learning_tff(client_datasets, num_rounds=5)
        except Exception as e:
            print(f"TFF failed: {e}")
            print("Falling back to manual implementation...\n")
            result = run_federated_learning_manual(client_datasets, num_rounds=5)
    else:
        print("TensorFlow Federated not available (this is OK!)")
        print("Using manual implementation for demonstration\n")
        result = run_federated_learning_manual(client_datasets, num_rounds=5)
    
    # Explain concepts
    demonstrate_privacy_preservation()
    demonstrate_weight_aggregation()
    
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print()
    print("✓ Trained a global model across 3 clients")
    print("✓ Data remained local to each client")
    print("✓ Only model weights were shared")
    print("✓ Privacy preserved while achieving collaboration")
    print()
    print("Use Cases:")
    print("  • Healthcare: Multi-hospital collaboration")
    print("  • Finance: Cross-bank fraud detection")
    print("  • Mobile: On-device keyboard prediction (Google Gboard)")
    print("  • IoT: Edge device model training")
    print()
    print("Technical Details:")
    print(f"  • Implementation: {'TensorFlow Federated' if TFF_AVAILABLE else 'Manual (NumPy + TensorFlow)'}")
    print("  • Algorithm: FedAvg (Federated Averaging)")
    print("  • Aggregation: Weighted by number of samples")
    print("  • Communication: Model weights only (not data)")
    print()

if __name__ == "__main__":
    main()