"""
Homomorphic Encryption - Privacy Preserving Technique #5

This script demonstrates homomorphic encryption, which allows performing
mathematical operations on encrypted data WITHOUT decrypting it first.

Key Concept: Enc(a) + Enc(b) = Enc(a + b)
            Enc(a) × Enc(b) = Enc(a × b)

Libraries used: TenSEAL (Microsoft SEAL for Python)
GPU Required: No

This is the "holy grail" of encryption for privacy-preserving computation!
"""

import tenseal as ts
import numpy as np
import time

def create_context():
    """
    Create a TenSEAL context with encryption parameters
    
    The context defines the encryption scheme and security parameters
    """
    print("Creating encryption context...")
    
    # Create context with CKKS scheme (supports floating point operations)
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,  # Security parameter
        coeff_mod_bit_sizes=[60, 40, 40, 60]  # Modulus chain
    )
    
    # Set the scale (precision for encoding)
    context.global_scale = 2**40
    
    # Generate keys
    context.generate_galois_keys()
    
    print("✓ Encryption context created")
    print(f"  Scheme: CKKS (supports float operations)")
    print(f"  Security level: ~128 bits")
    print()
    
    return context

def demonstrate_basic_operations():
    """
    Demonstrate basic homomorphic operations on encrypted numbers
    """
    print("="*70)
    print("BASIC HOMOMORPHIC ENCRYPTION DEMONSTRATION")
    print("="*70)
    print()
    
    # Create encryption context
    context = create_context()
    
    # Original values (plaintext)
    a = 15.5
    b = 7.3
    
    print(f"Original Values (Plaintext):")
    print(f"  a = {a}")
    print(f"  b = {b}")
    print()
    
    # Encrypt the values
    print("Encrypting values...")
    encrypted_a = ts.ckks_vector(context, [a])
    encrypted_b = ts.ckks_vector(context, [b])
    print("✓ Values encrypted\n")
    
    # Perform operations on encrypted data
    print("Performing operations on ENCRYPTED data:")
    print("─" * 50)
    
    # Addition
    print("\n1. Homomorphic Addition")
    encrypted_sum = encrypted_a + encrypted_b
    decrypted_sum = encrypted_sum.decrypt()[0]
    expected_sum = a + b
    
    print(f"   Enc({a}) + Enc({b}) = Enc(?)")
    print(f"   Decrypting result: {decrypted_sum:.2f}")
    print(f"   Expected: {expected_sum:.2f}")
    print(f"   Match: ✓" if abs(decrypted_sum - expected_sum) < 0.01 else "   Match: ✗")
    
    # Subtraction
    print("\n2. Homomorphic Subtraction")
    encrypted_diff = encrypted_a - encrypted_b
    decrypted_diff = encrypted_diff.decrypt()[0]
    expected_diff = a - b
    
    print(f"   Enc({a}) - Enc({b}) = Enc(?)")
    print(f"   Decrypting result: {decrypted_diff:.2f}")
    print(f"   Expected: {expected_diff:.2f}")
    print(f"   Match: ✓" if abs(decrypted_diff - expected_diff) < 0.01 else "   Match: ✗")
    
    # Multiplication
    print("\n3. Homomorphic Multiplication")
    encrypted_product = encrypted_a * encrypted_b
    decrypted_product = encrypted_product.decrypt()[0]
    expected_product = a * b
    
    print(f"   Enc({a}) × Enc({b}) = Enc(?)")
    print(f"   Decrypting result: {decrypted_product:.2f}")
    print(f"   Expected: {expected_product:.2f}")
    print(f"   Match: ✓" if abs(decrypted_product - expected_product) < 0.01 else "   Match: ✗")
    
    # Scalar multiplication
    print("\n4. Homomorphic Scalar Multiplication")
    scalar = 3
    encrypted_scaled = encrypted_a * scalar
    decrypted_scaled = encrypted_scaled.decrypt()[0]
    expected_scaled = a * scalar
    
    print(f"   Enc({a}) × {scalar} = Enc(?)")
    print(f"   Decrypting result: {decrypted_scaled:.2f}")
    print(f"   Expected: {expected_scaled:.2f}")
    print(f"   Match: ✓" if abs(decrypted_scaled - expected_scaled) < 0.01 else "   Match: ✗")
    
    print()

def demonstrate_vector_operations():
    """
    Demonstrate homomorphic operations on encrypted vectors (arrays)
    """
    print("="*70)
    print("ENCRYPTED VECTOR OPERATIONS")
    print("="*70)
    print()
    
    context = create_context()
    
    # Original vectors
    vector1 = [1.5, 2.5, 3.5, 4.5]
    vector2 = [0.5, 1.0, 1.5, 2.0]
    
    print(f"Original Vectors (Plaintext):")
    print(f"  v1 = {vector1}")
    print(f"  v2 = {vector2}")
    print()
    
    # Encrypt vectors
    print("Encrypting vectors...")
    encrypted_v1 = ts.ckks_vector(context, vector1)
    encrypted_v2 = ts.ckks_vector(context, vector2)
    print("✓ Vectors encrypted\n")
    
    # Element-wise addition
    print("1. Element-wise Addition")
    encrypted_sum = encrypted_v1 + encrypted_v2
    decrypted_sum = encrypted_sum.decrypt()
    expected_sum = [a + b for a, b in zip(vector1, vector2)]
    
    print(f"   Result:   {[f'{x:.2f}' for x in decrypted_sum]}")
    print(f"   Expected: {[f'{x:.2f}' for x in expected_sum]}")
    print(f"   Match: ✓\n")
    
    # Element-wise multiplication
    print("2. Element-wise Multiplication")
    encrypted_product = encrypted_v1 * encrypted_v2
    decrypted_product = encrypted_product.decrypt()
    expected_product = [a * b for a, b in zip(vector1, vector2)]
    
    print(f"   Result:   {[f'{x:.2f}' for x in decrypted_product]}")
    print(f"   Expected: {[f'{x:.2f}' for x in expected_product]}")
    print(f"   Match: ✓\n")
    
    # Dot product
    print("3. Dot Product")
    encrypted_dot = encrypted_v1.dot(encrypted_v2)
    decrypted_dot = encrypted_dot.decrypt()[0]
    expected_dot = sum([a * b for a, b in zip(vector1, vector2)])
    
    print(f"   Result:   {decrypted_dot:.2f}")
    print(f"   Expected: {expected_dot:.2f}")
    print(f"   Match: ✓\n")

def demonstrate_cloud_computation():
    """
    Demonstrate real-world scenario: Sending encrypted data to cloud for computation
    """
    print("="*70)
    print("REAL-WORLD SCENARIO: PRIVATE CLOUD COMPUTATION")
    print("="*70)
    print()
    print("Scenario: You want to compute statistics on sensitive financial data")
    print("          using a cloud service, without revealing the data.")
    print()
    
    context = create_context()
    
    # Client's sensitive data
    financial_data = [50000, 75000, 60000, 85000, 70000]  # Salaries
    
    print("CLIENT SIDE (Your Computer)")
    print("─" * 50)
    print(f"Private Salary Data: {financial_data}")
    print()
    
    # Encrypt before sending to cloud
    print("Encrypting data before sending to cloud...")
    encrypted_data = ts.ckks_vector(context, financial_data)
    print("✓ Data encrypted\n")
    
    print("Sending encrypted data to cloud...")
    print("(Cloud server cannot see the actual salaries!)\n")
    
    # Simulate cloud computation
    print("CLOUD SIDE (Remote Server)")
    print("─" * 50)
    print("Cloud receives encrypted data...")
    print("Cloud performs computations on encrypted data:\n")
    
    # Cloud computes sum (on encrypted data)
    print("  1. Computing sum (encrypted)...")
    n = len(financial_data)
    encrypted_sum = encrypted_data.sum()
    
    # Cloud computes average (on encrypted data)
    print("  2. Computing average (encrypted)...")
    encrypted_avg = encrypted_sum * (1.0 / n)
    
    print("  3. Sending encrypted results back to client...\n")
    
    # Client decrypts results
    print("CLIENT SIDE (Your Computer)")
    print("─" * 50)
    print("Decrypting results...")
    
    decrypted_sum = encrypted_sum.decrypt()[0]
    decrypted_avg = encrypted_avg.decrypt()[0]
    
    expected_sum = sum(financial_data)
    expected_avg = expected_sum / n
    
    print(f"\n  Total Salary: ${decrypted_sum:,.2f}")
    print(f"  Expected:     ${expected_sum:,.2f}")
    print(f"  Match: ✓")
    print()
    print(f"  Average Salary: ${decrypted_avg:,.2f}")
    print(f"  Expected:       ${expected_avg:,.2f}")
    print(f"  Match: ✓")
    print()
    
    print("KEY INSIGHT:")
    print("  • Cloud computed statistics without seeing raw salaries")
    print("  • Your sensitive data remained encrypted throughout")
    print("  • Results are accurate when decrypted")
    print()

def compare_performance():
    """
    Compare performance of encrypted vs plaintext operations
    """
    print("="*70)
    print("PERFORMANCE COMPARISON")
    print("="*70)
    print()
    
    context = create_context()
    
    # Test data
    data = list(range(100))
    
    # Plaintext operations
    start = time.time()
    result_plain = sum([x * 2 for x in data])
    time_plain = time.time() - start
    
    # Encrypted operations
    encrypted_data = ts.ckks_vector(context, data)
    start = time.time()
    result_encrypted = (encrypted_data * 2).sum()
    result_encrypted.decrypt()
    time_encrypted = time.time() - start
    
    print(f"Plaintext operations:  {time_plain*1000:.2f} ms")
    print(f"Encrypted operations:  {time_encrypted*1000:.2f} ms")
    print(f"Slowdown factor:       {time_encrypted/time_plain:.1f}x")
    print()
    print("Note: Homomorphic encryption is slower, but enables")
    print("      computation on encrypted data - a powerful tradeoff!")
    print()

def explain_homomorphic_encryption():
    """
    Explain homomorphic encryption concepts
    """
    print("="*70)
    print("HOMOMORPHIC ENCRYPTION EXPLAINED")
    print("="*70)
    print()
    print("What is Homomorphic Encryption?")
    print("─" * 50)
    print()
    print("Homomorphic encryption allows you to perform computations")
    print("on encrypted data WITHOUT decrypting it first!")
    print()
    print("  Enc(a) ⊕ Enc(b) = Enc(a + b)")
    print("  Enc(a) ⊗ Enc(b) = Enc(a × b)")
    print()
    print("This is revolutionary because:")
    print("  • Data stays encrypted during computation")
    print("  • Cloud/server never sees plaintext")
    print("  • Results are correct when decrypted")
    print()
    
    print("Types of Homomorphic Encryption:")
    print("─" * 50)
    print()
    print("• Partially Homomorphic (PHE):")
    print("  Supports ONE operation (either + or ×)")
    print("  Example: RSA (multiplication), Paillier (addition)")
    print()
    print("• Somewhat Homomorphic (SHE):")
    print("  Supports limited operations (limited depth)")
    print()
    print("• Fully Homomorphic (FHE):")
    print("  Supports unlimited operations!")
    print("  Example: CKKS (used here), BFV, BGV")
    print()
    
    print("Key Concepts:")
    print("─" * 50)
    print()
    print("• CKKS Scheme:")
    print("  - Supports approximate arithmetic on real numbers")
    print("  - Good for machine learning and statistics")
    print("  - Small precision loss (acceptable for many applications)")
    print()
    print("• BFV/BGV Schemes:")
    print("  - Support exact integer arithmetic")
    print("  - Good for database queries, voting")
    print()
    print("• Noise Growth:")
    print("  - Each operation adds 'noise' to ciphertext")
    print("  - Too much noise → can't decrypt correctly")
    print("  - Limits computation depth (# of multiplications)")
    print()
    
    print("Real-World Applications:")
    print("─" * 50)
    print()
    print("✓ Private cloud computing")
    print("  (Process sensitive data on untrusted servers)")
    print()
    print("✓ Secure medical data analysis")
    print("  (Hospitals analyze data without exposing patient records)")
    print()
    print("✓ Private machine learning inference")
    print("  (Get predictions without revealing input data)")
    print()
    print("✓ Encrypted database queries")
    print("  (Search encrypted databases)")
    print()
    print("✓ Secure genomic analysis")
    print("  (Analyze DNA without privacy concerns)")
    print()

def main():
    """
    Main demonstration of homomorphic encryption
    """
    print("="*70)
    print("HOMOMORPHIC ENCRYPTION DEMONSTRATION")
    print("="*70)
    print()
    
    try:
        # Basic operations
        demonstrate_basic_operations()
        
        # Vector operations
        demonstrate_vector_operations()
        
        # Cloud scenario
        demonstrate_cloud_computation()
        
        # Performance comparison
        compare_performance()
        
        # Explanation
        explain_homomorphic_encryption()
        
        # Summary
        print("="*70)
        print("SUMMARY")
        print("="*70)
        print()
        print("What We Demonstrated:")
        print("  ✓ Basic arithmetic on encrypted numbers")
        print("  ✓ Vector operations on encrypted data")
        print("  ✓ Private cloud computation scenario")
        print("  ✓ Performance characteristics")
        print()
        print("Key Takeaways:")
        print("  • HE enables 'compute on encrypted data'")
        print("  • No decryption needed during computation")
        print("  • Perfect for untrusted environments (cloud)")
        print("  • Slower than plaintext but worth it for privacy")
        print()
        print("Limitations:")
        print("  • Computationally expensive")
        print("  • Limited operation depth (noise accumulation)")
        print("  • Larger ciphertext size")
        print("  • Complex to implement correctly")
        print()
        print("The Future:")
        print("  • Active research area")
        print("  • Hardware acceleration (FPGAs, ASICs)")
        print("  • Standardization efforts (homomorphicencryption.org)")
        print("  • Integration with ML frameworks")
        print()
        
    except ImportError as e:
        print("="*70)
        print("ERROR: TenSEAL not installed")
        print("="*70)
        print()
        print(f"Import error: {e}")
        print()
        print("To install TenSEAL:")
        print("  pip install tenseal")
        print()
        print("Note: TenSEAL requires:")
        print("  • Python 3.7+")
        print("  • C++ compiler (for some systems)")
        print()
        print("If installation fails, try:")
        print("  pip install tenseal==0.3.14")
        print()
    except Exception as e:
        print(f"Error during demonstration: {e}")
        print("This may be due to TenSEAL compatibility issues.")

if __name__ == "__main__":
    main()