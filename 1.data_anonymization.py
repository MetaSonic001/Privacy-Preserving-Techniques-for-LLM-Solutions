"""
Data Anonymization - Privacy Preserving Technique #1

This script demonstrates how to anonymize sensitive data using:
1. Data Masking: Replace real data with fake but realistic data
2. Generalization: Reduce precision of data (e.g., exact age -> age range)

Libraries used: Faker, pandas
GPU Required: No
"""

from faker import Faker
import pandas as pd
import random

# Initialize Faker for generating fake data
fake = Faker()

def create_sample_data(num_records=100):
    """
    Create sample dataset with sensitive information
    Simulates a healthcare or customer database
    """
    print("Creating sample dataset with sensitive information...")
    
    data = {
        'id': range(1, num_records + 1),
        'name': [fake.name() for _ in range(num_records)],
        'email': [fake.email() for _ in range(num_records)],
        'phone': [fake.phone_number() for _ in range(num_records)],
        'address': [fake.address().replace('\n', ', ') for _ in range(num_records)],
        'age': [random.randint(18, 80) for _ in range(num_records)],
        'salary': [random.randint(30000, 150000) for _ in range(num_records)],
        'diagnosis': [random.choice(['Diabetes', 'Hypertension', 'Asthma', 'Arthritis', 'None']) 
                     for _ in range(num_records)]
    }
    
    df = pd.DataFrame(data)
    df.to_csv('sample_data.csv', index=False)
    print(f"✓ Created sample_data.csv with {num_records} records\n")
    
    return df

def mask_data(df):
    """
    Apply data masking: Replace sensitive information with fake data
    """
    print("Applying data masking...")
    
    masked_df = df.copy()
    
    # Mask names with fake names
    masked_df['name'] = [fake.name() for _ in range(len(df))]
    
    # Mask emails with fake emails
    masked_df['email'] = [fake.email() for _ in range(len(df))]
    
    # Mask phone numbers
    masked_df['phone'] = [fake.phone_number() for _ in range(len(df))]
    
    # Mask addresses
    masked_df['address'] = [fake.address().replace('\n', ', ') for _ in range(len(df))]
    
    print("✓ Masked: names, emails, phone numbers, addresses")
    
    return masked_df

def generalize_data(df):
    """
    Apply generalization: Reduce precision of sensitive attributes
    """
    print("\nApplying data generalization...")
    
    generalized_df = df.copy()
    
    # Generalize age to age ranges
    def age_to_range(age):
        if age < 25:
            return '18-24'
        elif age < 35:
            return '25-34'
        elif age < 45:
            return '35-44'
        elif age < 55:
            return '45-54'
        elif age < 65:
            return '55-64'
        else:
            return '65+'
    
    generalized_df['age_range'] = generalized_df['age'].apply(age_to_range)
    generalized_df = generalized_df.drop('age', axis=1)
    
    # Generalize salary to salary brackets
    def salary_to_bracket(salary):
        if salary < 40000:
            return '30k-40k'
        elif salary < 60000:
            return '40k-60k'
        elif salary < 80000:
            return '60k-80k'
        elif salary < 100000:
            return '80k-100k'
        else:
            return '100k+'
    
    generalized_df['salary_bracket'] = generalized_df['salary'].apply(salary_to_bracket)
    generalized_df = generalized_df.drop('salary', axis=1)
    
    print("✓ Generalized: ages → age ranges, salaries → salary brackets")
    
    return generalized_df

def tokenize_diagnosis(df):
    """
    Apply tokenization: Replace sensitive values with tokens
    """
    print("\nApplying tokenization to diagnosis...")
    
    tokenized_df = df.copy()
    
    # Create a mapping of diagnosis to tokens
    unique_diagnoses = df['diagnosis'].unique()
    token_map = {diagnosis: f"TOKEN_{i:04d}" for i, diagnosis in enumerate(unique_diagnoses)}
    
    # Store mapping securely (in real scenarios, this would be encrypted and stored separately)
    print("\nDiagnosis Token Mapping (store this securely):")
    for diagnosis, token in token_map.items():
        print(f"  {diagnosis} → {token}")
    
    # Replace diagnosis with tokens
    tokenized_df['diagnosis_token'] = tokenized_df['diagnosis'].map(token_map)
    tokenized_df = tokenized_df.drop('diagnosis', axis=1)
    
    print("\n✓ Tokenized: diagnosis values")
    
    return tokenized_df

def main():
    """
    Main function to demonstrate data anonymization techniques
    """
    print("="*70)
    print("DATA ANONYMIZATION DEMONSTRATION")
    print("="*70)
    print()
    
    # Step 1: Create sample data
    original_df = create_sample_data(num_records=50)
    
    print("Original Data Sample (first 3 rows):")
    print(original_df.head(3))
    print()
    
    # Step 2: Apply masking
    masked_df = mask_data(original_df)
    
    # Step 3: Apply generalization
    generalized_df = generalize_data(masked_df)
    
    # Step 4: Apply tokenization
    anonymized_df = tokenize_diagnosis(generalized_df)
    
    # Save anonymized data
    anonymized_df.to_csv('anonymized_data.csv', index=False)
    print()
    print("="*70)
    print("ANONYMIZATION COMPLETE")
    print("="*70)
    print("\nAnonymized Data Sample (first 3 rows):")
    print(anonymized_df.head(3))
    print()
    print("✓ Saved anonymized data to 'anonymized_data.csv'")
    print()
    
    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print("\nOriginal columns:", list(original_df.columns))
    print("Anonymized columns:", list(anonymized_df.columns))
    print()
    print("Privacy enhancements applied:")
    print("  1. ✓ Masked PII (names, emails, phones, addresses)")
    print("  2. ✓ Generalized numerical data (age, salary)")
    print("  3. ✓ Tokenized sensitive categories (diagnosis)")
    print()
    print("Key Insight: Anonymized data maintains utility for analysis")
    print("             while protecting individual privacy!")
    print()

if __name__ == "__main__":
    main()