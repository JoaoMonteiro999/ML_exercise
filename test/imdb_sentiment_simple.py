#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Simplified IMDB Movie Reviews Sentiment Analysis with OpenAI

This script uses OpenAI's GPT-3.5-turbo to perform sentiment analysis
on the IMDB Movie Reviews dataset in a streamlined way.
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
import time
from sklearn.metrics import classification_report, accuracy_score
from openai import OpenAI
import matplotlib.pyplot as plt
import tiktoken

# Import os to access environment variables
import os

# Function to count tokens
def count_tokens(text, model="gpt-3.5-turbo"):
    """Count the number of tokens in a string"""
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

# Function to estimate cost
def estimate_cost(input_tokens, output_tokens, model="gpt-3.5-turbo"):
    """Estimate the cost of an API call based on tokens"""
    pricing = {
        "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002}  # per 1K tokens
    }
    
    input_cost = (input_tokens / 1000) * pricing[model]["input"]
    output_cost = (output_tokens / 1000) * pricing[model]["output"]
    
    return input_cost + output_cost

# Initialize token and cost tracker
token_tracker = {
    "total_input_tokens": 0,
    "total_output_tokens": 0,
    "total_cost": 0,
    "total_calls": 0
}

# Initialize OpenAI client - set your API key here
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# Load the dataset
print("Loading IMDB dataset...")
imdb_data = pd.read_csv('input/IMDB Dataset.csv')
print(f"Dataset loaded: {imdb_data.shape[0]} reviews")

# Create test set (last 10,000 reviews)
test_reviews = imdb_data.review[40000:]
test_sentiments = imdb_data.sentiment[40000:]

# Set sample size (adjust based on budget)
SAMPLE_SIZE = 100  # Small sample for demonstration

# Take a random sample from the test set
np.random.seed(42)  # For reproducibility
test_indices = np.random.choice(len(test_reviews), SAMPLE_SIZE, replace=False)
sample_reviews = test_reviews.iloc[test_indices].reset_index(drop=True)
sample_sentiments = test_sentiments.iloc[test_indices].reset_index(drop=True)

# Simple function to analyze sentiment
def analyze_sentiment(review):
    """Analyze the sentiment of a movie review using OpenAI API"""
    try:
        model = "gpt-3.5-turbo"
        prompt = f"Is this movie review positive or negative? Respond with only one word.\n\nReview: {review}"
        
        # Track input tokens
        input_tokens = count_tokens(prompt, model)
        token_tracker["total_input_tokens"] += input_tokens
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a sentiment analysis assistant. Respond with only the word 'positive' or 'negative'."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=10
        )
        
        # Extract the sentiment prediction
        prediction = response.choices[0].message.content.strip().lower()
        
        # Track output tokens and cost
        output_tokens = count_tokens(prediction, model)
        token_tracker["total_output_tokens"] += output_tokens
        call_cost = estimate_cost(input_tokens, output_tokens, model)
        token_tracker["total_cost"] += call_cost
        token_tracker["total_calls"] += 1
        
        # Ensure prediction is either 'positive' or 'negative'
        if prediction in ['positive', 'negative']:
            return prediction
        else:
            # Default to most common class if response is unclear
            return 'positive'
            
    except Exception as e:
        print(f"Error: {e}")
        # Default to most common class if there's an error
        return 'positive'

# Evaluate the model
print(f"\nEvaluating sentiment analysis on {SAMPLE_SIZE} reviews...")
predictions = []

# Process each review
for i, review in enumerate(tqdm(sample_reviews)):
    # Rate limiting to avoid API errors
    if i > 0:
        time.sleep(0.5)
    
    # Get prediction
    prediction = analyze_sentiment(review)
    predictions.append(prediction)
    
    # Print progress every 10 samples
    if (i + 1) % 10 == 0:
        print(f"Processed {i + 1}/{SAMPLE_SIZE} reviews")

# Calculate metrics
accuracy = accuracy_score(sample_sentiments, predictions)
report = classification_report(sample_sentiments, predictions)

# Print results
print("\nResults:")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(report)

# Create a simple plot
print("\nCreating accuracy visualization...")
plt.figure(figsize=(8, 5))
plt.bar(['GPT-3.5-turbo'], [accuracy], color='skyblue')
plt.title('IMDB Sentiment Analysis Accuracy')
plt.ylabel('Accuracy')
plt.ylim(0, 1.0)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add accuracy value on top of bar
plt.text(0, accuracy + 0.02, f'{accuracy:.4f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('sentiment_simple_results.png')
print("Plot saved as 'sentiment_simple_results.png'")

# Display token usage and cost summary
print("\n## Token Usage and Cost Summary")
print(f"Total API Calls: {token_tracker['total_calls']}")
print(f"Total Input Tokens: {token_tracker['total_input_tokens']:,}")
print(f"Total Output Tokens: {token_tracker['total_output_tokens']:,}")
print(f"Average Tokens per Review: {(token_tracker['total_input_tokens'] + token_tracker['total_output_tokens']) / token_tracker['total_calls']:.2f}")
print(f"Total Cost: ${token_tracker['total_cost']:.4f}")
print(f"Average Cost per Review: ${token_tracker['total_cost'] / token_tracker['total_calls']:.6f}")

print("\nScript completed!") 