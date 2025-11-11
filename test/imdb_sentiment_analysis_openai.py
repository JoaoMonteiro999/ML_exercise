#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
IMDB Movie Reviews Sentiment Analysis with OpenAI

This script uses OpenAI's pre-trained language models to perform sentiment analysis
on the IMDB Movie Reviews dataset and compares the results with traditional ML approaches.
"""

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import time
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import openai
import tiktoken
from openai import OpenAI
import warnings
warnings.filterwarnings('ignore')

# Initialize OpenAI client
# Make sure to set OPENAI_API_KEY as an environment variable
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

print("# IMDB Movie Reviews Sentiment Analysis with OpenAI")
print("\n## Loading the dataset")

# Load the dataset
try:
    imdb_data = pd.read_csv('input/IMDB Dataset.csv')
    print(f"Dataset shape: {imdb_data.shape}")
    print(f"First few rows:\n{imdb_data.head(3)}")
    
    # Check sentiment distribution
    sentiment_counts = imdb_data['sentiment'].value_counts()
    print(f"\nSentiment distribution:\n{sentiment_counts}")
except Exception as e:
    print(f"Error loading dataset: {e}")
    print("Please make sure the dataset file exists in the correct location.")
    exit(1)

print("\n## Creating test set ")

# Split the dataset 
# Use the last 10,000 reviews as the test set
test_reviews = imdb_data.review[40000:]
test_sentiments = imdb_data.sentiment[40000:]
print(f"Test set shape: {test_reviews.shape}, {test_sentiments.shape}")

print("\n## Setting up token counting and cost tracking")

# Function to count tokens using tiktoken
def count_tokens(text, model="gpt-3.5-turbo"):
    """Count the number of tokens in a string"""
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

# Function to estimate the cost of a request
def estimate_cost(input_tokens, output_tokens=0, model="gpt-3.5-turbo"):
    """Estimate the cost of an API call based on tokens"""
    pricing = {
        "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002},  # per 1K tokens
        "gpt-4": {"input": 0.03, "output": 0.06}               # per 1K tokens
    }
    
    if model not in pricing:
        raise ValueError(f"Pricing not available for model {model}")
        
    input_cost = (input_tokens / 1000) * pricing[model]["input"]
    output_cost = (output_tokens / 1000) * pricing[model]["output"]
    
    return input_cost + output_cost

# Initialize a dictionary to track token usage and costs
token_tracker = {
    "total_input_tokens": 0,
    "total_output_tokens": 0,
    "total_cost": 0,
    "calls": 0,
    "by_model": {}
}

def track_usage(response, prompt, model):
    """Track token usage and cost from an API response"""
    global token_tracker
    
    # Extract usage statistics
    usage = response.usage
    prompt_tokens = usage.prompt_tokens
    completion_tokens = usage.completion_tokens
    total_tokens = usage.total_tokens
    
    # Calculate cost
    cost = estimate_cost(prompt_tokens, completion_tokens, model)
    
    # Update the tracker
    token_tracker["total_input_tokens"] += prompt_tokens
    token_tracker["total_output_tokens"] += completion_tokens
    token_tracker["total_cost"] += cost
    token_tracker["calls"] += 1
    
    # Track by model
    if model not in token_tracker["by_model"]:
        token_tracker["by_model"][model] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0,
            "calls": 0
        }
    
    token_tracker["by_model"][model]["input_tokens"] += prompt_tokens
    token_tracker["by_model"][model]["output_tokens"] += completion_tokens
    token_tracker["by_model"][model]["cost"] += cost
    token_tracker["by_model"][model]["calls"] += 1
    
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost": cost
    }

# Test the token counting function
sample_text = "This is a sample review to count tokens."
token_count = count_tokens(sample_text)
print(f"Sample text token count: {token_count}")
print(f"Estimated cost for this small text: ${estimate_cost(token_count, 10):.6f}")

print("\n## Implementing sentiment analysis functions")

def analyze_sentiment_basic(review, model="gpt-3.5-turbo"):
    """Basic prompt for sentiment analysis without much instruction"""
    prompt = f"Determine if the following movie review has a positive or negative sentiment:\n\n{review}"
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        # Track usage
        usage = track_usage(response, prompt, model)
        
        # Extract the sentiment from the response
        sentiment = response.choices[0].message.content.strip().lower()
        
        # Normalize output
        if "positive" in sentiment:
            return "positive", usage
        elif "negative" in sentiment:
            return "negative", usage
        else:
            return "unclear", usage
        
    except Exception as e:
        print(f"Error analyzing sentiment: {e}")
        return "error", None

def analyze_sentiment_structured(review, model="gpt-3.5-turbo"):
    """Structured output approach for sentiment analysis"""
    prompt = f"Analyze the sentiment of the following movie review. Output only 'positive' or 'negative':\n\n{review}"
    
    try:
        # Prepare the base parameters
        params = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a sentiment analysis assistant. Classify movie reviews as positive or negative. Respond with a JSON object containing a single 'sentiment' field that is either 'positive' or 'negative'."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0
        }
        
        # Only add response_format for models that support it
        if model != "gpt-4":
            params["response_format"] = {"type": "json_object"}
        
        response = client.chat.completions.create(**params)
        
        # Track usage
        usage = track_usage(response, prompt, model)
        
        # Extract the sentiment from the response
        content = response.choices[0].message.content.strip()
        
        # Parse JSON response
        try:
            result = json.loads(content)
            sentiment = result.get("sentiment", "").lower()
            if sentiment in ["positive", "negative"]:
                return sentiment, usage
            else:
                return "unclear", usage
        except json.JSONDecodeError:
            # Fallback if response isn't valid JSON
            if "positive" in content.lower():
                return "positive", usage
            elif "negative" in content.lower():
                return "negative", usage
            else:
                return "unclear", usage
            
    except Exception as e:
        print(f"Error analyzing sentiment with structured output: {e}")
        return "error", None

def analyze_sentiment_few_shot(review, model="gpt-3.5-turbo"):
    """Few-shot learning approach for sentiment analysis"""
    # Examples for few-shot learning
    examples = [
        {"review": "This movie was amazing! I loved the plot and the characters were so well developed.", "sentiment": "positive"},
        {"review": "I was really disappointed with this film. The acting was terrible and the story made no sense.", "sentiment": "negative"},
        {"review": "One of the best movies I've seen this year. The cinematography was breathtaking.", "sentiment": "positive"},
        {"review": "What a waste of time and money. I almost fell asleep during this boring movie.", "sentiment": "negative"},
        {"review": "The director did a fantastic job bringing this story to life. Highly recommend.", "sentiment": "positive"}
    ]
    
    # Build prompt with examples
    prompt = "Classify the sentiment of movie reviews as positive or negative.\n\nExamples:\n"
    for example in examples:
        prompt += f"Review: {example['review']}\nSentiment: {example['sentiment']}\n\n"
    
    prompt += f"Review: {review}\nSentiment:"
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=10
        )
        
        # Track usage
        usage = track_usage(response, prompt, model)
        
        # Extract the sentiment from the response
        sentiment = response.choices[0].message.content.strip().lower()
        
        # Normalize output
        if "positive" in sentiment:
            return "positive", usage
        elif "negative" in sentiment:
            return "negative", usage
        else:
            return "unclear", usage
        
    except Exception as e:
        print(f"Error analyzing sentiment with few-shot learning: {e}")
        return "error", None

print("\n## Testing on a sample review")

# Sample review for testing
sample_review = test_reviews.iloc[0]
print("Sample review:")
print(sample_review[:300] + "..." if len(sample_review) > 300 else sample_review)
print(f"\nActual sentiment: {test_sentiments.iloc[0]}")

# Test each approach if OpenAI API key is available
try:
    # Test the basic prompt approach
    print("\nTesting Basic prompt approach...")
    basic_sentiment, basic_usage = analyze_sentiment_basic(sample_review)
    print(f"Basic prompt sentiment: {basic_sentiment}")
    print(f"Token usage: {basic_usage}")

    # Test the structured output approach
    print("\nTesting Structured output approach...")
    structured_sentiment, structured_usage = analyze_sentiment_structured(sample_review)
    print(f"Structured output sentiment: {structured_sentiment}")
    print(f"Token usage: {structured_usage}")

    # Test the few-shot learning approach
    print("\nTesting Few-shot learning approach...")
    few_shot_sentiment, few_shot_usage = analyze_sentiment_few_shot(sample_review)
    print(f"Few-shot learning sentiment: {few_shot_sentiment}")
    print(f"Token usage: {few_shot_usage}")
    
except Exception as e:
    print(f"\nError testing approaches: {e}")
    print("Please check your OpenAI API key configuration.")

print("\n## Evaluate on Test Set")

def evaluate_approach(analyze_func, reviews, true_sentiments, model, approach_name):
    """Evaluate a sentiment analysis approach on a set of reviews"""
    predictions = []
    
    for i, review in enumerate(tqdm(reviews, desc=f"Evaluating {approach_name}")):
        # Add a delay to respect API rate limits
        if i > 0:
            time.sleep(0.5)
            
        sentiment, _ = analyze_func(review, model)
        predictions.append(sentiment)
    
    # Calculate metrics
    accuracy = accuracy_score(true_sentiments, predictions)
    report = classification_report(true_sentiments, predictions)
    cm = confusion_matrix(true_sentiments, predictions)
    
    return {
        "predictions": predictions,
        "accuracy": accuracy,
        "report": report,
        "confusion_matrix": cm
    }

# Set the sample size for evaluation
# Adjust based on budget and rate limits
SAMPLE_SIZE = 100  # Small size for demonstration - increase for better evaluation

# Take a random sample from the test set
np.random.seed(42)  # For reproducibility
test_indices = np.random.choice(len(test_reviews), SAMPLE_SIZE, replace=False)
sample_reviews = test_reviews.iloc[test_indices]
sample_sentiments = test_sentiments.iloc[test_indices]

print(f"\nEvaluating approaches on {SAMPLE_SIZE} random reviews from the test set...")
print("Note: This will make API calls and incur costs.")
print("You can adjust SAMPLE_SIZE in the code to control the number of API calls.")

run_evaluation = input("\nDo you want to run the evaluation? (y/n): ")

if run_evaluation.lower() == 'y':
    # Store results for comparison
    results = {}
    
    # Evaluate Basic Prompt Approach
    print("\nEvaluating Basic Prompt approach...")
    basic_prompt_results = evaluate_approach(
        analyze_sentiment_basic, 
        sample_reviews, 
        sample_sentiments, 
        "gpt-3.5-turbo", 
        "Basic Prompt"
    )
    results["Basic Prompt"] = basic_prompt_results
    
    print(f"Basic Prompt Accuracy: {basic_prompt_results['accuracy']:.4f}")
    print("\nClassification Report:")
    print(basic_prompt_results['report'])
    
    # Evaluate Structured Output Approach
    print("\nEvaluating Structured Output approach...")
    structured_output_results = evaluate_approach(
        analyze_sentiment_structured, 
        sample_reviews, 
        sample_sentiments, 
        "gpt-3.5-turbo", 
        "Structured Output"
    )
    results["Structured Output"] = structured_output_results
    
    print(f"Structured Output Accuracy: {structured_output_results['accuracy']:.4f}")
    print("\nClassification Report:")
    print(structured_output_results['report'])
    
    # Evaluate Few-Shot Learning Approach
    print("\nEvaluating Few-Shot Learning approach...")
    few_shot_results = evaluate_approach(
        analyze_sentiment_few_shot, 
        sample_reviews, 
        sample_sentiments, 
        "gpt-3.5-turbo", 
        "Few-Shot Learning"
    )
    results["Few-Shot Learning"] = few_shot_results
    
    print(f"Few-Shot Learning Accuracy: {few_shot_results['accuracy']:.4f}")
    print("\nClassification Report:")
    print(few_shot_results['report'])
    
    # Optional: Evaluate with GPT-4
    run_gpt4 = input("\nDo you want to evaluate using GPT-4? (higher cost) (y/n): ")
    if run_gpt4.lower() == 'y':
        # Use a smaller subset for GPT-4 due to higher cost
        GPT4_SAMPLE_SIZE = min(SAMPLE_SIZE, 10)
        gpt4_test_indices = np.random.choice(len(sample_reviews), GPT4_SAMPLE_SIZE, replace=False)
        gpt4_sample_reviews = sample_reviews.iloc[gpt4_test_indices]
        gpt4_sample_sentiments = sample_sentiments.iloc[gpt4_test_indices]
        
        print(f"\nEvaluating GPT-4 on {GPT4_SAMPLE_SIZE} reviews...")
        gpt4_results = evaluate_approach(
            analyze_sentiment_structured,  # Using the most effective approach
            gpt4_sample_reviews, 
            gpt4_sample_sentiments, 
            "gpt-4", 
            "GPT-4 with Structured Output"
        )
        results["GPT-4"] = gpt4_results
        
        print(f"GPT-4 Accuracy: {gpt4_results['accuracy']:.4f}")
        print("\nClassification Report:")
        print(gpt4_results['report'])
    
    # Display token usage and costs
    print("\n## Token Usage and Cost Summary")
    print(f"Total API Calls: {token_tracker['calls']}")
    print(f"Total Input Tokens: {token_tracker['total_input_tokens']}")
    print(f"Total Output Tokens: {token_tracker['total_output_tokens']}")
    print(f"Total Cost: ${token_tracker['total_cost']:.4f}")
    
    print("\nUsage by Model:")
    for model, stats in token_tracker["by_model"].items():
        print(f"  {model}:")
        print(f"    Calls: {stats['calls']}")
        print(f"    Input Tokens: {stats['input_tokens']}")
        print(f"    Output Tokens: {stats['output_tokens']}")
        print(f"    Cost: ${stats['cost']:.4f}")
    
    # Plot accuracy comparison
    print("\n## Results Visualization")
    print("Creating accuracy comparison plot...")
    
    approaches = list(results.keys())
    accuracies = [results[approach]["accuracy"] for approach in approaches]
    
    # Add Traditional ML from Exercise 1
    approaches.insert(0, "Traditional ML (Ex 1)")
    accuracies.insert(0, 0.8892)  # Best accuracy from Exercise 1
    
    # Plot
    plt.figure(figsize=(12, 6))
    bars = plt.bar(approaches, accuracies, color=['gray'] + ['skyblue', 'lightgreen', 'salmon', 'purple'][:len(approaches)-1])
    plt.title('Sentiment Analysis Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add accuracy values on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.4f}', ha='center', va='bottom')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('sentiment_analysis_comparison.png')
    print("Plot saved as 'sentiment_analysis_comparison.png'")
    
    print("\n## Conclusion")
    print("This script demonstrated how to use OpenAI's pre-trained language models for sentiment analysis.")
    print("We compared different prompting strategies and evaluated their performance against traditional ML approaches.")
    
    # Find the best approach
    openai_results = {k: v["accuracy"] for k, v in results.items()}
    best_approach = max(openai_results, key=openai_results.get)
    
    print(f"\nBest OpenAI approach: {best_approach} with accuracy {openai_results[best_approach]:.4f}")
    
    if openai_results[best_approach] > 0.8892:
        print("The best OpenAI approach outperformed the traditional ML approach from Exercise 1.")
    else:
        print("The traditional ML approach from Exercise 1 performed better than the OpenAI approaches.")
    
    print("\nFinal recommendations:")
    print("1. For production use, consider cost-performance tradeoffs between traditional ML and API-based approaches")
    print("2. If using OpenAI, the most effective prompting strategy was:", best_approach)
    print("3. To reduce costs, you can potentially use traditional ML for high-volume, straightforward cases")
    print("   and reserve OpenAI models for more complex or ambiguous reviews")

else:
    print("Evaluation skipped. You can run the evaluation later by changing run_evaluation to 'y'.")

print("\nScript completed. Thank you for using the OpenAI IMDB sentiment analysis tool!") 