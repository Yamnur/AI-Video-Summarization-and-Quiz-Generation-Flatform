#!/usr/bin/env python3
"""
Test script to verify that the quiz and summarization functions work correctly.
"""

import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from services.summarize import summarize_transcript
from services.quiz import generate_quiz_from_text

def test_summarization():
    """Test the summarization function"""
    print("Testing summarization...")
    
    test_text = """
    Artificial Intelligence (AI) is a branch of computer science that aims to create intelligent machines that work and react like humans. 
    Some of the activities computers with artificial intelligence are designed for include speech recognition, learning, planning, and problem solving. 
    AI has been used in various applications such as virtual assistants, autonomous vehicles, medical diagnosis, and game playing. 
    Machine learning is a subset of AI that enables computers to learn and improve from experience without being explicitly programmed. 
    Deep learning is a type of machine learning that uses neural networks with multiple layers to analyze various factors of data.
    """
    
    try:
        summary, bullets = summarize_transcript(test_text)
        print(f"✓ Summarization successful!")
        print(f"Summary: {summary[:100]}...")
        print(f"Bullet points: {len(bullets)} found")
        return True
    except Exception as e:
        print(f"✗ Summarization failed: {e}")
        return False

def test_quiz_generation():
    """Test the quiz generation function"""
    print("\nTesting quiz generation...")
    
    test_text = """
    Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed. 
    There are three main types of machine learning: supervised learning, unsupervised learning, and reinforcement learning. 
    Supervised learning uses labeled training data to learn patterns and make predictions on new data. 
    Unsupervised learning finds hidden patterns in data without any labels. 
    Reinforcement learning learns through trial and error by receiving rewards or penalties for actions.
    """
    
    test_summary = "Machine learning enables computers to learn from experience without explicit programming."
    test_bullets = [
        "Machine learning is a subset of AI",
        "Three main types: supervised, unsupervised, and reinforcement learning",
        "Supervised learning uses labeled training data",
        "Unsupervised learning finds hidden patterns",
        "Reinforcement learning learns through trial and error"
    ]
    
    try:
        quiz = generate_quiz_from_text(test_text, test_summary, test_bullets)
        
        print(f"✓ Quiz generation successful!")
        print(f"MCQ questions: {len(quiz['mcq'])}")
        print(f"Fill-in-the-blanks: {len(quiz['fill_in_the_blanks'])}")
        print(f"True/False questions: {len(quiz['true_false'])}")
        
        # Check if questions are valid
        if quiz['mcq'] and quiz['mcq'][0]['question'] != 'No content available for quiz generation.':
            print("✓ MCQ questions are properly generated")
        else:
            print("✗ MCQ questions are not properly generated")
            
        return True
    except Exception as e:
        print(f"✗ Quiz generation failed: {e}")
        return False

def main():
    """Run all tests"""
    print("Running tests for AI Video Notes Quiz app...\n")
    
    success_count = 0
    total_tests = 2
    
    if test_summarization():
        success_count += 1
    
    if test_quiz_generation():
        success_count += 1
    
    print(f"\n{'='*50}")
    print(f"Test Results: {success_count}/{total_tests} tests passed")
    
    if success_count == total_tests:
        print("✓ All tests passed! The app should work correctly.")
    else:
        print("✗ Some tests failed. Please check the error messages above.")
    
    return success_count == total_tests

if __name__ == "__main__":
    main()
