#  makemore: Character-Level Language Model

This repository contains a complete, step-by-step implementation of a character-level bigram language model. It is designed to generate text character by character. 

The code is heavily commented and structured to be extremely easy to follow for anyone learning the fundamentals of natural language processing and deep learning. The implementation is taken from Andrej Karpathy's "makemore" tutorial series - Particularly the first Video https://youtu.be/PaCmpygFfXo?si=J_IEvBKcTPIloyTm

## 🧠 What is in this Repository?

The project tackles the exact same problem—predicting the next character in a sequence—using two fundamentally different approaches. 

### Method 1: The Statistical Bigram Probability Model
This is the classic, counting-based approach to generating text. We iterate through a dataset of words, look at every pair of consecutive characters (a bigram), and simply count how often they appear together. 

* **The Math:** We calculate the maximum likelihood estimate by normalizing the row counts to get a probability distribution.
  $P(c_i | c_{i-1}) = \frac{\text{count}(c_{i-1}, c_i)}{\sum_{c} \text{count}(c_{i-1}, c)}$
* **💡 The Intuition:** Imagine you are reading a word and cover up the next letter. If the current letter is 'q', your brain immediately guesses the next letter is 'u' because you have seen that pair so many times. This model does the exact same thing by building a massive grid (a 27x27 matrix for the alphabet plus a start/end token) and recording the frequency of every single letter pair.

### Method 2: The Neural Network Approach (Gradient Descent)
Instead of explicitly counting pairs, we build a single-layer neural network to *learn* the probabilities. 

* **The Setup:** We feed the network a single character as an input (using one-hot encoding), and it outputs a probability distribution for the next character. 
* **The Math:** The network applies a linear transformation followed by a softmax function to output probabilities. We evaluate the model's performance using Negative Log-Likelihood (NLL) loss:
  $Loss = -\frac{1}{N} \sum_{i=1}^{N} \log(p_i)$
  We then use Stochastic Gradient Descent (SGD) to update the weights matrix and minimize this loss.
* **💡 The Intuition:** Think of the weights matrix as a series of dials. Initially, the network guesses the next letter completely at random. When it guesses wrong, we calculate the error (the loss), figure out which direction to turn the dials to make a better guess next time (the gradient), and make a tiny adjustment (the learning rate). Over thousands of iterations, the network naturally tunes its own dials until its predictions match the real-world probabilities.

## 🎯 Features

* **Beginner Friendly:** Every single block of code is accompanied by detailed comments explaining *what* it does and *why* it is necessary.
* **Step-by-Step Progression:** The notebook builds up from creating the vocabulary, to building the probability matrix, to constructing the neural network from scratch without relying on complex high-level library abstractions.
* **Optimized and Simple:** The code avoids unnecessary complexity, keeping the focus purely on the core mechanics of bigram models and gradient descent.

## 🛠️ How to Run

Since the code is structured in a clear, step-by-step format, the easiest way to run and experiment with it is through a Jupyter Notebook environment.
