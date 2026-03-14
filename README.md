# Machine Learning Link Prediction Using Graph Theory

This project uses graph theory and machine learning to predict potential friendships in a social network.

## Overview
In this project, each person is represented as a node and each friendship is represented as an edge.  
The program extracts graph-based features such as:

- number of mutual friends
- degree of user 1
- degree of user 2

These features are used to train a logistic regression model that predicts whether two people are likely to form a connection.

## Technologies Used
- Python
- NetworkX
- NumPy
- scikit-learn

## How It Works
1. Build a social network graph
2. Generate features for pairs of users
3. Train a logistic regression model
4. Predict likely future friendships

## Files
- `link_prediction.py` – main Python program

## Installation
Install the required libraries:

```bash
pip install networkx numpy scikit-learn
