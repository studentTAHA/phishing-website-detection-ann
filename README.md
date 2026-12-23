This project detects phishing websites using an Artificial Neural Network (Multi-Layer Perceptron).

What the project does:
- Takes a website URL and predicts the chance that it is a phishing website
- Extracts 19 features from the domain name, such as length, hyphens, digits, entropy and suspicious words
- Gives live results through a simple Streamlit web app
- Shows which features affected each prediction
- Can check many URLs at once

Model details:
- Network layers: 19 inputs, hidden layers of 64, 32 and 16, and 1 output
- ReLU activation, Adam optimizer and early stopping
- Dataset: PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository)

Results on test data:
- Accuracy: 84.4%
- Precision: 92.0%
- Recall: 65.0%
- Better than Logistic Regression (83.3% accuracy)

Developed by Muhammad Taha Mohsin (24108222), BS Artificial Intelligence, 5th Semester, SZABIST Islamabad.
