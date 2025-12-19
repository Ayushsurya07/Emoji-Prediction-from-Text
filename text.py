import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Training data
data = {
    "text": [
        "I am very happy today",
        "This is awesome",
        "I love this",
        "I feel sad",
        "This is terrible",
        "I am very angry",
        "I hate this",
        "I am feeling okay",
        "Nothing special today"
    ],
    "emoji": [
        "😊", "😊", "😊",
        "😢", "😢",
        "😡", "😡",
        "😐", "😐"
    ]
}

df = pd.DataFrame(data)

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["emoji"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Function to predict emoji
def predict_emoji(sentence):
    vector = vectorizer.transform([sentence])
    prediction = model.predict(vector)
    return prediction[0]

# Test
while True:
    user_input = input("\nEnter a sentence (or type 'exit'): ")
    if user_input.lower() == "exit":
        break
    print("Predicted Emoji:", predict_emoji(user_input))
