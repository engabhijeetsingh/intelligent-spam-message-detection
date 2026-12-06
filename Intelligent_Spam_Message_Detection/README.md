# Intelligent Spam Message Detection System

**Course:** CSE276 – Artificial Intelligence Foundations  
**Language:** Python  
**Concepts:** Natural Language Processing (NLP), TF-IDF, Machine Learning, Naive Bayes

## 1. Project overview
This project classifies a text message into one of two categories:
- **Spam:** unwanted or suspicious promotional messages.
- **Not Spam (Ham):** ordinary messages.

It includes two ways to run the same trained model:
1. A terminal-based Python program (`main.py`).
2. A browser-based interface (`app.py`) built with Streamlit.

## 2. How it works
1. Messages and their labels are loaded from `data/messages.csv`.
2. `TfidfVectorizer` converts text into numerical features.
3. `MultinomialNB` learns patterns from the labelled examples.
4. A held-out test set is used to calculate a basic accuracy score.
5. The user enters a message and the model predicts `spam` or `ham`.

## 3. Project structure
```text
Intelligent_Spam_Message_Detection/
├── app.py
├── main.py
├── ml_utils.py
├── requirements.txt
├── README.md
├── PRESENTATION.md
└── data/
    └── messages.csv
```

## 4. Setup
Use Python 3.9 or newer. Open a terminal in this project folder.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## 5. Run the terminal version
```bash
python main.py
```
Type a message and press Enter. Type `exit` to close the program.

## 6. Run the Streamlit web interface
```bash
streamlit run app.py
```
A browser tab should open. Enter a message and select **Check Message**.

## 7. Example inputs
Spam-like example:
`Congratulations! You won a free prize. Claim now!`

Normal example:
`Hey, are we meeting in the library today?`

## 8. Important limitations
- The included CSV is a small sample dataset created for a quick classroom demonstration; it is not a large real-world SMS corpus.
- Test accuracy on a small dataset can change with the split and should not be presented as proof of real-world reliability.
- A message can be incorrectly classified. A “Not Spam” result does not guarantee that a link or sender is safe.
- A stronger version should be trained and evaluated on a larger, public, representative SMS spam dataset.

## 9. Main libraries
- **pandas:** reads and prepares the CSV dataset.
- **scikit-learn:** provides the TF-IDF vectorizer, Naive Bayes classifier, train/test split and evaluation metrics.
- **Streamlit:** creates the browser-based interface.
