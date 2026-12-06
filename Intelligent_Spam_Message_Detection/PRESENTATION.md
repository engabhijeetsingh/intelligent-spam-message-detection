# Presentation Preparation – Intelligent Spam Message Detection System

## Short presentation script (about 2–3 minutes)

Good morning everyone.

My project title is **Intelligent Spam Message Detection System**. I developed it using Python and machine learning.

The problem I am addressing is that people receive unwanted or suspicious messages, such as fake prize notifications, promotional messages and messages asking them to click unknown links. It can be difficult to identify every suspicious message manually.

The objective of my project is to classify a text message into two categories: **Spam** and **Not Spam**.

I used two main machine learning techniques. First, **TF-IDF**, which converts text into numerical features that a machine learning model can process. Second, **Multinomial Naive Bayes**, which learns patterns from labelled examples and predicts the category of a new message.

The project has two interfaces. The first is a terminal-based Python program. The second is a simple web interface made with Streamlit. A user enters a message, clicks the Check Message button, and sees the prediction.

For example, a message saying “Congratulations, you won a free prize. Claim now!” may be classified as spam. A normal message about meeting in the library may be classified as not spam.

This is an educational prototype trained on a small sample dataset. It demonstrates the basic machine learning workflow, and it can be improved by training it on a larger real-world dataset.

Thank you.

## Demonstration plan
1. Start the Streamlit app using `streamlit run app.py`.
2. Enter: `Congratulations! You won a free prize. Claim now!`
3. Click **Check Message** and show the result.
4. Enter: `Hey, are we meeting in the library today?`
5. Click **Check Message** and show the result.
6. Briefly explain TF-IDF and Naive Bayes.

## Viva questions and answers

**1. What is Artificial Intelligence?**  
Artificial Intelligence is the field of creating systems that perform tasks that normally require human intelligence.

**2. What is Machine Learning?**  
Machine Learning allows a computer to learn patterns from data and use them to make predictions.

**3. What is NLP?**  
Natural Language Processing is a field of AI that helps computers process and understand human language.

**4. What is spam?**  
Spam is an unwanted or unsolicited message, often promotional or misleading.

**5. What is ham?**  
Ham is the label commonly used for a legitimate, non-spam message.

**6. What is TF-IDF?**  
TF-IDF stands for Term Frequency–Inverse Document Frequency. It gives numerical importance to words based on how often they appear in a message and how common they are across the dataset.

**7. What is Naive Bayes?**  
Naive Bayes is a probabilistic classification algorithm based on Bayes’ theorem. It makes a simplifying assumption that features are conditionally independent given the class.

**8. Why did you use Multinomial Naive Bayes?**  
It is a simple and fast algorithm that is commonly used for text classification with word-based features.

**9. What is training data?**  
Training data is the labelled data used by the model to learn patterns.

**10. What is testing data?**  
Testing data is separate data used to check how the trained model performs on examples it did not train on.

**11. What is classification?**  
Classification is the task of assigning an input to one of a set of categories.

**12. What is accuracy?**  
Accuracy is the proportion of correct predictions out of all predictions.

**13. What is a confusion matrix?**  
A confusion matrix shows correct and incorrect predictions for each class.

**14. Can the model make mistakes?**  
Yes. It may classify a message incorrectly, especially because this project uses a small sample dataset.

**15. How can you improve this project?**  
Use a larger real-world dataset, clean the text, compare multiple algorithms, evaluate precision and recall, and test on unseen messages.

## Important points to remember
- Input: a text message.
- Output: Spam or Not Spam.
- Language: Python.
- Text feature method: TF-IDF.
- Algorithm: Multinomial Naive Bayes.
- Interface: Streamlit.
- Dataset: `data/messages.csv`.
- Limitation: small educational dataset; predictions are not guaranteed to be correct.
