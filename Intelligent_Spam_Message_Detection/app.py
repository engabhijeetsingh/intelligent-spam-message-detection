import streamlit as st
from ml_utils import train_model, predict_message, load_data

st.set_page_config(page_title="Spam Message Detector", page_icon="🛡️", layout="centered")

@st.cache_resource
def get_trained_model():
    return train_model()

model, accuracy, report, matrix, total = get_trained_model()
data = load_data()

st.title("🛡️ Intelligent Spam Message Detection")
st.write("Enter a text message below. The machine learning model will classify it as **Spam** or **Not Spam**.")
st.caption("CSE276 · Artificial Intelligence Foundations · Python + Machine Learning")

c1, c2, c3 = st.columns(3)
c1.metric("Training examples", total)
c2.metric("Test accuracy", f"{accuracy * 100:.1f}%")
c3.metric("Model", "Naive Bayes")

st.divider()
message = st.text_area(
    "Enter your message",
    placeholder="Example: Congratulations! You won a free prize. Claim now!",
    height=130
)

if st.button("Check Message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please type a message first.")
    else:
        prediction = predict_message(model, message.strip())
        if prediction == "spam":
            st.error("🚨 Prediction: SPAM")
            st.write("This message contains patterns the model has learned from spam examples. Avoid clicking unknown links or sharing personal information.")
        else:
            st.success("✅ Prediction: NOT SPAM")
            st.write("The model classifies this as a normal message.")
        st.caption("This is a classroom demonstration, not a guarantee that a message is safe.")

with st.expander("How does the system work?"):
    st.markdown("""
    1. **Input:** The user enters a text message.
    2. **TF-IDF:** Text is converted into numerical features.
    3. **Naive Bayes:** The classifier uses learned word patterns.
    4. **Output:** The message is labelled Spam or Not Spam.
    """)

with st.expander("View sample dataset"):
    st.dataframe(data, use_container_width=True)
    st.caption("The included dataset is a small educational sample. Real-world performance needs a larger, representative dataset.")
