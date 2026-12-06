from ml_utils import train_model, predict_message

def main():
    model, accuracy, report, matrix, total = train_model()
    print("=" * 55)
    print("       INTELLIGENT SPAM MESSAGE DETECTION SYSTEM")
    print("=" * 55)
    print(f"Training dataset: {total} sample messages")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print("\nConfusion matrix (rows/columns: ham, spam):")
    print(matrix)
    print("\nType a message to check it. Type 'exit' to stop.")

    while True:
        message = input("\nEnter message: ").strip()
        if message.lower() == "exit":
            print("Thank you for using the Spam Message Detector!")
            break
        if not message:
            print("Please enter a message.")
            continue

        result = predict_message(model, message)
        if result == "spam":
            print("Prediction: SPAM - Be careful with this message.")
        else:
            print("Prediction: NOT SPAM - It looks like a normal message.")

if __name__ == "__main__":
    main()
