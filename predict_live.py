import cv2
import numpy as np
import tensorflow as tf
import random
import time

# Load trained model
model = tf.keras.models.load_model("model/rps_model.h5")

labels = ["paper", "rock", "scissors"]
score_user = 0
score_ai = 0

# Start webcam
cap = cv2.VideoCapture(0)

print("Press SPACE to play. Press ESC to quit.")

winner = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Box coordinates for hand region
    x1, y1, x2, y2 = 100, 100, 324, 324
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Scoreboard
    cv2.putText(frame, f"You: {score_user}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"AI: {score_ai}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Instructions
    cv2.putText(frame, "Place hand in box & Press SPACE", (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Show winner if game ends
    if winner != "":
        cv2.putText(frame, f"{winner} Wins the Match!", (50, 420),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

    cv2.imshow("Rock Paper Scissors - AI", frame)
    key = cv2.waitKey(1)

    if key == 27:  # ESC to exit
        break

    elif key == 32:  # SPACE to play
        if score_user < 5 and score_ai < 5:
            roi = frame[y1:y2, x1:x2]
            img = cv2.resize(roi, (224, 224))
            img = img / 255.0
            img = np.expand_dims(img, axis=0)

            prediction = model.predict(img)
            user_move = labels[np.argmax(prediction)]
            ai_move = random.choice(labels)

            win_map = {
                "rock": "scissors",
                "scissors": "paper",
                "paper": "rock"
            }

            if user_move == ai_move:
                result = "Draw 🤝"
            elif win_map[user_move] == ai_move:
                result = "You Win! 🎉"
                score_user += 1
            else:
                result = "AI Wins! 💻"
                score_ai += 1

            print(f"\n🙋 You: {user_move.upper()}  🤖 AI: {ai_move.upper()}")
            print(f"👉 {result}\n")

        # Check for match winner
        if score_user == 5:
            winner = "You 🎉"
            print("🏆 You win the match!\n")
            cv2.putText(frame, f"{winner} Wins the Match!", (50, 420),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
            cv2.imshow("Rock Paper Scissors - AI", frame)
            cv2.waitKey(3000)
            score_user = 0
            score_ai = 0
            winner = ""

        elif score_ai == 5:
            winner = "AI 🤖"
            print("💻 AI wins the match!\n")
            cv2.putText(frame, f"{winner} Wins the Match!", (50, 420),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
            cv2.imshow("Rock Paper Scissors - AI", frame)
            cv2.waitKey(3000)
            score_user = 0
            score_ai = 0
            winner = ""

cap.release()
cv2.destroyAllWindows()


