import cv2
import mediapipe as mp
import csv
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import pyttsx3

# ✅ MAIN MENU
print("\n===============================")
print("  HAND GESTURE TO SPEECH APP")
print("===============================")
print("Choose an option:")
print("1. Collect Dataset")
print("2. Train Model")
print("3. Run Real-Time Gesture to Speech")
print("4. DIRECT USE (Skip dataset & training)")
print("===============================\n")

choice = int(input("Enter option number (1-4): "))

##############################################################
# ✅ OPTION 1 — DATASET COLLECTION
##############################################################

if choice == 1:
    print("\n✅ DATASET COLLECTION MODE\n")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1)
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    print("Labels:")
    print("0 = Hello")
    print("1 = Yes")
    print("2 = No")
    print("3 = Thank You")
    print("4 = A")
    print("5 = B")
    print("6 = C")
    print("7 = D")
    print("8 = E")

    gesture_name = input("Enter gesture label number: ")

    file = open("gesture_data.csv", "a", newline="")
    writer = csv.writer(file)

    print("\nCollecting data... Press 'q' to stop.\n")

    while True:
        success, img = cap.read()
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(imgRGB)

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                lm_list = []
                for lm in handLms.landmark:
                    lm_list.append(lm.x)
                    lm_list.append(lm.y)

                lm_list.append(gesture_name)
                writer.writerow(lm_list)

                mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

        cv2.putText(img, f"Label: {gesture_name}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

        cv2.imshow("Collecting Data", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    file.close()
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ DATA SAVED SUCCESSFULLY\n")


##############################################################
# ✅ OPTION 2 — TRAIN MODEL
##############################################################

elif choice == 2:
    print("\n✅ TRAINING MODEL...\n")

    df = pd.read_csv("gesture_data.csv")

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    print("✅ Model Accuracy:", model.score(X_test, y_test))

    pickle.dump(model, open("gesture_model.pkl", "wb"))
    print("✅ Model Saved as gesture_model.pkl\n")


##############################################################
# ✅ OPTION 3 or 4 — REAL-TIME GESTURE TO SPEECH
# ✅ OPTION 4 = DIRECT USE WITHOUT ANY DATA COLLECTION
##############################################################

elif choice == 3 or choice == 4:
    print("\n✅ REAL-TIME GESTURE TO SPEECH STARTED\n")
    print("Press 'q' to quit.\n")

    # ✅ Load trained model
    model = pickle.load(open("gesture_model.pkl", "rb"))

    engine = pyttsx3.init()

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1)
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    labels = {
        0: "Hello",
        1: "Yes",
        2: "No",
        3: "Thank You",
        4: "A",
        5: "B",
        6: "C",
        7: "D",
        8: "E"
    }

    while True:
        success, img = cap.read()
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(imgRGB)

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                lm_list = []
                for lm in handLms.landmark:
                    lm_list.append(lm.x)
                    lm_list.append(lm.y)

                pred = model.predict([lm_list])[0]
                text = labels[int(pred)]

                cv2.putText(img, text, (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                engine.say(text)
                engine.runAndWait()

                mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Gesture to Speech", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


else:
    print("❌ Invalid option!")
