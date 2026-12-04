**# SignSpeak AI 🤟**



**\*\*Real-Time Hand Gesture Recognition and Speech Conversion\*\***



**SignSpeak AI is a Python-based application that recognises hand gestures using a webcam, converts recognised gestures into letters, builds sentences and speaks the complete sentence using Text-to-Speech.**



**## ✨ Features**



**- Real-time hand detection**

**- Static hand gesture recognition**

**- Letter prediction using a custom K-Nearest Neighbours (KNN) model**

**- Prediction stabilisation**

**- Match score display**

**- Sentence building**

**- Space, Backspace and Clear controls**

**- Text-to-Speech output**



**## 🛠️ Technologies Used**



**- Python**

**- OpenCV**

**- MediaPipe**

**- NumPy**

**- Pyttsx3**



**## ⚙️ How It Works**



**1. The webcam captures hand movements.**

**2. MediaPipe detects hand landmarks.**

**3. Landmark coordinates are processed into numerical features.**

**4. The trained KNN model predicts the corresponding letter.**

**5. Recognised letters are combined into sentences.**

**6. Text-to-Speech converts the sentence into audio.**



**## 🚀 Installation and Setup**



**Clone the repository:**



**```bash**

**git clone https://github.com/harshithameenakshi8-droid/SignSpeak-AI.git**

**```**



**Move into the project folder:**



**```bash**

**cd SignSpeak-AI**

**```**



**Create a virtual environment:**



**```bash**

**python -m venv .venv**

**```**



**Activate it on Windows:**



**```powershell**

**.venv\\Scripts\\activate**

**```**



**Install the required libraries:**



**```bash**

**pip install opencv-contrib-python mediapipe numpy pyttsx3**

**```**



**Run the application:**



**```bash**

**python app.py**

**```**



**## ⌨️ Keyboard Controls**



**| Key | Function |**

**|---|---|**

**| A | Add recognised letter |**

**| Space | Add space |**

**| Backspace | Delete last character |**

**| C | Clear sentence |**

**| T | Speak complete sentence |**

**| Q | Quit application |**



**## 📌 Project Status**



**The current version supports static hand gesture recognition and sentence-level speech output.**



**Movement-based recognition for gestures such as J and Z is planned for future improvements.**



**## 👩‍💻 Author**



**\*\*Harshitha Meenakshi\*\***



**B.Tech – Artificial Intelligence and Machine Learning**



**GitHub: \[harshithameenakshi8-droid](https://github.com/harshithameenakshi8-droid)**



**---**



**\*SignSpeak AI – Turning Hand Gestures into Speech.\***

