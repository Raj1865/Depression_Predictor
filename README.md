<div align="center">

# 🧠 Mental Health Support Chatbot
### AI-Powered Depression Detection using DistilBERT

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?style=for-the-badge&logo=streamlit)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?style=for-the-badge)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-97.77%25-brightgreen?style=for-the-badge)

> ⚠️ **Disclaimer:** This application is intended for **educational and research purposes only**. It is **not** a substitute for professional medical advice, diagnosis, or treatment.

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [How It Works](#-how-it-works)
- [Prediction Pipeline](#-prediction-pipeline)
- [User Flow](#-user-flow)
- [Model Performance](#-model-performance)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Installation & Setup](#-installation--setup)
- [Running the App](#-running-the-app)
- [Response Logic](#-response-logic)
- [Crisis Resources](#-crisis-resources)
- [Future Improvements](#-future-improvements)

---

## 🌐 Overview

This project is a **web-based mental health support chatbot** that uses a fine-tuned **DistilBERT** transformer model to classify user-submitted text as either indicating depression or not — and generates empathetic, supportive responses accordingly.

| Feature | Details |
|---|---|
| 🤖 Model | Fine-tuned DistilBERT (distilbert-base-uncased) |
| 🎯 Task | Binary Text Classification |
| 📊 Classes | `Not Depressed` / `Depressed` |
| 💬 Interface | Interactive Streamlit chat UI |
| 📈 Test Accuracy | **97.77%** |

---

## 🏛️ System Architecture

The high-level system is composed of three layers: the **Frontend (UI)**, the **Inference Engine**, and the **Pre-trained Model**.

```mermaid
graph TB
    subgraph USER["👤 User Layer"]
        U[User / Browser]
    end

    subgraph APP["🖥️ Streamlit Application (app.py)"]
        direction TB
        UI[Chat Interface]
        SB[Sidebar - Crisis Resources & Model Info]
        CH[Session State - Chat History]
        EXP[Expandable Analysis Panel]
    end

    subgraph INFERENCE["⚙️ Inference Engine"]
        direction TB
        TOK[DistilBertTokenizer\nTokenize & Pad to 150 tokens]
        MDL[TFDistilBertForSequenceClassification\nFine-tuned on depression dataset]
        SOFT[Softmax Layer\nProbability Computation]
    end

    subgraph STORAGE["💾 Model Storage"]
        MS[saved_model_distilbert/\nconfig.json\nspecial_tokens_map.json\nmodel weights]
    end

    subgraph OUTPUT["📤 Response Generator"]
        RC[Response Composer\nBased on Prediction + Confidence]
    end

    U -->|"Submits message"| UI
    UI --> TOK
    TOK --> MDL
    MS -->|"Loaded at startup\n(@st.cache_resource)"| MDL
    MDL --> SOFT
    SOFT -->|"prediction + confidence + probs"| RC
    RC -->|"Empathetic response"| UI
    UI --> CH
    UI --> EXP
    SB -.->|"Always visible"| U
```

---

## ⚙️ How It Works

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Tok as Tokenizer
    participant Model as DistilBERT Model
    participant Resp as Response Generator

    User->>UI: Types a message
    UI->>Tok: Raw text string
    Tok->>Tok: Tokenize, truncate/pad to 150 tokens
    Tok->>Model: Input IDs + Attention Mask (TF Tensors)
    Model->>Model: Forward pass through DistilBERT layers
    Model->>Model: Apply Softmax to logits
    Model->>Resp: prediction (0 or 1), confidence %, probs[0..1]
    Resp->>UI: Empathetic response message
    UI->>User: Displays response + optional probability breakdown
```

---

## 🔄 Prediction Pipeline

```mermaid
flowchart LR
    A([📝 User Input\nRaw Text]) --> B[Tokenization\nDistilBertTokenizer]
    B --> C[Encoding\nInput IDs +\nAttention Mask]
    C --> D[DistilBERT\nTransformer\n6 layers]
    D --> E[Classification Head\nLinear layer]
    E --> F[Softmax\nLogits → Probabilities]
    F --> G{Prediction}
    G -->|Label = 1| H["😔 Depressed\n+ Confidence %"]
    G -->|Label = 0| I["😊 Not Depressed\n+ Confidence %"]
    H --> J[Response Composer]
    I --> J
    J --> K([💬 Chatbot Response\nDisplayed to User])

    style A fill:#e3f2fd,stroke:#1565c0
    style K fill:#e8f5e9,stroke:#2e7d32
    style H fill:#fce4ec,stroke:#c62828
    style I fill:#e8f5e9,stroke:#2e7d32
    style D fill:#fff3e0,stroke:#e65100
```

---

## 🧭 User Flow

```mermaid
flowchart TD
    START([🚀 App Launch]) --> LOAD[Load DistilBERT Model\n& Tokenizer into cache]
    LOAD --> WELCOME[Display Welcome Message\nin Chat]
    WELCOME --> INPUT{User Types\na Message?}
    INPUT -->|No| WAIT[Waiting for input...]
    WAIT --> INPUT
    INPUT -->|Yes| CLASSIFY[Run predict_depression]
    CLASSIFY --> CONF{Confidence\nLevel}

    CONF --> DEP_HIGH["😔 Depressed\nConfidence > 75%\n→ Strong supportive response\n+ Professional help suggestions"]
    CONF --> DEP_LOW["😔 Depressed\nConfidence ≤ 75%\n→ Gentle check-in response"]
    CONF --> NDEP_HIGH["😊 Not Depressed\nConfidence > 75%\n→ Positive reinforcement"]
    CONF --> NDEP_LOW["😊 Not Depressed\nConfidence ≤ 75%\n→ Open-ended empathetic reply"]

    DEP_HIGH --> SHOW[Show Response\n+ Probability Breakdown]
    DEP_LOW --> SHOW
    NDEP_HIGH --> SHOW
    NDEP_LOW --> SHOW

    SHOW --> HISTORY[Append to\nSession State History]
    HISTORY --> RESET{User Clicks\n'New Conversation'?}
    RESET -->|Yes| WELCOME
    RESET -->|No| INPUT

    style START fill:#4a90d9,color:#fff
    style DEP_HIGH fill:#ef9a9a,stroke:#b71c1c
    style DEP_LOW fill:#ffcc80,stroke:#e65100
    style NDEP_HIGH fill:#a5d6a7,stroke:#1b5e20
    style NDEP_LOW fill:#c8e6c9,stroke:#2e7d32
```

---

## 📊 Model Performance

The DistilBERT model was fine-tuned on `combined_depression_dataset.csv` and evaluated on a held-out test set of **1,884 samples**.

### Results at a Glance

| Metric | Not Depressed | Depressed | Overall |
|---|---|---|---|
| **Precision** | 0.97 | 0.99 | 0.98 |
| **Recall** | 0.99 | 0.97 | 0.98 |
| **F1-Score** | 0.98 | 0.98 | 0.98 |
| **Support** | 941 | 943 | 1884 |
| **Accuracy** | — | — | **97.77%** |

### Confusion Matrix (Conceptual)

```mermaid
quadrantChart
    title Model Classification Performance
    x-axis "Predicted: Not Depressed" --> "Predicted: Depressed"
    y-axis "Actual: Depressed" --> "Actual: Not Depressed"
    quadrant-1 True Positive (Depressed correctly identified)
    quadrant-2 True Negative (Not Depressed correctly identified)
    quadrant-3 False Negative (Missed depression)
    quadrant-4 False Positive (False alarm)
    TP: [0.85, 0.85]
    TN: [0.15, 0.15]
    FN: [0.15, 0.85]
    FP: [0.85, 0.15]
```

---

## 📁 Project Structure

```
depression-detection-chatbot-main/
│
├── 📄 app.py                          # Main Streamlit application
│
├── 📊 combined_depression_dataset.csv # Training dataset
│
├── 🤖 saved_model_distilbert/         # Fine-tuned DistilBERT model
│   ├── config.json                    # Model configuration
│   ├── special_tokens_map.json        # Tokenizer special tokens
│   └── ...                            # Model weights & vocab
│
├── 📈 training_plot_distilbert.png    # Training accuracy/loss curves
├── 📋 Results.txt                     # Model evaluation results
├── 📦 requirements.txt                # Python dependencies
└── 📘 README.md                       # Project documentation
```

---

## 🛠️ Tech Stack

```mermaid
graph LR
    subgraph Frontend
        ST[Streamlit\nWeb UI + Chat Interface]
    end

    subgraph ML["Machine Learning"]
        TF[TensorFlow\nModel Inference]
        HF[HuggingFace Transformers\nDistilBERT Architecture]
        DB[(DistilBERT\nfine-tuned weights)]
    end

    subgraph Data["Data Processing"]
        PD[Pandas\nDataset Handling]
        NP[NumPy\nArray Operations]
    end

    ST --> TF
    TF --> HF
    HF --> DB
    PD --> DB
    NP --> TF
```

| Technology | Role |
|---|---|
| 🐍 **Python 3.8+** | Core programming language |
| 🖥️ **Streamlit** | Web interface & chat UI |
| 🔥 **TensorFlow** | Deep learning framework for model inference |
| 🤗 **HuggingFace Transformers** | DistilBERT model & tokenizer |
| 🐼 **Pandas** | Dataset loading & preprocessing |
| 🔢 **NumPy** | Numerical computations |

---

## 💻 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- ~500MB disk space (for model weights)

### Step-by-step

```bash
# 1. Clone the repository
git clone https://github.com/Vedansh-Gupta-VG/Depression-Detection-Chatbot.git
cd Depression-Detection-Chatbot

# 2. Create a virtual environment
python -m venv venv

# 3. Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

> 💡 **Tip:** Using a virtual environment prevents dependency conflicts with other Python projects.

---

## ▶️ Running the App

```bash
streamlit run app.py
```

Then open your browser at:
```
http://localhost:8501
```

The app will load the DistilBERT model on first launch (this may take a few seconds). Subsequent interactions are fast thanks to `@st.cache_resource`.

---

## 💬 Response Logic

The chatbot generates responses based on both the **prediction label** and the **confidence score**:

```mermaid
flowchart TD
    P{Prediction}
    P -->|Depressed| D
    P -->|Not Depressed| N

    subgraph D["😔 Depressed Responses"]
        D1["Confidence > 75%\n→ Strong empathetic response\n+ 4 actionable suggestions\n+ Encouragement to talk more"]
        D2["Confidence ≤ 75%\n→ Gentle check-in\n+ Prompt to share more"]
    end

    subgraph N["😊 Not Depressed Responses"]
        N1["Confidence > 75%\n→ Positive reinforcement\n+ Keep up the good work"]
        N2["Confidence ≤ 75%\n→ Open-ended empathetic reply\n+ Invite to share more"]
    end
```

---

## 🆘 Crisis Resources

The sidebar of the app always displays the following crisis resources:

| Resource | Contact |
|---|---|
| 📞 National Suicide Prevention Lifeline | **988** |
| 💬 Crisis Text Line | Text **HOME** to **741741** |
| 🌍 International Crisis Centres | [iasp.info](https://www.iasp.info/resources/Crisis_Centres/) |

---

## 🔮 Future Improvements

- [ ] **Multi-class emotional classification** (anxiety, sadness, anger, etc.)
- [ ] **Sentiment tracking** across conversation history
- [ ] **Fine-tuning on larger mental health datasets**
- [ ] **Cloud deployment** (AWS / GCP / Hugging Face Spaces)
- [ ] **Voice input** integration
- [ ] **Improved response personalization** using conversation context
- [ ] **Multilingual support**
- [ ] **User progress dashboard** for longitudinal mood tracking

---

## ⚠️ Ethical Considerations

This chatbot:

- 🚫 Does **not** provide medical diagnosis
- 🚫 Is **not** a licensed therapist or mental health professional
- 🚫 Should **not** replace professional mental health care
- ✅ Is intended for **research and educational use only**

**If someone is experiencing severe distress, they should immediately contact a licensed mental health professional or a crisis helpline.**

---

## 👨‍💻 Author

Developed as an AI-powered mental health support research project focused on **responsible NLP applications**.

---

<div align="center">

Made with ❤️ for responsible AI in mental health

</div>