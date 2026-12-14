# 📊 AI-Powered Meeting Intelligence System

An AI-powered application that analyzes meeting transcripts and converts conversations into structured, actionable insights. It extracts action items, identifies task owners and deadlines, maps employees, and generates consolidated reports.

## 🚀 Live Demo

[Click here to try the application](https://ai-powered-meeting-intelligence-system-exejm6nbujah7b4urjhkru.streamlit.app/)

## 🎯 Project Overview

In many organizations, important tasks, decisions, and deadlines are discussed during meetings. Manually tracking all this information can be time-consuming.

This project uses Generative AI to automatically analyze meeting transcripts and organize important information into structured reports, helping teams track their tasks and responsibilities.

## ✨ Key Features

- **Meeting Summarization:** Generates clear summaries of meeting discussions.
- **Action Item Extraction:** Identifies tasks from meeting conversations.
- **Employee Mapping:** Matches task owners with employee details.
- **Deadline Resolution:** Converts natural language deadlines into specific dates.
- **Priority & Urgency Analysis:** Helps identify task urgency.
- **Decision Identification:** Extracts important decisions made during meetings.
- **Risk & Dependency Detection:** Identifies potential risks and dependencies.
- **Report Generation:** Generates downloadable JSON and TXT reports.

## 🛠️ Technologies Used

- Python
- LangChain
- Groq LLM (GPT-OSS 120B)
- Pydantic
- Streamlit
- Pandas

## 📂 Project Structure

```text
AI-Powered-Meeting-Intelligence-System/
├── app.py
├── requirements.txt
├── .gitignore
├── data/
│   ├── incident_review.txt
│   ├── product_sync.txt
│   ├── sprint_planning.txt
│   └── people.json
└── outputs/
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Nagaraju681/AI-Powered-Meeting-Intelligence-System.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Powered-Meeting-Intelligence-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the Groq API Key

Create a `.env` file in the project folder:

```text
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual API key to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

## 📥 How to Use

1. Open the Streamlit application.
2. Upload three meeting transcript TXT files.
3. Upload the employee details JSON file.
4. Select the reference date.
5. Click **Process Meetings**.
6. View meeting summaries, action items, employee mapping, decisions, and risks.
7. Download the generated JSON and TXT reports.

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Building Generative AI applications.
- Working with LangChain and Groq LLMs.
- Structured output generation using Pydantic.
- Prompt engineering.
- Processing meeting transcripts.
- Deploying applications using Streamlit Community Cloud.

---

**Developed by:** Nagaraju

**GitHub:** [Nagaraju681](https://github.com/Nagaraju681)