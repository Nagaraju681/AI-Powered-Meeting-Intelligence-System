
import os
import json
import re
from datetime import date, datetime, timedelta
from typing import Optional, List, Literal

import streamlit as st
import pandas as pd

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Meeting Intelligence System",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI-Powered Meeting Intelligence System")

st.caption(
    "Analyze meeting transcripts, extract action items, "
    "map employees and generate consolidated reports."
)


# ==================================================
# 2. API CONFIGURATION
# ==================================================

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    try:
        API_KEY = st.secrets["GROQ_API_KEY"]
    except Exception:
        API_KEY = None


# ==================================================
# 3. PYDANTIC SCHEMAS
# ==================================================

class ActionItem(BaseModel):

    task: str

    owner: Optional[str] = None

    deadline: Optional[str] = None

    priority: Literal[
        "High", "Medium", "Low"
    ] = "Medium"

    timestamp: Optional[str] = None

    evidence: Optional[str] = None

    assignment_status: Literal[
        "Confirmed", "Tentative", "Unassigned"
    ] = "Unassigned"


class MeetingAnalysis(BaseModel):

    # FIX: Meeting title can be null
    meeting_title: Optional[str] = None

    summary: str

    action_items: List[ActionItem] = Field(
        default_factory=list
    )

    decisions: List[str] = Field(
        default_factory=list
    )

    risks: List[str] = Field(
        default_factory=list
    )

    dependencies: List[str] = Field(
        default_factory=list
    )

    open_questions: List[str] = Field(
        default_factory=list
    )


# ==================================================
# 4. MEETING ANALYSIS PROMPT
# ==================================================

meeting_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are an expert Meeting Intelligence Assistant.

        Analyze the complete meeting transcript carefully.

        Extract the following information:

        1. Meeting title
        2. Meeting summary
        3. Action items
        4. Decisions
        5. Risks
        6. Dependencies
        7. Open questions

        MEETING TITLE:
        - Identify the meeting title from the transcript.
        - If no title is available, return null.
        - Never invent a title.

        ACTION ITEM EXTRACTION:

        For every action item extract:

        - task: Clear task description.
        - owner: Employee name or first name if explicitly
          assigned in the transcript.
        - deadline: Original deadline exactly as mentioned.
        - priority: High, Medium or Low.
        - timestamp: Timestamp when the task was discussed,
          if available.
        - evidence: Exact supporting sentence from transcript.

        ASSIGNMENT STATUS:

        Confirmed:
        Explicitly assigned task.

        Tentative:
        Proposed or conditional assignment.

        Unassigned:
        No employee assigned.

        IMPORTANT RULES:

        - Never invent information.
        - Never invent employee names.
        - Never invent deadlines.
        - Preserve original deadlines.
        - Do not invent timestamps.
        - Evidence must come directly from transcript.
        - If information is missing, return null or empty lists.
        - Do not confuse people mentioned in discussion with
          people assigned a task.
        - Do not duplicate action items.
        - Extract all relevant action items.
        - Return a concise but complete meeting summary.
        """
    ),

    (
        "human",
        """
        Analyze this meeting transcript:

        {transcript}
        """
    )

])


# ==================================================
# 5. TEXT PREPROCESSING
# ==================================================

def preprocess_text(text):

    text = text.strip()

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    return text


# ==================================================
# 6. EMPLOYEE MAPPING
# ==================================================

def create_employee_lookup(people_data):

    lookup = {}

    for full_name, details in people_data.items():

        first_name = full_name.split()[0].lower()

        employee = {
            "full_name": full_name,
            "email": details.get("email"),
            "role": details.get("role")
        }

        if first_name in lookup:

            raise ValueError(
                f"Duplicate employee first name: {first_name}. "
                "Use unambiguous employee names."
            )

        lookup[first_name] = employee

        lookup[full_name.lower()] = employee

    return lookup


def map_employees(action_items, employee_lookup):

    for item in action_items:

        owner = item["owner"]

        if not owner:

            item["employee_name"] = None
            item["email"] = None
            item["role"] = None

            item["mapping_status"] = "Unassigned"

            continue

        employee = employee_lookup.get(
            owner.strip().lower()
        )

        if employee:

            item["employee_name"] = employee["full_name"]

            item["email"] = employee["email"]

            item["role"] = employee["role"]

            item["mapping_status"] = "Matched"

        else:

            item["employee_name"] = None

            item["email"] = None

            item["role"] = None

            item["mapping_status"] = "Needs Review"

    return action_items


# ==================================================
# 7. DEADLINE RESOLUTION
# ==================================================

def resolve_deadline(deadline, reference_date):

    if not deadline:
        return None

    text = deadline.lower().strip()

    text = re.sub(
        r"\s+(eod|end of day|morning|afternoon|evening)$",
        "",
        text
    )

    if text == "today":

        return reference_date

    if text == "tomorrow":

        return reference_date + timedelta(days=1)

    if text == "next week":

        return reference_date + timedelta(days=7)

    if text in ["in two weeks", "two weeks"]:

        return reference_date + timedelta(days=14)

    if text == "end of week":

        days = (
            4 - reference_date.weekday()
        ) % 7

        return reference_date + timedelta(days=days)

    weekdays = {
        "monday": 0,
        "tuesday": 1,
        "wednesday": 2,
        "thursday": 3,
        "friday": 4,
        "saturday": 5,
        "sunday": 6
    }

    for day_name, day_number in weekdays.items():

        if text == day_name:

            days = (
                day_number - reference_date.weekday()
            ) % 7

            return reference_date + timedelta(days=days)

        if text == f"next {day_name}":

            days = (
                day_number - reference_date.weekday()
            ) % 7

            if days == 0:
                days = 7

            return reference_date + timedelta(days=days)

    formats = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%B %d, %Y",
        "%b %d, %Y"
    ]

    for fmt in formats:

        try:

            return datetime.strptime(
                text, fmt
            ).date()

        except ValueError:

            continue

    match = re.fullmatch(
        r"(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?",
        text
    )

    if match:

        day = int(match.group(1))

        try:

            candidate = reference_date.replace(
                day=day
            )

            if candidate < reference_date:

                year = reference_date.year + (
                    1 if reference_date.month == 12 else 0
                )

                month = (
                    1 if reference_date.month == 12
                    else reference_date.month
                )

                candidate = date(
                    year, month, day
                )

            return candidate

        except ValueError:

            return None

    # Unsupported deadline expressions remain unresolved.
    return None


# ==================================================
# 8. PRIORITY AND URGENCY CLASSIFICATION
# ==================================================

def classify_urgency(item, reference_date):

    deadline = item["resolved_deadline"]

    priority = item["priority"]

    if deadline is None:

        return "Deadline Not Specified"

    days_left = (
        deadline - reference_date
    ).days

    if days_left < 0:

        return "Overdue"

    elif days_left <= 2 and priority == "High":

        return "Critical"

    elif days_left <= 2:

        return "Urgent"

    elif priority == "High":

        return "High Priority"

    else:

        return "Normal"


# ==================================================
# 9. HUMAN-READABLE REPORT
# ==================================================

def generate_text_report(report):

    lines = [

        "AI-POWERED MEETING INTELLIGENCE REPORT",

        "=" * 60,

        f"Reference Date: {report['reference_date']}",

        f"Total Meetings: {report['total_meetings']}",

        f"Total Action Items: {report['total_action_items']}",

        ""
    ]

    for meeting_name, meeting in report["meetings"].items():

        lines.extend([

            "=" * 60,

            f"MEETING: {meeting_name}",

            "=" * 60,

            "",

            "SUMMARY:",

            meeting["summary"],

            "",

            "ACTION ITEMS:"

        ])

        for item in meeting["action_items"]:

            lines.append(
                f"- Task: {item['task']}"
            )

            lines.append(
                f"  Owner: {item['employee_name'] or 'Unassigned'}"
            )

            lines.append(
                f"  Original Deadline: {item['deadline']}"
            )

            lines.append(
                f"  Resolved Deadline: {item['resolved_deadline']}"
            )

            lines.append(
                f"  Priority: {item['priority']}"
            )

            lines.append(
                f"  Urgency: {item['urgency']}"
            )

            lines.append(
                f"  Assignment Status: {item['assignment_status']}"
            )

            lines.append(
                f"  Mapping Status: {item['mapping_status']}"
            )

            lines.append(
                f"  Timestamp: {item['timestamp']}"
            )

            lines.append(
                f"  Evidence: {item['evidence']}"
            )

        for category in [

            "decisions",
            "risks",
            "dependencies",
            "open_questions"

        ]:

            lines.append("")

            lines.append(category.upper() + ":")

            values = meeting[category]

            if values:

                lines.extend([
                    f"- {value}" for value in values
                ])

            else:

                lines.append("- None")

    return "\n".join(lines)


# ==================================================
# 10. STREAMLIT INPUT SECTION
# ==================================================

st.header("📁 Input Files")

uploaded_transcripts = st.file_uploader(

    "Upload Meeting Transcripts (.txt)",

    type=["txt"],

    accept_multiple_files=True

)

uploaded_people = st.file_uploader(

    "Upload Employee Directory (people.json)",

    type=["json"]

)

reference_date = st.date_input(

    "Select Reference Date",

    value=date.today()

)


# ==================================================
# 11. PROCESS MEETINGS
# ==================================================

if st.button(

    "🚀 Process Meetings",

    type="primary",

    use_container_width=True

):

    if not API_KEY:

        st.error(
            "Groq API key not found. "
            "Add GROQ_API_KEY to your .env file."
        )

        st.stop()

    if not uploaded_transcripts:

        st.error(
            "Please upload meeting transcript files."
        )

        st.stop()

    if not uploaded_people:

        st.error(
            "Please upload people.json."
        )

        st.stop()

    if len(uploaded_transcripts) != 3:

        st.error(
            "Please upload all three meeting transcripts."
        )

        st.stop()

    try:

        # LOAD EMPLOYEE DIRECTORY

        people_data = json.load(
            uploaded_people
        )

        if not isinstance(people_data, dict) or not people_data:

            raise ValueError(
                "people.json must contain a non-empty employee dictionary."
            )

        employee_lookup = create_employee_lookup(
            people_data
        )

        # INITIALIZE GROQ

        model = ChatGroq(

            model="openai/gpt-oss-120b",

            api_key=API_KEY,

            temperature=0.3

        )

        meeting_chain = (

            meeting_prompt |

            model.with_structured_output(
                MeetingAnalysis
            )

        )

        meeting_results = {}

        all_action_items = []

        progress = st.progress(0)

        status = st.empty()

        # PROCESS EACH TRANSCRIPT

        for index, uploaded_file in enumerate(
            uploaded_transcripts
        ):

            meeting_name = os.path.splitext(
                uploaded_file.name
            )[0]

            status.info(
                f"Analyzing meeting: {meeting_name}"
            )

            transcript = uploaded_file.getvalue().decode(
                "utf-8-sig"
            )

            transcript = preprocess_text(
                transcript
            )

            if not transcript:

                raise ValueError(
                    f"{uploaded_file.name} is empty."
                )

            result = meeting_chain.invoke({

                "transcript": transcript

            })

            # FIX: USE FILENAME IF TITLE IS NULL

            if not result.meeting_title:

                result.meeting_title = (
                    meeting_name.replace(
                        "_", " "
                    ).title()
                )

            # VALIDATE STRUCTURED OUTPUT

            result = MeetingAnalysis.model_validate(
                result.model_dump()
            )

            meeting_results[meeting_name] = result

            for action in result.action_items:

                item = {

                    "meeting": meeting_name,

                    **action.model_dump()

                }

                all_action_items.append(item)

            progress.progress(
                (index + 1) / len(uploaded_transcripts)
            )

        # EMPLOYEE MAPPING

        all_action_items = map_employees(

            all_action_items,

            employee_lookup

        )

        # DEADLINE RESOLUTION AND URGENCY

        for item in all_action_items:

            resolved = resolve_deadline(

                item["deadline"],

                reference_date

            )

            item["resolved_deadline"] = resolved

            item["urgency"] = classify_urgency(

                item,

                reference_date

            )

        # CONSOLIDATED INSIGHTS

        consolidated_insights = {

            "decisions": [],

            "risks": [],

            "dependencies": [],

            "open_questions": []

        }

        for meeting_name, result in meeting_results.items():

            for category in consolidated_insights:

                for detail in getattr(
                    result, category
                ):

                    consolidated_insights[
                        category
                    ].append({

                        "meeting": meeting_name,

                        "details": detail

                    })

        # MEETING-WISE REPORT

        meetings_report = {}

        for meeting_name, result in meeting_results.items():

            meeting_actions = [

                item

                for item in all_action_items

                if item["meeting"] == meeting_name

            ]

            meetings_report[meeting_name] = {

                "meeting_title": result.meeting_title,

                "summary": result.summary,

                "action_items": meeting_actions,

                "decisions": result.decisions,

                "risks": result.risks,

                "dependencies": result.dependencies,

                "open_questions": result.open_questions

            }

        # FINAL CONSOLIDATED REPORT

        final_report = {

            "reference_date": str(reference_date),

            "total_meetings": len(meeting_results),

            "total_action_items": len(all_action_items),

            "action_items": all_action_items,

            "meeting_insights": consolidated_insights,

            "meetings": meetings_report

        }

        # JSON REPORT

        json_report = json.dumps(

            final_report,

            indent=4,

            ensure_ascii=False,

            default=str

        )

        # TEXT REPORT

        text_report = generate_text_report(
            final_report
        )

        # SAVE SESSION RESULTS

        st.session_state["final_report"] = final_report

        st.session_state["json_report"] = json_report

        st.session_state["text_report"] = text_report

        status.success(
            "All meetings processed successfully!"
        )

    except Exception as e:

        st.error(
            f"Processing failed: {str(e)}"
        )

        st.exception(e)


# ==================================================
# 12. DISPLAY RESULTS
# ==================================================

if "final_report" in st.session_state:

    report = st.session_state["final_report"]

    st.divider()

    st.header("📈 Meeting Analysis Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(

        "Total Meetings",

        report["total_meetings"]

    )

    col2.metric(

        "Total Action Items",

        report["total_action_items"]

    )

    col3.metric(

        "Matched Employees",

        sum(

            item["mapping_status"] == "Matched"

            for item in report["action_items"]

        )

    )

    # RESULTS TABS

    tab1, tab2, tab3 = st.tabs([

        "📋 Meeting Summary",

        "✅ Action Items",

        "⚠️ Decisions & Risks"

    ])

    # TAB 1: MEETING SUMMARY

    with tab1:

        for meeting_name, meeting in report["meetings"].items():

            with st.expander(

                meeting_name,

                expanded=True

            ):

                st.subheader(
                    meeting["meeting_title"]
                )

                st.write(
                    meeting["summary"]
                )

    # TAB 2: ACTION ITEMS

    with tab2:

        action_items = report["action_items"]

        if action_items:

            df = pd.DataFrame(action_items)

            st.dataframe(

                df,

                use_container_width=True,

                hide_index=True

            )

            st.subheader(
                "Priority Distribution"
            )

            priority_counts = (
                df["priority"].value_counts()
            )

            st.bar_chart(
                priority_counts
            )

            st.subheader(
                "Employee Mapping"
            )

            mapping_df = df[[

                "task",

                "owner",

                "employee_name",

                "email",

                "role",

                "mapping_status",

                "assignment_status"

            ]]

            st.dataframe(

                mapping_df,

                use_container_width=True,

                hide_index=True

            )

            st.subheader(
                "Deadline and Urgency"
            )

            deadline_df = df[[

                "task",

                "deadline",

                "resolved_deadline",

                "priority",

                "urgency"

            ]]

            st.dataframe(

                deadline_df,

                use_container_width=True,

                hide_index=True

            )

            st.subheader(
                "Evidence and Timestamps"
            )

            for index, item in enumerate(
                action_items, 1
            ):

                with st.expander(
                    f"{index}. {item['task']}"
                ):

                    st.write(
                        "**Evidence:**",
                        item["evidence"] or "Not available"
                    )

                    st.write(
                        "**Timestamp:**",
                        item["timestamp"] or "Not available"
                    )

        else:

            st.info(
                "No action items were extracted."
            )

    # TAB 3: DECISIONS AND RISKS

    with tab3:

        insights = report["meeting_insights"]

        for category in [

            "decisions",

            "risks",

            "dependencies",

            "open_questions"

        ]:

            st.subheader(
                category.replace(
                    "_", " "
                ).title()
            )

            items = insights[category]

            if items:

                for item in items:

                    st.markdown(

                        f"- **{item['meeting']}:** "
                        f"{item['details']}"

                    )

            else:

                st.info(
                    "No items identified."
                )

    # ==================================================
    # 13. DOWNLOAD REPORTS
    # ==================================================

    st.divider()

    st.header("📥 Download Reports")

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(

            label="⬇️ Download Consolidated JSON",

            data=st.session_state["json_report"],

            file_name="consolidated_meeting_report.json",

            mime="application/json",

            use_container_width=True

        )

    with col2:

        st.download_button(

            label="⬇️ Download Human-Readable Report",

            data=st.session_state["text_report"],

            file_name="consolidated_meeting_report.txt",

            mime="text/plain",

            use_container_width=True

        )
