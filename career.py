import streamlit as st
import json
import os
import time
import re
from typing import List, Dict, Any
from io import BytesIO
import requests
from bs4 import BeautifulSoup
from ollama import generate
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --- Dependency Check & Installation Suggestion ---
try:
    import PyPDF2
except ImportError:
    st.error("PyPDF2 is not installed. Please run `pip install PyPDF2` to enable PDF processing.")
    PyPDF2 = None
try:
    import docx
except ImportError:
    st.error("python-docx is not installed. Please run `pip install python-docx` to enable DOCX processing.")
    docx = None
try:
    import json5
except ImportError:
    st.error("json5 is not installed. Please run `pip install json5` for more robust JSON parsing.")
    json5 = None

# ---------------- CONFIG ----------------
# It's better to place configuration at the top for clarity.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3:latest")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
MAX_OLLAMA_RETRIES = 2


# ---------------- ROBUST HELPERS ----------------

def extract_json_from_response(raw_text: str) -> Any:
    """
    More robustly extracts a JSON object or list from a raw LLM response string.
    It handles markdown code blocks, surrounding text, and trailing commas.
    """
    if not raw_text:
        return None

    # 1. Look for markdown-style JSON blocks
    match = re.search(r'```(json)?\s*([\s\S]*?)\s*```', raw_text)
    if match:
        json_str = match.group(2)
    else:
        # 2. If no markdown, find the first '{' or '[' to the last '}' or ']'
        start_brace = raw_text.find('{')
        start_bracket = raw_text.find('[')

        if start_brace == -1 and start_bracket == -1:
            return None  # No JSON found

        if start_brace == -1: start_brace = float('inf')
        if start_bracket == -1: start_bracket = float('inf')

        start_index = min(start_brace, start_bracket)

        end_brace = raw_text.rfind('}')
        end_bracket = raw_text.rfind(']')

        end_index = max(end_brace, end_bracket)

        if start_index == float('inf') or end_index == -1:
            return None

        json_str = raw_text[start_index: end_index + 1]

    # 3. Try parsing with standard json, then fallback to json5 for more leniency
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        if json5:
            try:
                return json5.loads(json_str)
            except Exception:
                return None
        else:
            return None


def call_ollama(prompt: str, max_tokens: int = 1200) -> str:
    """A more resilient wrapper for the Ollama generate call."""
    response_text = ""
    for attempt in range(MAX_OLLAMA_RETRIES + 1):
        try:
            # Using the format parameter can sometimes help models stick to JSON
            resp = generate(model=OLLAMA_MODEL, prompt=prompt, options={'num_predict': max_tokens}, stream=False)
            response_text = resp.get('response', '')
            if response_text:
                return response_text
        except Exception as e:
            st.warning(f"Ollama call failed (attempt {attempt + 1}): {e}. Retrying...")
            time.sleep(0.5 * (attempt + 1))
            continue
    st.error("Failed to get a response from Ollama after several retries.")
    return ""


def call_ollama_for_json(prompt: str, max_tokens: int = 1200) -> Dict | List | None:
    """Calls Ollama and robustly parses the JSON output."""
    raw_response = call_ollama(prompt, max_tokens)
    if not raw_response:
        return None

    parsed_json = extract_json_from_response(raw_response)

    # Simple retry if parsing fails on the first attempt
    if not parsed_json:
        st.warning("Initial JSON parsing failed. Retrying with a stricter prompt.")
        retry_prompt = prompt + "\n\nIMPORTANT: Respond ONLY with the JSON object or array. Do not add any commentary, introductions, or explanations."
        raw_response_2 = call_ollama(retry_prompt, max_tokens)
        if raw_response_2:
            parsed_json = extract_json_from_response(raw_response_2)

    return parsed_json


# ---------------- FILE EXTRACTION ---------------- (Largely unchanged, but added better error handling)
def extract_text_from_pdf(file_bytes: bytes) -> str:
    if PyPDF2 is None: return ""
    try:
        reader = PyPDF2.PdfReader(BytesIO(file_bytes))
        return '\n'.join([p.extract_text() or '' for p in reader.pages])
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""


def extract_text_from_docx(file_bytes: bytes) -> str:
    if docx is None: return ''
    try:
        document = docx.Document(BytesIO(file_bytes))
        return '\n'.join([p.text for p in document.paragraphs])
    except Exception as e:
        st.error(f"Error reading DOCX: {e}")
        return ""


def extract_text_from_txt(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode('utf-8', errors='ignore')
    except Exception as e:
        st.error(f"Error reading TXT file: {e}")
        return ""


def extract_resume_text(uploaded_file) -> str:
    if not uploaded_file: return ''
    file_bytes = uploaded_file.read()
    fname = uploaded_file.name.lower()
    if fname.endswith('.pdf'):
        return extract_text_from_pdf(file_bytes)
    elif fname.endswith(('.docx', '.doc')):
        return extract_text_from_docx(file_bytes)
    else:
        return extract_text_from_txt(file_bytes)


# ---------------- EMBEDDINGS & SIMILARITY ----------------
@st.cache_resource
def load_embedding_model(name: str = EMBEDDING_MODEL_NAME):
    with st.spinner(f"Loading embedding model '{name}'..."):
        return SentenceTransformer(name)


def calculate_similarity(text_a: List[str], text_b: List[str], embed_model) -> float:
    if not text_a or not text_b:
        return 0.0
    try:
        embeddings = embed_model.encode(text_a + text_b, convert_to_numpy=True)
        emb_a = embeddings[:len(text_a)].mean(axis=0)
        emb_b = embeddings[len(text_a):].mean(axis=0)
        return float(cosine_similarity(emb_a.reshape(1, -1), emb_b.reshape(1, -1))[0, 0])
    except Exception:
        return 0.0


# ---------------- CORE AI FUNCTIONS (Refactored for Robustness) ----------------

def extract_structured_resume(resume_text: str) -> Dict[str, Any]:
    schema = {
        "name": "string (candidate's full name, extracted from the top of the resume)",
        "contact": {"email": "string", "phone": "string"},
        "skills": ["list of technical and soft skills, keywords only"],
        "experience": [{"title": "string", "company": "string", "years": "string (e.g., '2020-2022' or '3 years')",
                        "description": "string (brief summary of responsibilities)"}],
        "education": [{"degree": "string", "university": "string", "year": "string"}],
        "summary": "string (a 1-2 sentence professional summary of the candidate)"
    }
    prompt = (
        "You are a highly accurate resume parsing system. Your task is to extract structured information from the provided resume text.\n"
        "Carefully analyze the text and populate the fields according to the following JSON schema. Respond ONLY with a single, valid JSON object.\n"
        f"JSON Schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Resume Text:\n---\n{resume_text[:4000]}\n---\n\n"  # Truncate for very long resumes
        "JSON Output:"
    )

    parsed = call_ollama_for_json(prompt)

    if not parsed or not isinstance(parsed, dict):
        st.warning("AI parsing returned an invalid structure. Using a simple fallback.")
        lines = resume_text.strip().splitlines()
        name_guess = lines[0].strip() if lines else "Unknown"
        return {
            "name": name_guess, "contact": {}, "skills": [], "experience": [],
            "education": [], "summary": resume_text[:300] + "..."
        }
    return parsed


def suggest_roles_from_resume(parsed_resume: Dict[str, Any], top_k: int = 5) -> List[Dict[str, Any]]:
    prompt = (
        "You are an expert career advisor specializing in the Indian tech job market.\n"
        "Based on the structured resume data provided, suggest the top job roles this candidate is qualified for.\n"
        "Provide a clear, one-line rationale for each suggestion.\n"
        "Return ONLY a valid JSON list of objects, each with keys: 'role' (string), 'rationale' (string), and 'required_skills' (list of strings).\n\n"
        f"Candidate Data:\n{json.dumps(parsed_resume, indent=2, ensure_ascii=False)}\n\n"
        "JSON Output:"
    )
    roles = call_ollama_for_json(prompt, max_tokens=800)

    if not roles or not isinstance(roles, list):
        return []
    return roles[:top_k]


def extract_skills_from_job(job_text: str) -> Dict[str, Any]:
    prompt = (
        "You are an expert job description parser. Extract the following structured information from the job posting provided.\n"
        "Return ONLY a valid JSON object with the keys: 'title', 'skills' (list of required skills), 'years_experience' (string, e.g., '3-5 years'), and 'summary' (a brief description).\n\n"
        f"Job Posting Text:\n---\n{job_text}\n---\n\nJSON Output:"
    )
    parsed = call_ollama_for_json(prompt, max_tokens=600)

    if not parsed or not isinstance(parsed, dict):
        return {'title': 'N/A', 'skills': [], 'years_experience': 'N/A', 'summary': job_text[:200]}

    # Ensure skills is always a list
    if "skills" not in parsed or not isinstance(parsed.get("skills"), list):
        parsed["skills"] = []

    return parsed


# ---------------- JOB FETCHING (with warnings for fragility) ----------------
# Note: Web scraping is inherently fragile. These selectors might break if Indeed/Naukri change their website layout.

def fetch_indeed(query: str, location: str, limit: int = 6) -> List[Dict[str, Any]]:
    # Note: Indeed often uses dynamic class names and may block scrapers. This is for demonstration.
    url = f"https://in.indeed.com/jobs?q={requests.utils.quote(query)}&l={requests.utils.quote(location)}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except requests.RequestException as e:
        st.warning(f"Failed to fetch jobs from Indeed: {e}")
        return []

    soup = BeautifulSoup(resp.text, 'html.parser')
    jobs = []
    cards = soup.select('div.job_seen_beacon')  # A more modern selector

    for card in cards[:limit]:
        title = card.select_one('h2.jobTitle > a > span')
        link_tag = card.select_one('h2.jobTitle > a')
        company = card.select_one('span.companyName')
        loc = card.select_one('div.companyLocation')
        desc = card.select_one('div.job-snippet')

        if not all([title, link_tag, company]): continue

        link = link_tag.get('href')
        if link and link.startswith('/'):
            link = 'https://in.indeed.com' + link

        jobs.append({
            'title': title.get_text(strip=True),
            'company': company.get_text(strip=True),
            'location': loc.get_text(strip=True) if loc else '',
            'snippet': desc.get_text(separator=' ', strip=True) if desc else '',
            'link': link
        })
    return jobs


def fetch_naukri(query: str, location: str, limit: int = 6) -> List[Dict[str, Any]]:
    url = f"https://www.naukri.com/{query.lower().replace(' ', '-')}-jobs-in-{location.lower()}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except requests.RequestException as e:
        st.warning(f"Failed to fetch jobs from Naukri: {e}")
        return []

    soup = BeautifulSoup(resp.text, 'html.parser')
    jobs = []
    cards = soup.find_all('article', class_='jobTuple')

    for c in cards[:limit]:
        title_tag = c.find('a', class_='title')
        company_tag = c.find('a', class_='subTitle')
        loc_tag = c.find('li', class_='loc')
        desc_tag = c.find('div', class_='job-description')

        if not title_tag: continue

        jobs.append({
            'title': title_tag.get_text(strip=True),
            'company': company_tag.get_text(strip=True) if company_tag else '',
            'location': loc_tag.get_text(strip=True) if loc_tag else '',
            'snippet': desc_tag.get_text(separator=' ', strip=True) if desc_tag else '',
            'link': title_tag.get('href', '')
        })
    return jobs


# ---------------- GAP ANALYSIS & LEARNING ----------------
def perform_gap_analysis(resume: Dict[str, Any], job: Dict[str, Any]) -> Dict[str, Any]:
    prompt = (
        "You are an expert career coach. Compare the candidate's resume against the job description and identify gaps.\n"
        "Provide a concise analysis including missing skills, recommended online courses (with URLs if possible), and general recommendations for the candidate to improve their profile for this role.\n"
        "Return ONLY a valid JSON object with keys: 'missing_skills' (list), 'recommended_courses' (list of objects with 'name' and 'url'), and 'recommendations' (string).\n\n"
        f"CANDIDATE RESUME:\n{json.dumps(resume, ensure_ascii=False)}\n\n"
        f"JOB DESCRIPTION:\n{json.dumps(job, ensure_ascii=False)}\n\nJSON Output:"
    )
    parsed = call_ollama_for_json(prompt, max_tokens=1000)
    if not parsed or not isinstance(parsed, dict):
        return {"missing_skills": [], "recommended_courses": [], "recommendations": "Could not generate analysis."}
    return parsed


def create_learning_plan(missing_skills: List[str], days: int = 90) -> Dict[str, Any]:
    prompt = (
        f"Design a structured {days}-day learning plan for a software developer looking to master the following skills: {', '.join(missing_skills)}.\n"
        "The plan should be broken down weekly, suggesting topics, small projects, and key resources (like specific documentation, tutorials, or book chapters).\n"
        "Return ONLY a valid JSON object with keys: 'timeline' (a list of weekly plans) and 'resources' (a list of recommended books, websites, or tools).\n\nJSON Output:"
    )
    parsed = call_ollama_for_json(prompt, max_tokens=1500)
    if not parsed or not isinstance(parsed, dict):
        return {"timeline": [], "resources": []}
    return parsed


# ---------------- SKILL TEST ----------------
def generate_skill_test(role: str, top_k: int = 5) -> List[Dict[str, Any]]:
    prompt = (
        f"Generate {top_k} high-quality multiple-choice questions (MCQs) to evaluate a candidate for the role of '{role}'.\n"
        "The questions should cover key technical concepts for this role.\n"
        "For each question, provide: 'question' (string), 'options' (a list of 4 strings), and 'answer' (the correct string from the options).\n"
        "Return ONLY a valid JSON array of these question objects.\n\nJSON Output:"
    )
    parsed = call_ollama_for_json(prompt, max_tokens=1000)
    if not parsed or not isinstance(parsed, list):
        return []
    return parsed[:top_k]


def evaluate_answers(questions: List[Dict[str, Any]], user_answers: Dict[int, str]) -> Dict[str, Any]:
    correct_count = 0
    details = []
    for i, q in enumerate(questions):
        user_ans = user_answers.get(i)
        correct_ans = q.get("answer")
        is_correct = (user_ans == correct_ans)
        details.append({
            "question": q.get("question"),
            "your_answer": user_ans,
            "correct_answer": correct_ans,
            "is_correct": is_correct
        })
        if is_correct:
            correct_count += 1
    return {"score": correct_count, "total": len(questions), "details": details}


# ============================================================
#                      STREAMLIT APP
# ============================================================
def main():
    st.set_page_config(page_title="AI Career Advisor", layout="wide")
    st.title("🤖 AI Career & Resume Advisor")
    st.markdown(
        "Upload your resume to get started. The app will parse it, suggest roles, find matching jobs, and help you bridge any skill gaps.")

    # --- Initialize Session State ---
    if 'resume_text' not in st.session_state:
        st.session_state.resume_text = None
        st.session_state.parsed_resume = None
        st.session_state.suggested_roles = None
        st.session_state.job_matches = None
        st.session_state.skill_test = None
        st.session_state.test_results = None

    # --- Sidebar for Resume Upload ---
    with st.sidebar:
        st.header("📄 Your Resume")
        uploaded_file = st.file_uploader("Upload your resume", type=["pdf", "docx", "doc", "txt"],
                                         label_visibility="collapsed")

        if uploaded_file:
            if st.button("Process Resume"):
                with st.spinner("Analyzing your resume... This may take a moment."):
                    # Reset state on new upload
                    st.session_state.resume_text = extract_resume_text(uploaded_file)
                    st.session_state.parsed_resume = extract_structured_resume(st.session_state.resume_text)
                    st.session_state.suggested_roles = suggest_roles_from_resume(st.session_state.parsed_resume)
                    # Clear downstream state
                    st.session_state.job_matches = None
                    st.session_state.skill_test = None
                    st.session_state.test_results = None
                st.success("Resume processed successfully!")

    if not st.session_state.parsed_resume:
        st.info("Please upload and process your resume using the sidebar to begin.")
        return

    # --- Main Content Area with Tabs ---
    tab1, tab2, tab3 = st.tabs(
        ["**1. Resume Analysis**", "**2. Job Matching & Gap Analysis**", "**3. Skill Development**"])

    with tab1:
        st.header("Resume Analysis")
        st.json(st.session_state.parsed_resume, expanded=True)
        st.divider()
        st.subheader("Suggested Job Roles")
        if st.session_state.suggested_roles:
            for role in st.session_state.suggested_roles:
                st.markdown(f"#### {role.get('role', 'N/A')}")
                st.caption(f"**Rationale:** {role.get('rationale', 'No rationale provided.')}")
                if role.get("required_skills"):
                    st.write(" **Key Skills:** " + ", ".join(f"`{s}`" for s in role["required_skills"]))
        else:
            st.warning("Could not suggest any roles based on the resume.")

    with tab2:
        st.header("Job Matching & Gap Analysis")
        default_role = st.session_state.suggested_roles[0]['role'] if st.session_state.suggested_roles else ""

        with st.form("job_search_form"):
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                query = st.text_input("Job Role to Search", value=default_role)
            with col2:
                location = st.text_input("Location", value="Bangalore")
            with col3:
                st.write("")  # Spacer
                st.write("")  # Spacer
                submitted = st.form_submit_button("Search for Jobs", use_container_width=True)

        if submitted and query and location:
            with st.spinner(f"Searching for '{query}' jobs in '{location}'..."):
                embed_model = load_embedding_model()
                indeed_jobs = fetch_indeed(query, location)
                naukri_jobs = fetch_naukri(query, location)
                all_jobs = indeed_jobs + naukri_jobs

                if not all_jobs:
                    st.warning(
                        "No jobs found. The job sites might be blocking requests or there are no listings for this query.")
                else:
                    job_matches = []
                    for job in all_jobs:
                        job_snippet = f"{job.get('title', '')}\n{job.get('snippet', '')}"
                        parsed_job = extract_skills_from_job(job_snippet)
                        score = calculate_similarity(st.session_state.parsed_resume.get("skills", []),
                                                     parsed_job.get("skills", []), embed_model)
                        job_matches.append((job, parsed_job, score))

                    st.session_state.job_matches = sorted(job_matches, key=lambda x: x[2], reverse=True)

        if st.session_state.job_matches:
            st.subheader(f"Top Matching Jobs (found {len(st.session_state.job_matches)})")

            for i, (job, parsed_job, score) in enumerate(st.session_state.job_matches[:5]):
                with st.expander(f"**{job['title']}** at {job['company']} | **Match Score: {score:.2f}**"):
                    st.markdown(f"**Location:** {job['location']}")
                    st.markdown(f"**[View Job Posting]({job['link']})**")
                    st.write(job['snippet'])
                    st.info(" **Extracted Skills:** " + (
                                ", ".join(f"`{s}`" for s in parsed_job.get("skills", [])) or "None"))

            st.divider()
            st.subheader("Gap Analysis with Top Match")
            best_job_data, best_parsed_job, _ = st.session_state.job_matches[0]

            with st.spinner("Performing gap analysis..."):
                gap_analysis_result = perform_gap_analysis(st.session_state.parsed_resume, best_parsed_job)

            st.write(f"Comparing your profile with the **'{best_job_data['title']}'** role.")

            if gap_analysis_result['missing_skills']:
                st.error("#### Missing Skills")
                st.write(", ".join(f"`{s}`" for s in gap_analysis_result['missing_skills']))
            else:
                st.success("#### No Major Skill Gaps Identified!")

            st.info("#### Recommendations")
            st.write(gap_analysis_result['recommendations'])

            if gap_analysis_result['recommended_courses']:
                st.warning("#### Recommended Learning")
                for course in gap_analysis_result['recommended_courses']:
                    st.markdown(f"- **{course.get('name', 'N/A')}**: [Link]({course.get('url', '#')})")

    with tab3:
        st.header("Skill Development")

        st.subheader("🧠 Skill Test")
        test_role = st.selectbox(
            "Select a role for the skill test",
            options=[r['role'] for r in st.session_state.suggested_roles] if st.session_state.suggested_roles else [],
            index=0
        )

        if st.button("Generate Skill Test", key="generate_test"):
            with st.spinner(f"Generating a test for '{test_role}'..."):
                st.session_state.skill_test = generate_skill_test(test_role, top_k=5)
                st.session_state.test_results = None  # Reset previous results

        if st.session_state.skill_test:
            st.write(f"#### Test for: {test_role}")
            with st.form("skill_test_form"):
                user_answers = {}
                for i, q in enumerate(st.session_state.skill_test):
                    st.markdown(f"**{i + 1}. {q['question']}**")
                    user_answers[i] = st.radio("Options", q["options"], key=f"q_{i}", label_visibility="collapsed")

                if st.form_submit_button("Submit Answers"):
                    st.session_state.test_results = evaluate_answers(st.session_state.skill_test, user_answers)

        if st.session_state.test_results:
            results = st.session_state.test_results
            st.subheader(f"Test Result: {results['score']} / {results['total']}")
            for detail in results['details']:
                if detail['is_correct']:
                    st.success(f"**Q: {detail['question']}**\n- Your Answer: {detail['your_answer']} (Correct)")
                else:
                    st.error(
                        f"**Q: {detail['question']}**\n- Your Answer: {detail['your_answer']}\n- Correct Answer: {detail['correct_answer']}")

        st.divider()
        st.subheader("📅 Personalized Learning Plan")
        if st.button("Generate 90-Day Learning Plan"):
            # Use missing skills from gap analysis if available
            gap_analysis_result = perform_gap_analysis(st.session_state.parsed_resume, st.session_state.job_matches[0][
                1] if st.session_state.job_matches else {})
            missing = gap_analysis_result.get("missing_skills")
            if missing:
                with st.spinner("Generating your personalized learning plan..."):
                    plan = create_learning_plan(missing)
                    st.json(plan)
            else:
                st.info(
                    "No missing skills identified from the top job match to create a learning plan. You're a great fit!")


if __name__ == "__main__":
    main()