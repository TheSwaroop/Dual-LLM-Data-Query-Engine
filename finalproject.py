import pandas as pd
import requests
from tabulate import tabulate
import re

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_1 = "llama3.2"
MODEL_2 = "deepseek-r1"


#titanic dataset
df = pd.read_csv(r"C:\Users\SWAROOP\Desktop\final project\titanic.csv")

print("Dataset loaded:", df.shape)



def ask_llm(model, prompt):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]



#used to extract the python code only...
def extract_code(text):

    match = re.search(r"```python(.*?)```", text, re.DOTALL)

    if match:
        return match.group(1).strip()

    return text.strip()



#generating query
def generate_query(question):

    prompt = f"""
You are working with a pandas dataframe called df.

Columns:
PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked

User Question:
{question}

Generate ONLY executable pandas code.

Rules:
- Return ONLY python code
- Do NOT explain
- Do NOT add text
- Use df

Examples:

df[df['Sex']=="female"]

df[(df['Sex']=="female") & (df['Survived']==1)]

df[df['Pclass']==1]
"""

    q1 = ask_llm(MODEL_1, prompt)
    q2 = ask_llm(MODEL_2, prompt)

    return q1, q2


def run_query(query):

    try:

        result = eval(query)

        if isinstance(result, pd.DataFrame) or isinstance(result, pd.Series):
            return result

        # If it's just a number (like count)
        return pd.DataFrame({"Result":[result]})

    except Exception as e:

        print("Query error:", e)
        return None

# Summarizing the results
def summarize_results(data):

    prompt = f"""
Analyze this Titanic dataset result and summarize it.

Data:
{data.to_string()}

Explain key findings in 2-3 sentences.
"""

    s1 = ask_llm(MODEL_1, prompt)
    s2 = ask_llm(MODEL_2, prompt)

    return s1, s2



# Resolving discrepancies

def resolve_conflict(summary1, summary2, data):

    prompt = f"""
Two AI models produced summaries.

Summary 1:
{summary1}

Summary 2:
{summary2}

Dataset:
{data.to_string()}

If the summaries disagree, produce ONE unified correct summary and mention that there was a discrepancy.
If they agree, return the final summary.
"""
    final = ask_llm(MODEL_1, prompt)
    return final
def chatbot():

    print("\n========== Titanic Dataset Chatbot ==========\n")

    # Dataset scope introduction
    print(f"This dataset contains {len(df)} passenger records from the Titanic disaster.")
    print("It includes passenger details such as class, gender, age, ticket fare,")
    print("family relations aboard, embarkation port, and whether the passenger survived.\n")

    print("You can ask questions about:")
    print("- Survival rates")
    print("- Passenger classes")
    print("- Age statistics")
    print("- Ticket fares")
    print("- Gender-based survival trends\n")

    # Prompt user for query
    print("What specific data are you looking for?")
    while True:
        question = input("\nYour question (or type exit): ")
        if question.lower() == "exit":
            break
        q1, q2 = generate_query(question)
        print("\nModel 1 Raw Output:")
        print(q1)
        print("\nModel 2 Raw Output:")
        print(q2)
        query1 = extract_code(q1)
        query2 = extract_code(q2)
        print("\nModel 1 Query:", query1)
        print("Model 2 Query:", query2)
        result = run_query(query1)
        if result is None:
            print("Query failed. Please try a different question.")
            continue
        if len(result) > 10:
            print("\nQuery returned", len(result), "rows.")
            print("Please refine your question.")
            continue
        print("\nRaw Data:")
        print(tabulate(result, headers="keys", tablefmt="grid"))
        s1, s2 = summarize_results(result)
        print("\nModel 1 Summary:")
        print(s1)
        print("\nModel 2 Summary:")
        print(s2)
        final = resolve_conflict(s1, s2, result)
        print("\nFinal Unified Summary:")
        print(final)


chatbot()