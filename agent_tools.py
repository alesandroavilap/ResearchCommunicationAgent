import pandas as pd
import textstat
from langchain.tools import tool


# Tool 1: Calculate the readability of a draft
@tool
def readability_score(draft: str):
    """Calculate the reading grade level and word count of a draft."""

    print("The agent is using readability_score")

    grade = textstat.flesch_kincaid_grade(draft)
    word_count = textstat.lexicon_count(draft)

    return {
        "reading_grade": round(grade, 1),
        "word_count": word_count
    }


# Tool 2: Check whether approved caveats are missing
@tool
def check_caveats(draft: str, memo_id: str):
    """Check the draft against the approved caveats for a research memo.
    Return any caveats that do not appear in the draft.
    """

    print("The agent is using check_caveats")

    data = pd.read_csv("tool_files/caveats.csv")

    caveats = data.loc[data["memo_id"] == memo_id, "caveat"]

    if caveats.empty:
        return "No approved caveats found for this memo ID."

    missing = []

    for caveat in caveats:
        if caveat.lower().rstrip(".") not in draft.lower():
            missing.append(caveat)

    return {
        "total_caveats": len(caveats),
        "missing_caveats": missing
    }


# Tool 3: Find plain-language alternatives to technical terms
@tool
def replace_jargon(text: str):
    """Find technical terms in the text and return their
    plain-language alternatives from the jargon glossary.
    """

    print("The agent is using replace_jargon")

    data = pd.read_csv("tool_files/jargon_glossary.csv")

    replacements = {}

    for index, row in data.iterrows():
        term = row["technical_term"]

        if term.lower() in text.lower():
            replacements[term] = row["plain_language"]

    return replacements


# Tool 4: Retrieve communication preferences for an audience
@tool
def get_audience_profile(audience: str):
    """Return the preferred tone, detail level, reading grade,
    length and communication format for the selected audience.
    """

    print("The agent is using get_audience_profile")

    data = pd.read_csv("tool_files/audience_profiles.csv")

    profile = data.loc[data["audience"].str.lower() == audience.lower()]

    if profile.empty:
        return "Audience not found."

    return profile.iloc[0].to_dict()



if __name__ == "__main__":

    print(readability_score.invoke({
        "draft": "The company earns revenue as it delivers services."
    }))

    print(check_caveats.invoke({
        "draft": "The contract must be enforceable.",
        "memo_id": "RM001"
    }))

    print(replace_jargon.invoke({
        "text": "The company recorded deferred revenue."
    }))

    print(get_audience_profile.invoke({
        "audience": "Executive"
    }))
