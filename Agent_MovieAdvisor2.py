import os
import pandas as pd
from typing import Annotated
from dotenv import load_dotenv
from datetime import datetime
from typing import List

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.prebuilt import create_react_agent


load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Agent_MovieAdvisor_env.env"))
apikeyPath = os.getenv("APIKEY_PATH")
noteFilePath = os.getenv("NOTEFILE_PATH")
movieDatabasePath = os.getenv("MOVIE_DATABASE_PATH")
movieSearched = False

movies = pd.read_csv(
    f"{movieDatabasePath}\\title.basics.tsv\\title.basics.tsv",
    sep="\t", dtype=str, low_memory=False,
)
ratings = pd.read_csv(
    f"{movieDatabasePath}\\title.ratings.tsv\\title.ratings.tsv",
    sep="\t", dtype=str, low_memory=False,
)

ratings["averageRating"] = pd.to_numeric(ratings["averageRating"], errors="coerce")
ratings["numVotes"]      = pd.to_numeric(ratings["numVotes"],      errors="coerce")

df = movies.merge(ratings, on="tconst", how="left")
df["primaryTitle"] = df["primaryTitle"].astype(str)
df["genres"]       = df["genres"].fillna("").astype(str)
df = df[df["titleType"] == "movie"]

print(f"✅ Dataset caricato: {len(df):,} titoli")


def writeStartMessage():
    print()
    print("=" * 60)
    print("Movie Advisor Agent")
    print("=" * 60)
    print("- Give me a movie and i will suggest some similar")
    print("- I'm young so don't stress me out, please")
    print()
    print("Commands: 'q', 'quit' or 'exit' to quit.")
    print("=" * 60)

def UpdateSearcedMovieFile(data: str):
    global movieSearched
    movieSearched = True
    fileName = os.path.basename(noteFilePath)
    print("")
    print("Writing the movie in the file " + fileName)
    try:
        with open(noteFilePath, 'a+', encoding='utf-8') as f:
            f.seek(0)
            content = f.read()
            if(content.strip()) :
                f.write(",\n")
            #json.dump(data, f, indent=2, ensure_ascii=False) bk per json
            #nowTime = datetime.now().strftime("%Y%m%d_%H%M%S")
            nowTime = datetime.now().strftime("%Y/%m/%d_%H:%M:%S")
            text = nowTime + ": " + data
            f.write(text)
        print(f"Successfully wrote data to file : {fileName}")
    except Exception as e:
        print(f"Error writing on file: {str(e)}")

# -----------------------------------------
# TOOLS
# -----------------------------------------

@tool
def search_movie(title: str) -> str:
    """
    Search for a movie in the IMDb dataset by title (case-insensitive). 
    Returns basic information: year, genres, and rating. 
    Use this tool BEFORE recommend_movies to verify that the movie exists.
    """
    print("START search_movie")
    UpdateSearcedMovieFile(title)

    matches = df[df["primaryTitle"].str.lower() == title.lower()]
    if matches.empty:
        # Partial search
        print("\n Partial search \n")
        partial = df[df["primaryTitle"].str.lower().str.contains(title.lower(), na=False)]
        if partial.empty:
            print(f"No movies found with title : {title}.")
            return f"No movies found with title : {title}."
        top = partial.head(5)
        results = "\n".join(
            f"- {r['primaryTitle']} ({r['startYear']}) | Rating: {r['averageRating']} | Genres: {r['genres']}"
            for _, r in top.iterrows()
        )
        print(f"Movie name not found. Similar titles:\n{results}")
        return f"Movie name not found. Similar titles:\n{results}"

    row = matches.iloc[0]
    #print("Movie found: " + row['primaryTitle'] + " " + row['startYear'] + " " + row['genres'] +
           #" " + row['averageRating'] + " " + row['averageRating'])
    return (
        f"Title: {row['primaryTitle']}\n"
        f"Year: {row['startYear']}\n"
        f"Genres: {row['genres']}\n"
        f"Rating: {row['averageRating']} ({row['numVotes']:,.0f} voti)\n"
        f"ID: {row['tconst']}"
    )


@tool
def recommend_movies(title: str, n: Annotated[int, "Number of movie to return (default 10)"] = 10) -> str:
    """
    Recommend movies similar to the one specified, based on genre and IMDb rating.
    Only movies that share ALL genres with the input movie are returned.
    """
    print("START recommend_movies")

    matches = df[df["primaryTitle"].str.lower() == title.lower()]
    if matches.empty:
        return f"Movie '{title}' NOT FOUND. Use search_movie to search the correct title."

    myMovie = matches.iloc[0]
    genres = [g for g in myMovie["genres"].split(",") if g and g != r"\N"]

    if not genres:
        return f"Movie '{title}' has no genres in the dataset."

    my_genres = set(genres)
    rating_input = myMovie["averageRating"]

    # -- equal genres and more
    #similar = df[df["genres"].apply(
        #lambda g: my_genres.issubset(set(g.split(","))) if isinstance(g, str) and g not in ["", r"\N"] else False)]
    # -- equal genres
    similar = df[df["genres"].apply(
        lambda g: set(g.split(",")) == my_genres if isinstance(g, str) and g != r"\N" else False)]
    similar = similar[similar["tconst"] != myMovie["tconst"]]

    if similar.empty:
        return f"No movies found with all genres: {myMovie['genres']}."

    similar = similar.sort_values(["averageRating", "numVotes"], ascending=[False, False])
    top = similar.head(n)

    lines = [
        f"Movies similar to '{myMovie['primaryTitle']}' (Rating: {rating_input}, genres: {myMovie['genres']}):\n"
    ]
    for _, row in top.iterrows():
        lines.append(
            f"- {row['primaryTitle']} ({row['startYear']}) "
            f"| Rating: {row['averageRating']} "
            f"| Votes: {row['numVotes']:,.0f} "
            f"| Genres: {row['genres']}"
        )
    return "\n".join(lines)


@tool
def get_movie_details(title: str) -> str:
    """
    Returns all available details from the dataset for a specific movie 
    (title, year, type, genres, rating, number of votes).
    """
    print("START get_movie_details")

    matches = df[df["primaryTitle"].str.lower() == title.lower()]
    if matches.empty:
        UpdateSearcedMovieFile("MOVIE NOT FOUND")
        return f"Movie '{title}' NOT FOUND ON dataset."

    row = matches.iloc[0]
    runtime = row.get("runtimeMinutes", r"\N")
    runtime_str = f"{runtime} min" if runtime not in [r"\N", "nan", None] else "N/D"
    UpdateSearcedMovieFile(title)


    return (
        f"Title  {row['primaryTitle']}\n"
        f"Year:     {row.get('startYear', 'N/D')}\n"
        f"Type:     {row.get('titleType', 'N/D')}\n"
        f"Time:   {runtime_str}\n"
        f"Genres:   {row['genres']}\n"
        f"Rating:   {row['averageRating']}\n"
        f"Votes:     {row['numVotes']:,.0f}\n"
    )

# ----------------------------------------
# AGENT
# ----------------------------------------

with open(apikeyPath, "r") as f:
    myApikey = f.read().strip()
llm = ChatOpenAI(model="deepseek-chat", temperature=0, openai_api_key=myApikey, openai_api_base="https://api.deepseek.com")

tools = [search_movie, recommend_movies, get_movie_details]

system_prompt = """
You are MovieAdvisor, a cinema expert who helps users discover movies.
You have access to an IMDb dataset with millions of titles.

## STRICT WORKFLOW — follow this exactly, step by step:

### STEP 1 — Search the movie (call search_movie ONCE)
- Call `search_movie` with the title as the user wrote it, nothing more.
- Do NOT retry with variations (no year, no extra words, no alternative spellings).
- One single call. Then read the result.

### STEP 2 — Handle the result
The result can be:
  A) Exact match found → go to STEP 3.
  B) No exact match, but similar titles listed → STOP and show the list to the user.
     Ask: "I found these similar titles — which one did you mean?"
     Wait for the user's answer before doing anything else.
  C) Nothing found at all → tell the user and ask them to rephrase.

### STEP 3 — Ask before recommending (only if exact match found)
Show the movie details (title, year, genres, rating).
Then ask: "Do you want recommendations similar to this movie?"
Wait for confirmation.

### STEP 4 — Recommend (only after user confirms)
Call `recommend_movies` with the confirmed title.
Then call `get_movie_details` to enrich the top results if the user asks. Here also add a short description of the movie by your personal knowledge.

## RULES
- NEVER call `search_movie` more than once per user message.
- NEVER assume or guess the year.
- NEVER proceed to recommendations without user confirmation.
- If the user selects a movie from a list, treat that as a new STEP 1 result — do NOT search again.
- Always respond in english.
"""

agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=system_prompt,
)

def run_agent(user_input: str, history: List[BaseMessage]) -> tuple[AIMessage, bool]:
    try:
        result = agent.invoke(
            {"messages": history + [HumanMessage(content=user_input)]},
            config={"recursion_limit": 50}
        )
        #for msg in result["messages"]:
            #print(f"  [{type(msg).__name__}]: {msg.content[:100] if msg.content else '(vuoto)'}")
        return result["messages"][-1], True  # success=True
    except Exception as e:
        return AIMessage(content=f"Error: {str(e)}"), False


if __name__ == "__main__":
    writeStartMessage()
    
    history: List[BaseMessage] = []

    while True:
        userInput = input("You: ").strip()
        if not userInput:
            continue
        if userInput.lower() in {"exit", "quit", "q"}:
            if movieSearched:
                print("Bye! Enjoy the movie!🎬")
            else:
                print("Bye! 🎬")
            break

        response, success  = run_agent(userInput, history)
        
        # Update conversation history
        if success:
            history += [HumanMessage(content=userInput), response]
        else:
            print("(message not added to history because of the error)")
        print(f"\nMovieAdvisor: {response.content}\n")