import os
from flask import Flask, render_template, request
from dotenv import load_dotenv
import nltk
from nltk.tokenize import sent_tokenize
from openai import OpenAI

# Load env
load_dotenv()

# Initialize
app = Flask(__name__)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Download tokenizer
nltk.download('punkt')

# -------------------------------
# Step 1: Segment Text
# -------------------------------
def segment_text(text):
    sentences = sent_tokenize(text)
    return sentences[:5]  # limit to 5 scenes

# -------------------------------
# Step 2: Generate Prompt (LLM)
# -------------------------------
def generate_prompt(sentence, style):
    response = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {
                "role": "system",
                "content": "Convert the sentence into a highly detailed cinematic image prompt with strong visual elements."
            },
            {
                "role": "user",
                "content": f"{sentence} | Style: {style}"
            }
        ]
    )
    return response.choices[0].message.content

# -------------------------------
# Step 3: Generate Image
# -------------------------------
def generate_image(prompt):
    result = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        size="1024x1024"
    )
    return result.data[0].url

# -------------------------------
# Step 4: Storyboard Pipeline
# -------------------------------
def create_storyboard(text, style):
    storyboard = []
    sentences = segment_text(text)

    for sentence in sentences:
        prompt = generate_prompt(sentence, style)
        image_url = generate_image(prompt)

        storyboard.append({
            "text": sentence,
            "image": image_url
        })

    return storyboard

# -------------------------------
# Routes
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    storyboard = []

    if request.method == "POST":
        text = request.form.get("story")
        style = request.form.get("style")

        if text:
            storyboard = create_storyboard(text, style)

    return render_template("index.html", storyboard=storyboard)


if __name__ == "__main__":
    app.run(debug=True)