import requests
from bs4 import BeautifulSoup
import os

BASE_URL = "https://infohub.rs.ge/ka"
def get_page_text(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.text, features="html.parser")

    for script in soup(["script", "style"]):
        script.decompose()
    text = soup.get_text(separator="\n")
    return text.strip()


def save_text(content, filename):
    os.makedirs("data", exist_ok=True)
    with open(f"data/{filename}.txt", "w", encoding="utf-8") as f:
        f.write(content)


if __name__ == "__main__":
    pages = [
        "https://infohub.rs.ge/ka/individuals",
        "https://infohub.rs.ge/ka/business",
    ]

    for i, page in enumerate(pages):
        print(f"Scraping {page}")
        text = get_page_text(page)
        save_text(text, f"page_{i}")