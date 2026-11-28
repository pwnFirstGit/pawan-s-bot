"""
LangChain hybrid chunking for a personality dataset.

LangChain does NOT understand the custom TITLE / CATEGORY / --- format
on its own, so this file does two jobs:
  1. Custom parser: splits mydata.txt into sections and keeps
     TITLE and CATEGORY as metadata on every chunk.
  2. LangChain splitter: RecursiveCharacterTextSplitter is used ONLY
     to split a section that is too large (over ~600 tokens).

Small, complete sections are kept as one chunk. This is the common
case for a portfolio dataset.
"""

import re
import sys

from langchain_text_splitters import RecursiveCharacterTextSplitter

MAX_TOKENS = 600
CHUNK_SIZE_CHARS = 2400
CHUNK_OVERLAP_CHARS = 200

splitter = RecursiveCharacterTextSplitter(
    chunk_size = CHUNK_SIZE_CHARS,
    chunk_overlap = CHUNK_OVERLAP_CHARS,
    separators=[ "\n\n", "\n", ". ", " ", "" ],
)

def estimate_tokens( text : str ) -> int :
    """Rough estimate for English text: about 4 characters per token."""
    return max(1, len(text)//4)


def parse_sections( text: str ) -> list[dict] :
    """
    Split a .txt file on lines that are exactly '---'.

    Expected format per section:
        TITLE: Education
        CATEGORY: Education

        <body text, paragraphs, lists, etc.>
    """

    raw_sections = re.split(r"^\s*---\s*$", text, flags=re.MULTILINE)
    sections = []

    for i, raw in enumerate( raw_sections, start=1 ):
      raw = raw.strip()
      if not raw :
           continue

      title_match = re.search(r"^TITLE:\s*(.+)$", raw, flags=re.MULTILINE)
      category_match = re.search(r"^CATEGORY:\s*(.+)$", raw, flags=re.MULTILINE)

      title = title_match.group(1).strip() if title_match else f"Section {i}"
      category = category_match.group(1).strip() if category_match else "General"

      body_lines = [
           line
           for line in raw.splitlines()
           if not re.match(r"^(TITLE|CATEGORY):", line.strip() )
      ]
      body = "\n".join(body_lines).strip()

      if body :
           sections.append({"title": title, "category": category, "body": body })

    return sections

def _chunk_section(section: dict) -> list[dict]:
     title, category, body = section["title"], section["category"], section["body"]

     if estimate_tokens(body) <= MAX_TOKENS:
          return [{"title": title, "category": category, "body": body}]

     docs = splitter.create_documents(
          [body], metadatas = [{ "title": title, "category": category }]
     )
     return [
          { "title": doc.metadata["title"], "category": doc.metadata["category"], "body": doc.page_content}
          for doc in docs
     ]


def chunk_text( text: str ) -> list[dict]:
      """Parse the full .txt file and return chunks with metadata."""
      chunks: list[dict] = []

      for section in parse_sections(text) : 
            for part in _chunk_section(section):
               chunks.append(
                    {
                        "id":len(chunks),
                        "title": part["title"],
                        "category": part["category"],
                        # Header is included for embedding/search so a chunk
                        # about "education" still retrieves for that word
                        "search_text": (
                             f"TITLE: {part['title']}\n"
                             f"CATEGORY: {part['category']}\n\n{part['body']}"
                        ),
                        "text": part["body"],
                        "tokens_approx": estimate_tokens( part["body"]),

                    }
               )
      return chunks


def chunk_file( path: str ) -> list[dict]:
     with open( path, "r", encoding="utf-8") as f:
          return chunk_text(f.read())


if __name__ == "__main__":
     path = sys.argv[1] if len(sys.argv) > 1 else "data/mydata.txt"
     chunks = chunk_file(path)
     print(f"{len(chunks)} chunks from {path}")
     for chunk in chunks:
          print(
               f"[{chunk['id']}] {chunk['title']} "
               f"({chunk['category']}, ~{chunk['token_approx']} tokens)"
          )
      