# DocFusion

**Turn a stack of research papers into one structured survey paper.**

Upload your PDFs, type a topic, and DocFusion finds the relevant passages across all of them, writes each section with an LLM, and hands back a two-column, arXiv-style PDF.

![DocFusion after generating a summary paper](images/image3.png)

## What it does

- **Reads many PDFs at once.** LlamaParse converts each paper to Markdown, and PyMuPDF pulls out the figures with the text around them.
- **Keeps the paper's structure.** Titles, sections, sub-headings and body text are embedded separately, so a search can match a heading or the content under it.
- **Searches by meaning.** Embeddings are stored in Milvus and compared by similarity, not by keyword.
- **Writes section by section.** Abstract, Introduction, Related Work, Methodology, a section on your topic, Results, Conclusion and References are generated in parallel.
- **Picks a figure.** The best-matching figure from your papers is added, with a generated caption.
- **Exports a PDF.** The result is converted to LaTeX and compiled, ready to download.

## How it works

![Workflow: PDFs are parsed, embedded and stored in Milvus, then searched, summarized and exported](images/Project_Workflow.png)

**1. Adding papers**

1. LlamaParse turns the PDF into Markdown, and PyMuPDF extracts the images.
2. The Markdown is split into a heading → sub-heading → content tree and saved as JSON.
3. Each node gets four 1024-dimension embeddings (main title, section title, sub-heading, content) from an E5-large-v2 model that runs locally.
4. Everything goes into Milvus, with one collection per paper and HNSW indexes using inner product.

**2. Generating a paper**

1. Your topic is matched against sub-headings and content in every stored paper.
2. A second set of searches collects the standard sections, such as abstracts, methods and results.
3. Gemini 2.5 Flash writes all the sections at the same time.
4. The Markdown is converted to LaTeX and compiled with `pdflatex`.

## Tech stack

| Part | Tool |
| --- | --- |
| Web app | Streamlit |
| PDF parsing | LlamaParse, PyMuPDF |
| Embeddings | Sentence Transformers (`embaas/sentence-transformers-e5-large-v2`) |
| Vector database | Milvus (Docker, with etcd and MinIO) |
| Writing | Google Gemini 2.5 Flash |
| PDF export | LaTeX with `arxiv.sty` |

## Getting started

### You need

- Python 3.11
- Docker, to run Milvus
- LaTeX with `pdflatex` (on macOS: `brew install --cask basictex`)
- A [LlamaCloud](https://cloud.llamaindex.ai) API key, for parsing
- A [Gemini](https://aistudio.google.com/app/apikey) API key, for writing

### 1. Get the code

```bash
git clone https://github.com/wrath-02/DocFusion.git
cd DocFusion
python3.11 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install the packages

```bash
pip install streamlit==1.42.2 pymilvus==2.5.3 llama-parse==0.5.18 \
  sentence-transformers==3.3.1 transformers==4.47.1 PyMuPDF==1.25.3 \
  google-generativeai==0.8.4 python-dotenv==1.0.1 nest-asyncio==1.6.0 \
  "setuptools<81" "marshmallow<4"
```

> `requirements.txt` is a full export of the original development environment. It pins a `fitz` version that is no longer on PyPI, so use the command above instead.

### 3. Add your keys

Create a file named `.env` in the project folder:

```env
LLAMA_CLOUD_API_KEY=your-llamacloud-key
GEMINI_API_KEY=your-gemini-key
```

### 4. Start it

```bash
docker compose up -d
streamlit run app.py
```

Open http://localhost:8501. The badge at the top shows whether Milvus is connected. The embedding model is downloaded the first time you process a paper.

## Using it

1. Drop in one or more PDFs, enter a name for the output folder, and click **Process PDFs**. There are sample CNN papers in `data/`.
2. Enter a topic, such as `Convolutional Neural Networks`, and click **Generate Summary**.
3. Click **Download Summary PDF**.

You can delete stored papers from the sidebar.

**From the command line**

```bash
python automation.py dump data/cnn1.pdf data/cnn2.pdf output
python automation.py search "Convolutional Neural Networks"
```

The paper is saved to `latex-output/output.pdf`.

## Screenshots

| Home | Generating a summary |
| --- | --- |
| ![Home screen with upload and search panels](images/image1.png) | ![Live progress while a summary is generated](images/image2.png) |

## Project structure

```
app.py              Streamlit web app
automation.py       The pipeline and command line: dump and search
parser.py           PDF to Markdown, JSON and images
retrieval.py        Embeddings, Milvus storage and search
llm_prompt.py       Prompts for each section
usegemini.py        Gemini client (the one in use)
usemistral.py       Mistral client (optional alternative)
useclaude.py        Claude client (optional alternative)
ToLatex.py          Markdown to LaTeX to PDF
arxiv.sty           arXiv-style LaTeX template
docker-compose.yml  Milvus, etcd and MinIO
data/               Sample papers
```

## Good to know

- **Check the output.** The papers are written by an LLM. Read the text and references against the original papers before you use them.
- **Searches cover every stored paper.** Delete the collections you don't want included.
- **Gemini's free tier is limited.** One paper takes about nine requests, so you can hit the quota. The app tells you when that happens.
- **It's set up for local use.** Milvus and MinIO run with default settings, so don't expose them to the internet as they are.
