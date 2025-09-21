# ArXiv CS Paper Classification System

## Project Overview
This project implements a comprehensive 3-layer classification system for ArXiv Computer Science papers using a combination of BERT models and LLM-based classification. The system analyzes paper abstracts to classify them across multiple dimensions.

## ArXiv Computer Science Abstract Fetcher Features

This Python script fetches the latest 100 abstracts from each Computer Science subfield in arXiv. It uses the arXiv API to retrieve comprehensive paper metadata including titles, authors, abstracts, publication dates, and more.

- **Comprehensive Coverage**: Fetches from all 40 Computer Science subfields in arXiv
- **Latest Papers**: Gets the 100 most recently submitted papers from each subfield
- **Multiple Output Formats**: Saves results in both JSON and CSV formats
- **Detailed Metadata**: Includes title, authors, abstract, publication dates, categories, and URLs
- **Rate Limiting**: Respectful to arXiv servers with built-in delays
- **Progress Tracking**: Real-time progress updates during fetching
- **Summary Reports**: Detailed summary of fetched data

## Computer Science Subfields Covered

The script covers all 40 CS subfields from arXiv:

| Code   | Subfield Name |
|--------|---------------|
| cs.AI  | Artificial Intelligence |
| cs.CL  | Computation and Language |
| cs.CC  | Computational Complexity |
| cs.CE  | Computational Engineering, Finance, and Science |
| cs.CG  | Computational Geometry |
| cs.GT  | Computer Science and Game Theory |
| cs.CV  | Computer Vision and Pattern Recognition |
| cs.CY  | Computers and Society |
| cs.CR  | Cryptography and Security |
| cs.DS  | Data Structures and Algorithms |
| cs.DB  | Databases |
| cs.DL  | Digital Libraries |
| cs.DM  | Discrete Mathematics |
| cs.DC  | Distributed, Parallel, and Cluster Computing |
| cs.ET  | Emerging Technologies |
| cs.FL  | Formal Languages and Automata Theory |
| cs.GL  | General Literature |
| cs.GR  | Graphics |
| cs.AR  | Hardware Architecture |
| cs.HC  | Human-Computer Interaction |
| cs.IR  | Information Retrieval |
| cs.IT  | Information Theory |
| cs.LO  | Logic in Computer Science |
| cs.LG  | Machine Learning |
| cs.MS  | Mathematical Software |
| cs.MA  | Multiagent Systems |
| cs.MM  | Multimedia |
| cs.NI  | Networking and Internet Architecture |
| cs.NE  | Neural and Evolutionary Computing |
| cs.NA  | Numerical Analysis |
| cs.OS  | Operating Systems |
| cs.OH  | Other Computer Science |
| cs.PF  | Performance |
| cs.PL  | Programming Languages |
| cs.RO  | Robotics |
| cs.SI  | Social and Information Networks |
| cs.SE  | Software Engineering |
| cs.SD  | Sound |
| cs.SC  | Symbolic Computation |
| cs.SY  | Systems and Control |

## Discipline Mapping

The script automatically maps each CS subfield to broader academic disciplines:

| Discipline | Subfields Count | Examples |
|------------|-----------------|----------|
| **Computer Science** | 23 | AI, Machine Learning, Algorithms, Graphics, etc. |
| **Computer Engineering** | 7 | Hardware Architecture, Distributed Computing, Robotics, etc. |
| **Information Systems** | 5 | Databases, Information Retrieval, Digital Libraries, etc. |
| **Information Technology** | 4 | Operating Systems, Multimedia, Emerging Technologies, etc. |
| **Software Engineering** | 1 | Software Engineering |

This mapping allows for higher-level analysis and categorization of research papers across different computing disciplines.

## Installation

1. **Clone or download the files** to your preferred directory

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Usage

Simply run the script to fetch 100 abstracts from each subfield:

```bash
python arxiv_cs_fetcher.py
```

### Programmatic Usage

You can also use the `ArxivCSFetcher` class in your own scripts:

```python
from arxiv_cs_fetcher import ArxivCSFetcher

# Initialize the fetcher
fetcher = ArxivCSFetcher()

# Fetch abstracts from all subfields (100 per field by default)
fetcher.fetch_all_subfields(max_results_per_field=100)

# Save results
fetcher.save_to_json("my_results.json")
fetcher.save_to_csv("my_results.csv")

# Print summary
fetcher.print_summary()

# Get sample abstracts from specific field
fetcher.get_sample_abstracts('cs.AI', num_samples=5)
```

### Fetch from Specific Subfields

```python
# Fetch from specific subfield only
abstracts = fetcher.fetch_abstracts('cs.AI', max_results=50)
```

## Output Files

The script generates two output files with timestamps:

1. **JSON File** (`arxiv_cs_abstracts_YYYYMMDD_HHMMSS.json`): 
   - Structured data organized by subfield
   - Includes metadata like paper count per field
   - Easy to parse programmatically

2. **CSV File** (`arxiv_cs_abstracts_YYYYMMDD_HHMMSS.csv`):
   - Flat format suitable for spreadsheet applications
   - All papers in a single table
   - Columns: ID, Title, Authors, Abstract, Published, Updated, Categories, PDF_URL, Abstract_URL, Subfield_Code, Subfield_Name, Subfield_Snake_Case, Subfield_Readable, Discipline, Discipline_Readable

## Data Structure

Each paper entry contains:

### Basic Information
- **ID**: ArXiv identifier
- **Title**: Paper title
- **Authors**: List of author names
- **Summary**: Full abstract text
- **Published**: Publication date
- **Updated**: Last update date
- **PDF URL**: Direct link to PDF
- **Abstract URL**: Link to arXiv abstract page

### Category Information
- **Categories**: All arXiv categories (including non-CS)
- **CS Categories**: Only CS subfield codes (e.g., ['cs.AI', 'cs.LG'])
- **CS Subfield Names**: Human-readable names for CS categories

### Query-Based Fields (backward compatibility)
- **Subfield Code**: CS subfield code used in the query (e.g., 'cs.AI')
- **Subfield Name**: Human-readable subfield name for query category
- **Subfield Snake Case**: Snake_case identifier for query category
- **Subfield Readable**: Formatted readable name for query category
- **Discipline**: Snake_case discipline for query category 
- **Discipline Readable**: Human-readable discipline name for query category

### **🆕 Multi-Category Fields** (captures ALL subfields per paper)
- **Subfields Snake Case**: Snake_case identifiers for ALL CS categories
- **Subfields Readable**: Human-readable names for ALL CS categories
- **Disciplines**: All broader academic disciplines (deduplicated)
- **Disciplines Readable**: Human-readable discipline names

> **Important**: Papers often belong to multiple CS subfields (e.g., a paper might be categorized as both AI and Machine Learning). The new multi-category fields capture ALL relevant subfields and disciplines for comprehensive analysis.

## Performance Notes

- **Total Runtime**: Approximately 45-60 seconds for all subfields (due to rate limiting)
- **Rate Limiting**: 1-second delay between API calls to be respectful to arXiv servers
- **Data Size**: Expect ~12000 papers total (300 per subfield × 40 subfields)
- **File Sizes**: 
  - JSON: ~25-30 MB
  - CSV: ~22-35 MB

## Error Handling

The script includes robust error handling:
- Network timeouts and connection errors
- XML parsing errors
- Missing data fields
- API rate limiting

## API Usage

This script uses the official arXiv API:
- **Endpoint**: `http://export.arxiv.org/api/query`
- **Rate Limits**: Respectful delays implemented
- **Documentation**: [arXiv API User Manual](https://arxiv.org/help/api/user-manual)

## Requirements

- Python 3.6+
- requests library
- Standard library modules (xml, csv, json, datetime, time)

## Classification Pipeline

### Layer 1: Discipline Classification (BERT)
- **Model**: Fine-tuned SciBERT (`allenai/scibert_scivocab_uncased`)
- **Categories**: 5 primary disciplines
  - Computer Science
  - Computer Engineering
  - Information Systems
  - Information Technology
  - Software Engineering
- **Location**: `web/backend/model/bert_model_dis/`

### Layer 2: Subfield Classification (BERT with Optimized Thresholds)
- **Model**: Fine-tuned SciBERT with multi-label classification
- **Categories**: 40 CS subfields (cs.AI, cs.CV, cs.NLP, etc.)
- **Innovation**: Uses optimized per-class thresholds instead of default 0.5
- **Threshold Optimization**:
  - Thresholds range from 0.49 to 0.94 per subfield
  - Optimized on validation set for maximum F1 score
  - Stored in `web/backend/model/optimal_thresholds.json`
- **Location**: `web/backend/model/bert_model_subfield/`

### Layer 3: Methodology Classification (LLM)
- **Approach**: Reflect Prompting with LLM (OpenAI GPT-4 or Anthropic Claude)
- **Categories**: 6 research methodologies
  - Theoretical Analysis & Algorithm Design
  - Experimental Evaluation & Benchmarking
  - Systems Prototyping & Measurement
  - Human-Centered Studies
  - Data Collection & Simulation
  - Literature Review & Synthesis
- **Technique**: Uses structured prompting with step-by-step reasoning

## Technical Architecture

### Training Pipeline
1. **Data Processing**: ArXiv abstracts with metadata
2. **BERT Training**: Multi-task learning with two classification heads
3. **Threshold Optimization**: Post-training optimization on validation set
4. **LLM Integration**: Methodology classification via API calls

### Inference Pipeline
1. **Input**: Paper title and abstract
2. **Tokenization**: BERT tokenizer (max_length=512)
3. **BERT Inference**:
   - Discipline prediction (softmax)
   - Subfield prediction (sigmoid with optimized thresholds)
4. **LLM Classification**: Methodology prediction via structured prompting
5. **Output**: 3-layer classification results with confidence scores

## Web Application Design

### Frontend
- **Framework**: Vite + Vanilla JS + Tailwind CSS
- **Features**:
  - Single-page application
  - Real-time classification
  - Interactive result visualization
  - Confidence score display

### Backend
- **Framework**: FastAPI
- **Components**:
  - Model loading and caching
  - Batch processing support
  - Async inference pipeline
  - RESTful API endpoints

## Key Files

- `bert_classifier.py`: BERT model training and inference
- `inference_threshold_bert.py`: Threshold optimization system
- `methodology_classifier.py`: LLM-based methodology classification
- `arxiv_cs_fetcher.py`: Data collection from ArXiv
- `optimal_thresholds.json`: Per-class optimized thresholds

## Innovation Highlights

1. **Multi-Layer Classification**: Comprehensive paper characterization
2. **Optimized Thresholds**: Significant performance improvement for imbalanced classes
3. **Hybrid Approach**: Combines BERT for structured classification with LLM for nuanced methodology analysis
4. **Reflect Prompting**: Structured reasoning for better LLM classification
5. **Production-Ready**: Modular design with separate training and inference pipelines

## License

This script is provided as-is for educational and research purposes. Please respect arXiv's terms of service and use responsibly.

## Troubleshooting

**Connection Issues**: If you encounter network errors, check your internet connection and try again.

**Empty Results**: Some newer or less active subfields might have fewer than 100 papers. This is normal.

**Large Files**: The output files can be several MB. Ensure you have adequate disk space.

## Contributing

Feel free to modify the script for your specific needs:
- Adjust the number of papers per subfield
- Add additional metadata extraction
- Implement different output formats
- Add filtering capabilities 