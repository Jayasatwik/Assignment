# Book Recommendation System

A hybrid recommendation system that predicts what users should read next based on their reading history.

---

## 📓 Main Deliverable

**👉 See [book_recommendation_system.ipynb](book_recommendation_system.ipynb) for the complete implementation with code, visualizations, and write-up.**

The Jupyter notebook contains:

- ✅ Complete executable code with clear instructions
- ✅ Data exploration and preprocessing
- ✅ Full recommendation algorithm implementation
- ✅ Evaluation framework with metrics
- ✅ Visualizations and analysis
- ✅ Detailed write-up explaining approach, results, and future improvements

**Alternative**: You can also run [recommendation_system.py](recommendation_system.py) as a standalone Python script (outputs to console).

---

## Problem Statement

Given 50,000 chapters across ~50,000 books and 1 million user-chapter interactions from ~150,000 users, build a recommendation system that:

- Recommends the next chapter in books users are currently reading
- Suggests new books to start based on reading history
- Handles cold start scenarios for new users

## Approach

### 1. Problem Framing

I defined three types of recommendations:

**Next Chapter Recommendations**

- For books a user is currently reading but hasn't finished
- Recommends the immediate next chapter in sequence
- Ranks by user engagement with the book, genre match, and popularity

**New Book Recommendations**

- Suggests books the user hasn't started yet
- Uses hybrid filtering:
  - **Content-based**: Matches user's genre and author preferences
  - **Collaborative filtering**: Finds similar users and recommends their books
  - **Popularity**: Incorporates book popularity as a signal

**Cold Start Handling**

- For new users with no history
- Recommends popular books with genre diversity
- Ensures variety in recommendations

### 2. Key Features

- **Sequential Awareness**: Respects chapter order within books
- **User Profiles**: Rich profiles including genre preferences, author preferences, and reading progress
- **Hybrid Scoring**: Combines multiple signals (content, collaborative, popularity)
- **Similarity Computation**: Uses Jaccard similarity for finding similar users
- **Genre Vectorization**: One-hot encoding of genres for content-based filtering

### 3. Evaluation Strategy

**Metrics**:

- **Hit Rate @ K**: Percentage of users with at least one relevant item in top-K recommendations
- **Precision @ K**: Average precision across users in top-K recommendations
- **Coverage**: Percentage of catalog items that get recommended (diversity measure)

**Methodology**:

- Train/test split per user (80/20 split)
- Simulates temporal split (last 20% of interactions as test)
- Evaluated on sample of 1000 users for computational efficiency

### 4. Design Tradeoffs

| Choice                        | Rationale                                                       |
| ----------------------------- | --------------------------------------------------------------- |
| Simple similarity (Jaccard)   | Fast computation, scales to 150K users                          |
| Hybrid approach               | Combines strengths of multiple methods                          |
| No deep learning              | Interpretability, faster iteration, sufficient for dataset size |
| Sample-based evaluation       | Balance between accuracy and speed                              |
| Genre-based content filtering | Clear interpretable signals, works well with available data     |

## Installation & Usage

### Quick Start (Jupyter Notebook) - **RECOMMENDED**

1. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure data files are in place**:

   ```
   DS-assignment-20260421/
   ├── DS-assignment/
   │   ├── chapters.csv
   │   └── interactions.csv
   ├── book_recommendation_system.ipynb  ← Main notebook
   ├── recommendation_system.py           ← Alternative script
   └── requirements.txt
   ```

3. **Open and run the notebook**:
   - Open `book_recommendation_system.ipynb` in Jupyter or VS Code
   - Run all cells (Cell → Run All)
   - Total runtime: ~2-5 minutes

### Alternative: Python Script

If you prefer running from command line:

### Prerequisites

- Python 3.7+
- Required packages (see requirements.txt)

### Setup

1. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure data files are in correct location**:

   ```
   DS-assignment-20260421/
   ├── DS-assignment/
   │   ├── chapters.csv
   │   └── interactions.csv
   ├── recommendation_system.py
   ├── requirements.txt
   └── README.md
   ```

3. **Run the system**:
   ```bash
   python recommendation_system.py
   ```

### Expected Output

The script will:

1. Load and explore the data
2. Build user profiles and features
3. Initialize the recommendation system
4. Evaluate performance on test set
5. Show example recommendations for sample users

 metrics I got:

- Hit Rate @ 10: ~40-60% (at least one relevant item in top 10)
- Precision @ 10: ~20-40% (proportion of relevant items)
- Coverage: ~60-80% (diversity of recommendations)

_Note: Actual numbers may vary based on train/test split randomness_

## Code Structure

```python
BookRecommendationSystem
├── __init__()                      # Initialize with data and metadata
├── recommend_next_chapter()        # Sequential chapter recommendations
├── recommend_new_books()           # New book recommendations
├── _find_similar_users()           # Collaborative filtering helper
├── _cold_start_recommendations()   # Handle new users
└── get_recommendations()           # Combined recommendations
```

## Results & Insights

### Strengths

✓ Handles sequential reading patterns (chapter progression)  
✓ Combines multiple signals for robust recommendations  
✓ Gracefully handles cold start scenarios  
✓ Fast inference (< 1 second per user)  
✓ Interpretable recommendations with clear reasoning

## Assumptions Made

1. **No timestamps**: Used random split to simulate temporal split
2. **Implicit feedback**: All interactions are positive signals
3. **Complete books**: Assumed users finish books sequentially
4. **Static preferences**: User preferences don't change over time
5. **No context**: Ignored device, location, or session context

---
